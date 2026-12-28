"""Build drift banks and consolidate redundant templates before pursuit."""

from __future__ import annotations

import gc
import time

import numpy as np
import torch

from .bank import (
    assign_spike_drift_states,
    build_drift_state_segments,
    build_init_drift_bank_from_discovery,
)
from .buffers import close_zca_buffer, extract_windows_sequential, slice_to_gpu_f32
from .merging import (
    ccg_verified_merge_templates,
    consolidate_pre_omp_unimodal_twins,
)
from .pursuit import (
    fit_template_basis,
    gpu_matching_pursuit,
    gpu_matching_pursuit_drift_bank,
)
from .quality import prune_coincident_shadows
from .settings import resolve_dynamic_budgets
from .state import (
    Features,
    Matching,
    Motion,
    RunContext,
    Spikes,
    Templates,
    Traces,
)
from .streaming import cache_zca_prefix
from .verification import (
    filter_post_omp_neural_verifier,
)
from .windows import make_windows


def prepare_templates(
    ctx: RunContext,
    signal: Traces,
    motion: Motion,
    features: Features,
    units: Templates,
    fit: Matching,
    unit_ts,
    unit_scores,
) -> None:
    """Build drift banks and consolidate redundant templates before pursuit."""
    cfg = ctx.cfg
    log = ctx.log
    device = ctx.device
    n_samp = ctx.source.samples
    n_ch = ctx.source.channels
    coords = ctx.source.locations
    fs = ctx.source.fs
    dur_s = ctx.source.samples / ctx.source.fs
    timings = ctx.timings
    detail = ctx.detail
    counts = ctx.counts
    adap_dn = cfg.adaptive_tmpl_denoise
    db_v2 = cfg.driftbank_v2
    disc_info = ctx.diagnostics["discover"]

    log.task("Template bank", 0.80)
    t_prep = time.perf_counter()
    # Drift-state partitioning (static -> n_drift_states=1, zero extra work!)
    # When drifting: discard Kriging-warped zca_reg after Stage 5 discovery and run ALL of
    # Stage 6 directly on UN-WARPED exact Cov=I zca_raw with a drift-indexed template bank!
    motion.states, motion.segments, motion.edges, motion.bins, motion.centers = build_drift_state_segments(
        motion.info, n_samp, fs
    )
    motion.use_raw = bool(
        motion.states > 1
        and (signal.raw is not None or signal.raw_path is not None)
        and unit_ts is not None
        and motion.centers is not None
        and len(units.waveforms) > 0
    )
    motion.rigid = np.asarray(motion.info["rigid_traj"], dtype=np.float64) if motion.info.get("rigid_traj") else None
    motion.band_centers = (
        np.asarray(motion.info["band_centers"], dtype=np.float64)
        if (motion.info.get("nonrigid") and motion.info.get("band_centers") is not None)
        else None
    )
    motion.band_trajectories = (
        np.asarray(motion.info["band_trajs"], dtype=np.float64)
        if (motion.info.get("nonrigid") and motion.info.get("band_trajs") is not None)
        else None
    )
    T_bank_init = None
    if motion.use_raw:
        t_hb = time.perf_counter()
        # Fast conservative GPU SNR_eff pre-screen on warped zca BEFORE building DriftBank on raw zca:
        # drops ~50% pure-noise Stage-5 clusters in ~0.2s with wide margin (snr_w>=3.5, pk>=1.30)!
        if len(units.waveforms) > 0:
            from .pursuit import build_sparse_wtw_gpu

            U_t6_pre = (
                fit_template_basis(units.waveforms, cfg.n_template_pcs)
                if bool(cfg.use_template_basis)
                else features.basis
            )
            _, _, _, norms2_w, A_w = build_sparse_wtw_gpu(units.waveforms, units.channels, n_ch, U_t6_pre, device)
            cal_len_w = min(n_samp, cfg.chunk_samples)
            cal_starts_w = np.linspace(
                0,
                max(0, n_samp - cal_len_w),
                min(ctx.budgets["cal_chunks"], max(1, n_samp // max(cal_len_w, 1))),
                dtype=np.int64,
            )
            with torch.inference_mode():
                kt_w = torch.from_numpy(U_t6_pre.T[:, None, :].copy()).to(device)
                sd_parts_w = []
                for cs_w in cal_starts_w:
                    xg_w = (
                        slice_to_gpu_f32(signal.zca, int(cs_w), int(cs_w) + cal_len_w, device)
                        .T.contiguous()
                        .unsqueeze(1)
                    )
                    xp_w = torch.nn.functional.conv1d(xg_w, kt_w, padding=20)[:, :, ::11]
                    dot_w = A_w @ xp_w.reshape(n_ch * U_t6_pre.shape[1], -1)
                    sd_parts_w.append(dot_w.abs().median(dim=1).values * 1.4826)
                sd_w = torch.quantile(torch.stack(sd_parts_w, dim=0), 0.05, dim=0).clamp_min(1e-4)
                snr_w = (norms2_w / sd_w).cpu().numpy()
            pk_w = np.max(np.abs(units.waveforms), axis=(1, 2))
            thr_w_pre = max(3.5, cfg.min_template_snr - 1.3)
            pk_w_pre = max(1.30, 0.80 * float(cfg.pre_omp_min_pk))
            keep_w = (snr_w >= thr_w_pre) & (pk_w >= pk_w_pre)
            if not np.all(keep_w):
                log(
                    f"  [Stage 5b] Pre-DriftBank screen: kept {int(keep_w.sum())}/{len(units.waveforms)} templates (snr_w>={thr_w_pre:.1f}, pk>={pk_w_pre:.2f})"
                )
                units.waveforms, units.channels, units.peaks = (
                    units.waveforms[keep_w],
                    units.channels[keep_w],
                    units.peaks[keep_w],
                )
                unit_ts = [unit_ts[i] for i in np.flatnonzero(keep_w)]
                if unit_scores is not None:
                    unit_scores = [unit_scores[i] for i in np.flatnonzero(keep_w)]
        close_zca_buffer(signal.zca, signal.path, unlink=True)
        signal.zca = None
        gc.collect()
        signal.path = None
        if signal.raw is not None:
            signal.zca = signal.raw
            signal.path = signal.raw_path
            signal.raw = None
            signal.raw_path = None
        else:
            if int(n_samp) * int(n_ch) * 4 >= 16 * (1024**3):
                signal.zca = np.memmap(signal.raw_path, dtype=np.float32, mode="r", shape=(n_samp, n_ch))
                signal.path = signal.raw_path
                signal.raw_path = None
            else:
                signal.zca = np.fromfile(signal.raw_path, dtype=np.float32).reshape(n_samp, n_ch)
                close_zca_buffer(None, signal.raw_path, unlink=True)
                signal.raw_path = None
        eb_sm = bool(cfg.eb_smooth_drift)
        if len(units.waveforms) > 0:
            T_bank_init, units.waveforms = build_init_drift_bank_from_discovery(
                signal.zca,
                coords,
                unit_ts,
                units.channels,
                motion.edges,
                motion.bins,
                motion.centers,
                fs,
                motion.pitch,
                rigid_traj=motion.rigid,
                eb_smooth=eb_sm,
                band_centers=motion.band_centers,
                band_trajs=motion.band_trajectories,
                unit_scores=unit_scores,
                cd_trim_frac=float(cfg.cd_trim_frac),
                adaptive_denoise=adap_dn,
                driftbank_v2=db_v2,
                max_per_unit_state=ctx.budgets["init_state_max_n"],
            )
            for _u in range(len(units.waveforms)):
                if float(np.max(np.abs(units.waveforms[_u]))) > 0.0:
                    units.peaks[_u] = int(units.channels[_u, int(np.argmax(np.ptp(units.waveforms[_u], axis=0)))])
        nr_tag = f" nonrigid({len(motion.band_centers)}b)" if motion.band_centers is not None else ""
        detail["s5b_init_bank_s"] = time.perf_counter() - t_hb
        log(
            f"  [Stage 5b] Switched to UN-WARPED raw ZCA + built init DriftBank{nr_tag} in {time.perf_counter() - t_hb:.2f}s | "
            f"B={motion.states} states, {len(motion.segments)} segs, U={len(units.waveforms)}"
        )
    else:
        close_zca_buffer(signal.raw, signal.raw_path, unlink=True)
        signal.raw = None
        signal.raw_path = None

    # Fast pre-Pass-1 calibrated SNR_eff + peak_abs screen (~0.2s GPU) to drop noise templates BEFORE Stage 6!
    fit.components = int(cfg.n_template_pcs)
    if len(units.waveforms) and bool(cfg.use_template_basis):
        features.basis = fit_template_basis(units.waveforms, fit.components)
    if len(units.waveforms):
        from .pursuit import build_sparse_wtw_gpu

        _, _, _, norms2_0, A_0 = build_sparse_wtw_gpu(units.waveforms, units.channels, n_ch, features.basis, device)
        cal_len_0 = min(n_samp, cfg.chunk_samples)
        cal_starts_0 = np.linspace(
            0,
            max(0, n_samp - cal_len_0),
            min(ctx.budgets["cal_chunks"], max(1, n_samp // max(cal_len_0, 1))),
            dtype=np.int64,
        )
        with torch.inference_mode():
            kt_0 = torch.from_numpy(features.basis.T[:, None, :].copy()).to(device)
            sd_parts_0 = []
            for cs_0 in cal_starts_0:
                xg_0 = (
                    slice_to_gpu_f32(signal.zca, int(cs_0), int(cs_0) + cal_len_0, device).T.contiguous().unsqueeze(1)
                )
                xp_0 = torch.nn.functional.conv1d(xg_0, kt_0, padding=20)[:, :, ::11]
                dot_0 = A_0 @ xp_0.reshape(n_ch * features.basis.shape[1], -1)
                sd_parts_0.append(dot_0.abs().median(dim=1).values * 1.4826)
            sd_0 = torch.quantile(torch.stack(sd_parts_0, dim=0), 0.05, dim=0).clamp_min(1e-4)
            snr_0 = (norms2_0 / sd_0).cpu().numpy()
        pk_abs_0 = np.max(np.abs(units.waveforms), axis=(1, 2))
        if T_bank_init is not None:
            pk_abs_0 = np.maximum(pk_abs_0, np.percentile(np.max(np.abs(T_bank_init), axis=(2, 3)), 75, axis=0))
        thr_pre = max(4.3, cfg.min_template_snr - 0.5)
        pk_pre = float(cfg.pre_omp_min_pk)
        keep_0 = (snr_0 >= thr_pre) & (pk_abs_0 >= pk_pre)
        if bool(cfg.pre_omp_glitch_filter):
            n2_t0 = np.sum(units.waveforms.astype(np.float64) ** 2, axis=(1, 2))
            glitch_r0 = np.max(units.waveforms.astype(np.float64) ** 2, axis=(1, 2)) / np.maximum(n2_t0, 1e-6)
            pk_t0 = np.argmax(np.max(np.abs(units.waveforms), axis=2), axis=1)
            keep_0 &= (glitch_r0 <= 0.72) & (pk_t0 >= 8) & (pk_t0 <= 32)
        if not np.all(keep_0):
            log(
                f"  [Stage 5b] Pre-matching SNR_eff screen: kept {int(keep_0.sum())}/{len(units.waveforms)} templates (snr>={thr_pre:.1f}, pk>={pk_pre:.2f})"
            )
            units.waveforms, units.channels, units.peaks = (
                units.waveforms[keep_0],
                units.channels[keep_0],
                units.peaks[keep_0],
            )
            if T_bank_init is not None:
                T_bank_init = T_bank_init[:, keep_0]
            if unit_ts is not None:
                unit_ts = [unit_ts[i] for i in np.flatnonzero(keep_0)]
            if unit_scores is not None:
                unit_scores = [unit_scores[i] for i in np.flatnonzero(keep_0)]
        # On low-SNR background-heavy cortex (med_SNR_0 < 6.0), PCs 7-8 of discovered templates
        # fit background MUA estimation noise and reduce Verifier precision; cap OMP basis at 6 PCs.
        snr_0_kept = snr_0[keep_0]
        if fit.components > 6 and len(snr_0_kept) > 0 and float(np.median(snr_0_kept)) < 6.0:
            fit.components = 6
            log(
                f"  [Stage 5b] Low-SNR template regime (med_SNR_0={float(np.median(snr_0_kept)):.2f} < 6.0) -> capping OMP basis to U_t6"
            )

    # Stage 6: Clean Single-Pass GPU (DriftBank) OMP + Neural Verification + Curation
    counts.pre_merges = counts.first_shadows = counts.splits = counts.added = counts.shadows = counts.merges = 0
    timings["s6_mp1_s"] = 0.0
    timings["s5b_prep_s"] = time.perf_counter() - t_prep
    log.advance(
        "6.1",
        f"{disc_info.get('raw_clusters', 0):,} clusters -> {len(units.waveforms):,} templates"
        f" | {motion.states} drift state(s)",
    )
    pre_units = len(units.waveforms)
    t_pre_omp = time.perf_counter()

    # Registration is finished. All remaining ZCA consumers are read-only.
    if len(units.waveforms) and cfg.zca_cache_gib > 0:
        cache_zca_prefix(signal.zca, cfg.zca_cache_gib)

    # 1) Pre-OMP shadow prune + strict drift-fragment CCG pre-merge + unimodal twin merge
    # 2) ONE clean GPU (Fine DriftBank) OMP pass (collision peeling + multi-channel recall)
    # 3) SpikeVerifierNet + Peeled Polish + RecordFit 1D-ICL split + CCG merge + Quality Gate + Pass 2 + 6d + 6f
    if unit_ts is not None and len(units.waveforms) > 1:
        st_c_l = [np.asarray(ts, dtype=np.int64) for ts in unit_ts if len(ts)]
        su_c_l = [np.full(len(ts), u, dtype=np.int32) for u, ts in enumerate(unit_ts) if len(ts)]
        if st_c_l:
            st_c0 = np.concatenate(st_c_l)
            su_c0 = np.concatenate(su_c_l)
            oc0 = np.argsort(st_c0, kind="mergesort")
            st_c0, su_c0 = st_c0[oc0], su_c0[oc0]
            st_c0, su_c0, units.waveforms, units.channels, units.peaks, counts.first_shadows, keep_sh0 = (
                prune_coincident_shadows(
                    coords,
                    fs,
                    dur_s,
                    st_c0,
                    su_c0,
                    units.waveforms,
                    units.channels,
                    units.peaks,
                    return_keep=True,
                    log_fn=log,
                )
            )
            if T_bank_init is not None:
                T_bank_init = T_bank_init[:, keep_sh0]
            if motion.use_raw and len(units.waveforms) > 1:
                (
                    st_c0,
                    su_c0,
                    units.waveforms,
                    units.channels,
                    units.peaks,
                    counts.pre_merges,
                    keep_pm0,
                    pm_merged_mask,
                ) = ccg_verified_merge_templates(
                    coords,
                    fs,
                    dur_s,
                    st_c0,
                    su_c0,
                    units.waveforms,
                    units.channels,
                    units.peaks,
                    cos_thresh=0.86,
                    max_contam=0.14,
                    ref_ms=cfg.refractory_ms,
                    motion_active=True,
                    pitch=motion.pitch,
                    strict_pre_merge=True,
                    T_bank=T_bank_init,
                    drift_t_edges=motion.edges,
                    drift_bin_states=motion.bins,
                    n_drift_states=motion.states,
                    state_centers=motion.centers,
                    band_centers=motion.band_centers,
                    ks4_merge_v2=bool(cfg.ks4_merge_v2),
                    return_keep=True,
                    return_merged_mask=True,
                    log_fn=log,
                )
                if T_bank_init is not None:
                    T_bank_init = T_bank_init[:, keep_pm0]
                    if counts.pre_merges > 0 and np.any(pm_merged_mask):
                        pm_ids = np.flatnonzero(pm_merged_mask)
                        tb_pm, tc_pm = build_init_drift_bank_from_discovery(
                            signal.zca,
                            coords,
                            [st_c0[su_c0 == int(u)] for u in pm_ids],
                            units.channels[pm_ids],
                            motion.edges,
                            motion.bins,
                            motion.centers,
                            fs,
                            motion.pitch,
                            rigid_traj=motion.rigid,
                            eb_smooth=bool(cfg.eb_smooth_drift),
                            band_centers=motion.band_centers,
                            band_trajs=motion.band_trajectories,
                            adaptive_denoise=adap_dn,
                            driftbank_v2=db_v2,
                            max_per_unit_state=ctx.budgets["init_state_max_n"],
                        )
                        T_bank_init[:, pm_ids] = tb_pm
                        units.waveforms[pm_ids] = tc_pm
                        for _u in pm_ids:
                            if float(np.max(np.abs(units.waveforms[_u]))) > 0.0:
                                units.peaks[_u] = int(
                                    units.channels[_u, int(np.argmax(np.ptp(units.waveforms[_u], axis=0)))]
                                )
            if bool(cfg.enable_pre_omp_unimodal_merge) and len(units.waveforms) > 1:
                (
                    st_c0,
                    su_c0,
                    units.waveforms,
                    units.channels,
                    units.peaks,
                    n_twin_merges,
                    keep_tw0,
                    twin_merged_mask,
                ) = consolidate_pre_omp_unimodal_twins(
                    signal.zca,
                    coords,
                    fs,
                    dur_s,
                    st_c0,
                    su_c0,
                    units.waveforms,
                    units.channels,
                    units.peaks,
                    pitch=motion.pitch,
                    ref_ms=cfg.refractory_ms,
                    nms_samples=cfg.detect_nms_samples,
                    drift_t_edges=motion.edges if motion.use_raw else None,
                    drift_bin_states=motion.bins if motion.use_raw else None,
                    n_drift_states=motion.states if motion.use_raw else 1,
                    seed=cfg.seed,
                    return_keep=True,
                    log_fn=log,
                )
                if T_bank_init is not None:
                    T_bank_init = T_bank_init[:, keep_tw0]
                counts.pre_merges += n_twin_merges
                if n_twin_merges > 0 and np.any(twin_merged_mask):
                    m_ids = np.flatnonzero(twin_merged_mask)
                    if motion.use_raw and T_bank_init is not None:
                        tb_m, tc_m = build_init_drift_bank_from_discovery(
                            signal.zca,
                            coords,
                            [st_c0[su_c0 == int(u)] for u in m_ids],
                            units.channels[m_ids],
                            motion.edges,
                            motion.bins,
                            motion.centers,
                            fs,
                            motion.pitch,
                            rigid_traj=motion.rigid,
                            eb_smooth=bool(cfg.eb_smooth_drift),
                            band_centers=motion.band_centers,
                            band_trajs=motion.band_trajectories,
                            adaptive_denoise=adap_dn,
                            driftbank_v2=db_v2,
                            max_per_unit_state=ctx.budgets["init_state_max_n"],
                        )
                        T_bank_init[:, m_ids] = tb_m
                        units.waveforms[m_ids] = tc_m
                        for _u in m_ids:
                            if float(np.max(np.abs(units.waveforms[_u]))) > 0.0:
                                units.peaks[_u] = int(
                                    units.channels[_u, int(np.argmax(np.ptp(units.waveforms[_u], axis=0)))]
                                )
                    else:
                        win41_tw = np.arange(-20, 21, dtype=np.int64)
                        for _u in m_ids:
                            ts_u = st_c0[su_c0 == int(_u)]
                            ts_u = ts_u[(ts_u >= 25) & (ts_u < n_samp - 25)]
                            if len(ts_u) >= 10:
                                sub_u = ts_u[
                                    np.linspace(
                                        0, len(ts_u) - 1, min(ctx.budgets["init_state_max_n"], len(ts_u)), dtype=int
                                    )
                                ]
                                wv_u = extract_windows_sequential(signal.zca, sub_u, units.channels[_u], win41_tw)
                                tpl_u = np.median(wv_u, axis=0).astype(np.float32)
                                ch_e_u = np.sum(tpl_u**2, axis=0)
                                tpl_u[:, 4:] *= (ch_e_u[4:] >= 2.5)[None, :]
                                if float(np.linalg.norm(tpl_u)) > 1.0:
                                    units.waveforms[_u] = tpl_u
                                    units.peaks[_u] = int(units.channels[_u, int(np.argmax(np.ptp(tpl_u, axis=0)))])
    del unit_ts
    if len(units.waveforms) > 0 and bool(cfg.use_template_basis):
        features.basis = fit_template_basis(units.waveforms, fit.components)
    _omp_lam_raw = cfg.ks4_omp_amp_prior
    fit.amp_prior = (
        20.0 if isinstance(_omp_lam_raw, bool) and _omp_lam_raw else (float(_omp_lam_raw) if _omp_lam_raw else 0.0)
    )
    units.initial_bank = T_bank_init
    fit.use_verifier = bool(cfg.use_neural_verifier)
    fit.cache_gib = cfg.verifier_cache_gib if fit.use_verifier else 0.0
    fit.window_size = max(cfg.chunk_samples, 131072)
    fit.drift_args = (motion.edges, motion.bins, fs) if motion.use_raw else None
    fit.windows = make_windows(
        signal.zca,
        fit.cache_gib,
        device,
        fit.window_size,
        units.initial_bank if motion.use_raw and units.initial_bank is not None else units.waveforms,
        units.channels,
        fit.drift_args,
    )
    timings["s6_pre_omp_s"] = time.perf_counter() - t_pre_omp
    log.advance(
        "6.2",
        f"{pre_units:,} -> {len(units.waveforms):,} units | {counts.first_shadows} shadows | {counts.pre_merges} merges",
    )


def first_pass(
    ctx: RunContext, signal: Traces, motion: Motion, features: Features, units: Templates, fit: Matching, events: Spikes
) -> None:
    """Run the first matching pass and train the per-recording verifier."""
    cfg = ctx.cfg
    log = ctx.log
    device = ctx.device
    stage_cb = ctx.on_stage
    n_samp = ctx.source.samples
    n_ch = ctx.source.channels
    coords = ctx.source.locations
    fs = ctx.source.fs
    timings = ctx.timings
    counts = ctx.counts
    ks4_arch = cfg.ks4_arch

    log.task("OMP pass 1", 0.0)
    if motion.use_raw and units.initial_bank is not None and len(units.waveforms) > 0:
        events.times, events.labels, events.amplitudes, snr2, mp2_info = gpu_matching_pursuit_drift_bank(
            signal.zca,
            units.initial_bank,
            units.channels,
            features.basis,
            motion.segments,
            th_match_z=cfg.th_match_z,
            bonferroni_th_z=bool(cfg.bonferroni_th_z),
            amp_min=cfg.amp_min,
            amp_max=cfg.amp_max,
            chunk_samples=cfg.chunk_samples,
            n_cal_chunks=ctx.budgets["cal_chunks"],
            ks4_arch=ks4_arch,
            amp_prior_lam=fit.amp_prior,
            verifier_windows=fit.windows,
            device=device,
            log_fn=log,
            pass_label="Clean 1-Pass DriftBank",
        )
    else:
        events.times, events.labels, events.amplitudes, snr2, mp2_info = gpu_matching_pursuit(
            signal.zca,
            units.waveforms,
            units.channels,
            features.basis,
            th_match_z=cfg.th_match_z,
            bonferroni_th_z=bool(cfg.bonferroni_th_z),
            amp_min=cfg.amp_min,
            amp_max=cfg.amp_max,
            motion_active=motion.active,
            chunk_samples=cfg.chunk_samples,
            n_cal_chunks=ctx.budgets["cal_chunks"],
            ks4_arch=ks4_arch,
            amp_prior_lam=fit.amp_prior,
            verifier_windows=fit.windows,
            device=device,
            log_fn=log,
            pass_label="Clean 1-Pass OMP",
        )
    timings["s6_mp1_s"] = mp2_info["seconds"]
    fit.initial_count = len(events.times)
    if stage_cb is not None:
        stage_cb("1_s6a_raw_omp", events.times, events.labels)

    # Post-OMP per-recording self-supervised SpikeVerifierNet
    timings["s6_isofit_s"] = 0.0
    counts.isofit_dropped = 0
    fit.mean_probability = None
    fit.keep_fraction = None
    fit.verifier = None
    fit.selective = bool(cfg.enable_selective_pass2)
    keep_ver_model = fit.selective or (features.use_student and features.student is not None)
    if fit.use_verifier and len(events.times) > 0 and len(units.waveforms) > 0:
        ctx.budgets = resolve_dynamic_budgets(
            cfg, n_samp, n_ch, fs, n_det_events=len(features.times), n_units=len(units.waveforms)
        )
        log.task("Verify pass 1", 0.84)
        raw_cnts_ver = np.bincount(events.labels, minlength=len(units.waveforms)).astype(np.float32)
        sp_st_iso = (
            assign_spike_drift_states(events.times, motion.edges, motion.bins, fs)
            if (motion.use_raw and units.initial_bank is not None)
            else None
        )
        bank_iso = units.initial_bank if (motion.use_raw and units.initial_bank is not None) else units.waveforms
        ver_out = filter_post_omp_neural_verifier(
            signal.zca,
            coords,
            events.times,
            events.labels,
            events.amplitudes,
            bank_iso,
            units.channels,
            sp_states=sp_st_iso,
            prob_thresh=float(cfg.neural_verifier_thresh),
            n_train_pos=ctx.budgets["verifier_n_train_pos"],
            train_steps=ctx.budgets["verifier_train_steps"],
            n_bg_chunks=ctx.budgets["verifier_bg_chunks"],
            low_snr_cal=bool(cfg.low_snr_verifier_cal),
            ks4_arch=ks4_arch,
            chunk_samples=max(cfg.chunk_samples, 131072),
            seed=cfg.seed,
            device=device,
            return_model=keep_ver_model,
            verifier_windows=fit.windows,
            log_fn=log,
        )
        if keep_ver_model:
            events.times, events.labels, events.amplitudes, fit.mean_probability, iso_info, fit.verifier = ver_out
        else:
            events.times, events.labels, events.amplitudes, fit.mean_probability, iso_info = ver_out
        kept_cnts_ver = np.bincount(events.labels, minlength=len(units.waveforms)).astype(np.float32)
        fit.keep_fraction = kept_cnts_ver / np.maximum(raw_cnts_ver, 1.0)
        timings["s6_isofit_s"] = float(iso_info.get("seconds", 0.0))
        counts.isofit_dropped = int(iso_info.get("n_dropped", 0))
    fit.windows = None
    if stage_cb is not None:
        stage_cb("2_s6a_post_ver", events.times, events.labels)

    # Final peeled template polish (within-state on raw ZCA when drifting!) + shadow prune + CCG-verified merge + physics quality gate
