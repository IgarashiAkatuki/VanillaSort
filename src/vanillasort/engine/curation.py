"""Re-estimate, split, merge and gate the first-pass units."""

from __future__ import annotations

import time

import numpy as np
import torch

from .bank import (
    assign_spike_drift_states,
    reestimate_peeled_templates_by_drift,
)
from .buffers import slice_to_gpu_f32
from .merging import (
    ccg_verified_merge_templates,
)
from .quality import physics_quality_filter, prune_coincident_shadows
from .splitting import (
    ks4_peeled_multid_split,
    rebuild_split_child_templates,
    recordfit_one_pass_split,
)
from .state import (
    Features,
    Matching,
    Motion,
    RunContext,
    Spikes,
    Templates,
    Traces,
)
from .waveforms import reestimate_peeled_templates


def curate_units(
    ctx: RunContext, signal: Traces, motion: Motion, features: Features, units: Templates, fit: Matching, events: Spikes
) -> None:
    """Re-estimate, split, merge and gate the first-pass units."""
    cfg = ctx.cfg
    log = ctx.log
    device = ctx.device
    stage_cb = ctx.on_stage
    n_samp = ctx.source.samples
    n_ch = ctx.source.channels
    coords = ctx.source.locations
    fs = ctx.source.fs
    dur_s = ctx.source.samples / ctx.source.fs
    timings = ctx.timings
    counts = ctx.counts
    ks4_arch = cfg.ks4_arch
    adap_dn = cfg.adaptive_tmpl_denoise
    db_v2 = cfg.driftbank_v2

    log.advance(
        "6.3",
        f"{fit.initial_count:,} -> {len(events.times):,} spikes | OMP {timings['s6_mp1_s']:.1f}s"
        f" | verify {timings['s6_isofit_s']:.1f}s",
    )
    log.task("Re-estimate templates", 0.0)
    t_reest = time.perf_counter()
    T_bank_f = None
    if motion.use_raw and len(units.waveforms) > 0:
        sp_states_2 = assign_spike_drift_states(events.times, motion.edges, motion.bins, fs)
        T_bank_f, units.waveforms = reestimate_peeled_templates_by_drift(
            signal.zca,
            events.times,
            events.labels,
            events.amplitudes,
            units.waveforms,
            units.channels,
            sp_states_2,
            motion.states,
            T_bank_prev=units.initial_bank,
            coords=coords,
            state_centers=motion.centers,
            pitch=motion.pitch,
            max_per_unit_state=ctx.budgets["peel_state_max_n"],
            eb_smooth=bool(cfg.eb_smooth_drift),
            band_centers=motion.band_centers,
            adaptive_denoise=adap_dn,
            driftbank_v2=db_v2,
        )
        for _u in range(len(units.waveforms)):
            if float(np.max(np.abs(units.waveforms[_u]))) > 0.0:
                units.peaks[_u] = int(units.channels[_u, int(np.argmax(np.ptp(units.waveforms[_u], axis=0)))])
    else:
        units.waveforms = reestimate_peeled_templates(
            signal.zca,
            events.times,
            events.labels,
            events.amplitudes,
            units.waveforms,
            units.channels,
            max_per_unit=ctx.budgets["peel_static_max_n"],
            adaptive_denoise=adap_dn,
            driftbank_v2=db_v2,
        )

    timings["s6_reest_s"] = time.perf_counter() - t_reest
    t_prune = time.perf_counter()
    U_pre_sh2 = len(units.waveforms)
    st2_c, su2_c, units.waveforms, units.channels, units.peaks, counts.shadows, keep_sh2 = prune_coincident_shadows(
        coords,
        fs,
        dur_s,
        events.times,
        events.labels,
        units.waveforms,
        units.channels,
        units.peaks,
        return_keep=True,
        log_fn=log,
    )
    if T_bank_f is not None:
        T_bank_f = T_bank_f[:, keep_sh2]
    if fit.mean_probability is not None and fit.keep_fraction is not None:
        fit.mean_probability = fit.mean_probability[keep_sh2]
        fit.keep_fraction = fit.keep_fraction[keep_sh2]

    # Stage 6b: ShadowPrune -> RecordFit 1D-ICL / KS4 Peeled Multi-D Resplit -> CCG-Verified Merge
    timings["s6_prune_s"] = time.perf_counter() - t_prune
    t_split = time.perf_counter()
    log.task("Split candidates", 0.24)
    counts.recordfit_splits = 0
    timings["s6_recordfit_s"] = 0.0
    is_split_child = np.zeros(len(units.waveforms), dtype=bool)
    if bool(cfg.enable_recordfit_split) and len(units.waveforms) > 0:
        U_pre_rf = len(units.waveforms)
        use_ks4_resplit = bool(cfg.ks4_peeled_resplit)
        need_sa2_c = use_ks4_resplit or bool(cfg.recordfit_peel)
        sa2_c = None
        if need_sa2_c:
            if len(st2_c) == len(events.times):
                sa2_c = events.amplitudes
            elif len(events.times) > 0:
                km_sh2 = np.zeros(U_pre_sh2, dtype=bool)
                km_sh2[keep_sh2] = True
                m_sp2 = km_sh2[events.labels]
                if int(m_sp2.sum()) == len(st2_c):
                    sa2_c = events.amplitudes[m_sp2]
                else:
                    sa2_c = events.amplitudes[np.clip(np.searchsorted(events.times, st2_c), 0, len(events.times) - 1)]
            else:
                sa2_c = np.ones(len(st2_c), dtype=np.float32)
        if use_ks4_resplit:
            st2_c, su2_c, pm_rf, rf_info = ks4_peeled_multid_split(
                signal.zca,
                st2_c,
                su2_c,
                sa2_c,
                units.waveforms,
                units.channels,
                fs,
                dur_s,
                T_bank=T_bank_f,
                drift_t_edges=motion.edges,
                drift_bin_states=motion.bins,
                rigid_traj=motion.rigid,
                coords=coords,
                state_centers=motion.centers,
                pitch=motion.pitch,
                band_centers=motion.band_centers,
                band_trajs=motion.band_trajectories,
                min_cluster_spikes=ctx.budgets["min_cluster_spikes"],
                use_bf=bool(cfg.recordfit_use_bf),
                ks4_arch=ks4_arch,
                resplit_v2=bool(cfg.ks4_resplit_v2),
                seed=cfg.seed,
                log_fn=log,
            )
        else:
            st2_c, su2_c, pm_rf, rf_info = recordfit_one_pass_split(
                signal.zca,
                st2_c,
                su2_c,
                units.waveforms,
                units.channels,
                fs,
                dur_s,
                sa=sa2_c,
                T_bank=T_bank_f,
                drift_t_edges=motion.edges,
                drift_bin_states=motion.bins,
                min_cluster_spikes=ctx.budgets["min_cluster_spikes"],
                use_bf=bool(cfg.recordfit_use_bf),
                ks4_arch=ks4_arch,
                seed=cfg.seed,
                log_fn=log,
            )
        timings["s6_recordfit_s"] = time.perf_counter() - t_split
        counts.recordfit_splits = int(rf_info.get("applied", 0))
        if counts.recordfit_splits > 0:
            cnt_p_rf = np.bincount(pm_rf, minlength=U_pre_rf)
            is_split_child = cnt_p_rf[pm_rf] > 1
            units.waveforms, units.channels, units.peaks, bank_rf = rebuild_split_child_templates(
                signal.zca,
                coords,
                st2_c,
                su2_c,
                pm_rf,
                units.waveforms,
                units.channels,
                units.peaks,
                sa=sa2_c,
                T_bank_p=T_bank_f,
                drift_t_edges=motion.edges,
                drift_bin_states=motion.bins,
                state_centers=motion.centers,
                fs=fs,
                pitch=motion.pitch,
                eb_smooth=bool(cfg.eb_smooth_drift),
                rigid_traj=motion.rigid,
                band_centers=motion.band_centers,
                band_trajs=motion.band_trajectories,
                adaptive_denoise=adap_dn,
                driftbank_v2=db_v2,
                max_per_unit_state=ctx.budgets["init_state_max_n"],
            )
            T_bank_f = bank_rf
            if fit.mean_probability is not None and fit.keep_fraction is not None:
                fit.mean_probability = fit.mean_probability[pm_rf]
                fit.keep_fraction = fit.keep_fraction[pm_rf]
    timings["s6_rebuild_s"] = max(0.0, time.perf_counter() - t_split - timings["s6_recordfit_s"])
    if stage_cb is not None:
        stage_cb("3_s6b_post_resplit", st2_c, su2_c)
    t_merge = time.perf_counter()
    log.task("CCG merge", 0.76)
    st_m, su_m, units.waveforms, units.channels, units.peaks, counts.merges, keep_mg, mg_merged_mask = (
        ccg_verified_merge_templates(
            coords,
            fs,
            dur_s,
            st2_c,
            su2_c,
            units.waveforms,
            units.channels,
            units.peaks,
            cos_thresh=cfg.merge_cosine_thresh,
            max_contam=cfg.merge_max_contam,
            ref_ms=cfg.refractory_ms,
            motion_active=bool(motion.info.get("active", False)),
            pitch=motion.pitch,
            T_bank=T_bank_f,
            drift_t_edges=motion.edges,
            drift_bin_states=motion.bins,
            n_drift_states=motion.states,
            state_centers=motion.centers,
            band_centers=motion.band_centers,
            ks4_arch=ks4_arch,
            ks4_merge_v2=bool(cfg.ks4_merge_v2),
            return_keep=True,
            return_merged_mask=True,
            log_fn=log,
        )
    )
    fit.dirty = is_split_child[keep_mg] | mg_merged_mask
    timings["s6_merge_s"] = time.perf_counter() - t_merge
    if stage_cb is not None:
        stage_cb("4_s6b_post_merge", st_m, su_m)
    t_polish = time.perf_counter()
    bank_post_merge = None
    if fit.mean_probability is not None and fit.keep_fraction is not None:
        fit.mean_probability = fit.mean_probability[keep_mg]
        fit.keep_fraction = fit.keep_fraction[keep_mg]
    if T_bank_f is not None:
        if counts.merges > 0 and np.any(mg_merged_mask):
            sp_m = assign_spike_drift_states(st_m, motion.edges, motion.bins, fs)
            sa_m0 = (
                events.amplitudes[np.clip(np.searchsorted(events.times, st_m), 0, len(events.times) - 1)]
                if len(events.times)
                else np.ones(len(st_m), np.float32)
            )
            bank_post_merge, units.waveforms = reestimate_peeled_templates_by_drift(
                signal.zca,
                st_m,
                su_m,
                sa_m0,
                units.waveforms,
                units.channels,
                sp_m,
                motion.states,
                T_bank_prev=T_bank_f[:, keep_mg],
                coords=coords,
                state_centers=motion.centers,
                pitch=motion.pitch,
                max_per_unit_state=ctx.budgets["peel_state_max_n"],
                eb_smooth=bool(cfg.eb_smooth_drift),
                band_centers=motion.band_centers,
                update_mask=mg_merged_mask,
                adaptive_denoise=adap_dn,
                driftbank_v2=db_v2,
            )
            for _u in np.flatnonzero(mg_merged_mask):
                if float(np.max(np.abs(units.waveforms[_u]))) > 0.0:
                    units.peaks[_u] = int(units.channels[_u, int(np.argmax(np.ptp(units.waveforms[_u], axis=0)))])
        else:
            bank_post_merge = T_bank_f[:, keep_mg]
    elif counts.merges > 0 and np.any(mg_merged_mask):
        sa_m0 = (
            events.amplitudes[np.clip(np.searchsorted(events.times, st_m), 0, len(events.times) - 1)]
            if len(events.times)
            else np.ones(len(st_m), np.float32)
        )
        units.waveforms = reestimate_peeled_templates(
            signal.zca,
            st_m,
            su_m,
            sa_m0,
            units.waveforms,
            units.channels,
            max_per_unit=ctx.budgets["peel_static_max_n"],
            update_mask=mg_merged_mask,
            adaptive_denoise=adap_dn,
            driftbank_v2=db_v2,
        )
        for _u in np.flatnonzero(mg_merged_mask):
            if float(np.max(np.abs(units.waveforms[_u]))) > 0.0:
                units.peaks[_u] = int(units.channels[_u, int(np.argmax(np.ptp(units.waveforms[_u], axis=0)))])

    sa_m = np.ones(len(st_m), dtype=np.float32)
    if len(events.times) == len(st_m):
        sa_m = events.amplitudes
    elif len(events.times) > 0 and len(st_m) > 0:
        pos = np.clip(np.searchsorted(events.times, st_m), 0, len(events.times) - 1)
        sa_m = np.where(events.times[pos] == st_m, events.amplitudes[pos], 1.0).astype(np.float32)

    def _compute_snr_3chunk(tmpls_in: np.ndarray, tchs_in: np.ndarray) -> np.ndarray:
        if len(tmpls_in) == 0:
            return np.empty(0, np.float32)
        from .pursuit import build_sparse_wtw_gpu

        _, _, _, n2_f, A_f = build_sparse_wtw_gpu(tmpls_in, tchs_in, n_ch, features.basis, device)
        cal_len_f = min(n_samp, cfg.chunk_samples)
        cal_starts_f = np.linspace(
            0,
            max(0, n_samp - cal_len_f),
            min(ctx.budgets["cal_chunks"], max(1, n_samp // max(cal_len_f, 1))),
            dtype=np.int64,
        )
        with torch.inference_mode():
            kt_f = torch.from_numpy(features.basis.T[:, None, :].copy()).to(device)
            sd_parts_f = []
            for cs_f in cal_starts_f:
                xg_f = (
                    slice_to_gpu_f32(signal.zca, int(cs_f), int(cs_f) + cal_len_f, device).T.contiguous().unsqueeze(1)
                )
                xp_f = torch.nn.functional.conv1d(xg_f, kt_f, padding=20)[:, :, ::11]
                dot_f = A_f @ xp_f.reshape(n_ch * features.basis.shape[1], -1)
                sd_parts_f.append(dot_f.abs().median(dim=1).values * 1.4826)
            sd_f = torch.quantile(torch.stack(sd_parts_f, dim=0), 0.05, dim=0).clamp_min(1e-4)
            return (n2_f / sd_f).cpu().numpy().astype(np.float32)

    # Stage 6c (Pre-Pass-2 Quality Gate): ALWAYS evict noise/wingless/low-SNR templates BEFORE
    # Selective Pass 2 so zero phantom noise templates can ever self-amplify in Pass 2!
    timings["s6_merge_reest_s"] = time.perf_counter() - t_polish
    log.advance("6.4", f"{counts.recordfit_splits} splits | {counts.merges} merges | {len(units.waveforms):,} units")
    units_before_gate = len(units.waveforms)
    t_gate = time.perf_counter()
    snr_final = _compute_snr_3chunk(units.waveforms, units.channels)
    sp_states_f = assign_spike_drift_states(st_m, motion.edges, motion.bins, fs) if motion.states > 1 else None
    fit.use_gate = (
        bool(cfg.use_neural_unit_gate) and (fit.mean_probability is not None) and (fit.keep_fraction is not None)
    )
    (
        events.times,
        events.labels,
        events.amplitudes,
        units.waveforms,
        units.channels,
        units.peaks,
        units.norms,
        keep_qf,
    ) = physics_quality_filter(
        st_m,
        su_m,
        sa_m,
        units.waveforms,
        units.channels,
        units.peaks,
        snr_final,
        zca=signal.zca,
        fs=fs,
        spike_states=sp_states_f,
        T_bank=bank_post_merge,
        min_spikes=ctx.budgets["min_output_spikes"],
        min_snr=cfg.min_template_snr,
        min_norm=cfg.min_template_norm,
        relax_clean_low_snr=bool(cfg.relax_clean_low_snr),
        min_low_cos=float(cfg.min_low_snr_cos),
        unit_mean_p=fit.mean_probability,
        unit_keep_frac=fit.keep_fraction,
        use_neural_unit_gate=fit.use_gate,
        neural_min_mean_p=float(cfg.neural_unit_min_p),
        neural_min_keep_frac=float(cfg.neural_unit_min_kf),
        mua_firewall=bool(cfg.stage6c_mua_firewall),
        mua_max_contam=float(cfg.stage6c_mua_max_contam),
        mua_min_rf=float(cfg.stage6c_mua_min_rf),
        skip_amp_trim=fit.use_gate,
        wing_max_waves=ctx.budgets["wing_max_waves"],
        return_keep=True,
        log_fn=log,
    )

    units.bank = bank_post_merge[:, keep_qf] if (bank_post_merge is not None and len(keep_qf) > 0) else None
    if fit.mean_probability is not None and fit.keep_fraction is not None:
        fit.mean_probability = fit.mean_probability[keep_qf]
        fit.keep_fraction = fit.keep_fraction[keep_qf]
    fit.dirty = fit.dirty[keep_qf] if len(keep_qf) > 0 else np.zeros(0, dtype=bool)
    timings["s6_gate_s"] = time.perf_counter() - t_gate
    log.advance("6.5", f"kept {len(units.waveforms):,}/{units_before_gate:,} units | {len(events.times):,} spikes")
    if stage_cb is not None:
        stage_cb("5_s6c_post_qgate", events.times, events.labels)
