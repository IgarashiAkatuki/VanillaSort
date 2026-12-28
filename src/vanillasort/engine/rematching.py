"""Rematch only the selected units and their competitors."""

from __future__ import annotations

import time

import numpy as np
from scipy.spatial.distance import cdist

from .bank import (
    assign_spike_drift_states,
    reestimate_peeled_templates_by_drift,
)
from .merging import (
    ccg_verified_merge_templates,
)
from .pursuit import (
    fit_template_basis,
    gpu_matching_pursuit,
    gpu_matching_pursuit_drift_bank,
)
from .quality import prune_coincident_shadows
from .state import (
    Features,
    Matching,
    Motion,
    RunContext,
    Spikes,
    Templates,
    Traces,
)
from .subtraction import prepare_deriv_templates
from .verification import (
    score_dirty_spikes_with_verifier_net,
)
from .waveforms import reestimate_peeled_templates
from .windows import make_windows


def second_pass(
    ctx: RunContext, signal: Traces, motion: Motion, features: Features, units: Templates, fit: Matching, events: Spikes
) -> None:
    """Rematch only the selected units and their competitors."""
    cfg = ctx.cfg
    log = ctx.log
    device = ctx.device
    stage_cb = ctx.on_stage
    coords = ctx.source.locations
    fs = ctx.source.fs
    dur_s = ctx.source.samples / ctx.source.fs
    timings = ctx.timings
    detail = ctx.detail
    counts = ctx.counts
    ks4_arch = cfg.ks4_arch
    adap_dn = cfg.adaptive_tmpl_denoise
    db_v2 = cfg.driftbank_v2

    # Stage 6c+: Lightweight Selective Dirty-Unit Pass 2 (ONLY on Stage-6c-validated units!)
    # Peels all untouched clean units once and re-matches ONLY validated RecordFit-split /
    # material CCG-merged units + ALL their Stage-6c-validated spatial overlap neighbors
    # symmetrically (no clean/dirty priority inversion!), reusing Stage 6a's SpikeVerifierNet.
    # Keep the aggregate P2 timing compatible. Subtimings live in diagnostics, not the flat sum.
    timings["s6_sel_p2_s"] = 0.0
    detail["s6_mp2_s"] = 0.0
    pass2_summary = "skipped (no units to rematch)" if fit.selective else "disabled"
    if fit.selective and np.any(fit.dirty) and len(units.waveforms) > 0 and len(events.times) > 0:
        t_sp2 = time.perf_counter()
        dmat_p2 = cdist(coords[units.peaks], coords[units.peaks])
        dirty_rad = float(cfg.selective_pass2_radius_um)
        dirty_mask = np.any(dmat_p2[:, fit.dirty] <= dirty_rad, axis=1)
        dirty_ids = np.flatnonzero(dirty_mask).astype(np.int32)
        clean_ids = np.flatnonzero(~dirty_mask).astype(np.int32)

        if len(dirty_ids) > 0:
            log.task("OMP pass 2", 0.0)
            pre_p2_cnts = np.bincount(events.labels, minlength=len(units.waveforms))
            m_cl = ~dirty_mask[events.labels]
            st_cl = events.times[m_cl]
            su_cl_glob = events.labels[m_cl]
            sa_cl = events.amplitudes[m_cl]

            clean_peel_p2 = None
            if len(clean_ids) > 0 and len(st_cl) > 0:
                cl_lut = np.full(len(units.waveforms), -1, dtype=np.int32)
                cl_lut[clean_ids] = np.arange(len(clean_ids), dtype=np.int32)
                su_cl_loc = cl_lut[su_cl_glob]
                peel_cl = (
                    units.bank[:, clean_ids]
                    if (motion.use_raw and units.bank is not None)
                    else units.waveforms[clean_ids]
                )
                tchs_cl = units.channels[clean_ids]
                d_cl, dn2_cl = prepare_deriv_templates(peel_cl)
                sp_cl = (
                    assign_spike_drift_states(st_cl, motion.edges, motion.bins, fs)
                    if (motion.use_raw and units.bank is not None)
                    else None
                )
                clean_peel_p2 = dict(
                    st=st_cl,
                    su=su_cl_loc,
                    sa=sa_cl,
                    templates=peel_cl,
                    tmpl_chs=tchs_cl,
                    d_templates=d_cl,
                    d_norm2=dn2_cl,
                    spike_states=sp_cl,
                )

            if bool(cfg.use_template_basis):
                features.basis = fit_template_basis(units.waveforms, fit.components)
            t_p2 = time.perf_counter()
            bank_p2_ver = units.bank if (motion.use_raw and units.bank is not None) else units.waveforms
            windows_p2 = make_windows(
                signal.zca,
                fit.cache_gib if fit.verifier is not None else 0.0,
                device,
                fit.window_size,
                bank_p2_ver,
                units.channels,
                fit.drift_args,
                base=(st_cl, su_cl_glob, sa_cl),
                unit_map=dirty_ids,
            )
            if motion.use_raw and units.bank is not None:
                st_d, su_d_loc, sa_d, _, _ = gpu_matching_pursuit_drift_bank(
                    signal.zca,
                    units.bank[:, dirty_ids],
                    units.channels[dirty_ids],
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
                    clean_peel=clean_peel_p2,
                    verifier_windows=windows_p2,
                    device=device,
                    log_fn=log,
                    pass_label=f"Selective Pass 2 DriftBank ({len(dirty_ids)}/{len(units.waveforms)} dirty)",
                )
            else:
                st_d, su_d_loc, sa_d, _, _ = gpu_matching_pursuit(
                    signal.zca,
                    units.waveforms[dirty_ids],
                    units.channels[dirty_ids],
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
                    clean_peel=clean_peel_p2,
                    verifier_windows=windows_p2,
                    device=device,
                    log_fn=log,
                    pass_label=f"Selective Pass 2 OMP ({len(dirty_ids)}/{len(units.waveforms)} dirty)",
                )
            detail["s6_mp2_s"] = time.perf_counter() - t_p2
            su_d_glob = dirty_ids[su_d_loc] if len(su_d_loc) else np.empty(0, np.int32)
            st_j = np.concatenate([st_cl, st_d])
            su_j = np.concatenate([su_cl_glob, su_d_glob])
            sa_j = np.concatenate([sa_cl, sa_d])
            is_d_sp = np.concatenate([np.zeros(len(st_cl), dtype=bool), np.ones(len(st_d), dtype=bool)])
            ord_j = np.argsort(st_j, kind="mergesort")
            st_j, su_j, sa_j, is_d_sp = st_j[ord_j], su_j[ord_j], sa_j[ord_j], is_d_sp[ord_j]
            if stage_cb is not None:
                stage_cb("6_s6c_p2_raw", st_j, su_j)

            d_scored_mask = np.zeros(len(units.waveforms), dtype=bool)
            t_p2 = time.perf_counter()
            if fit.verifier is not None and len(st_d) > 0:
                log.task("Verify pass 2", 0.74)
                sp_j = (
                    assign_spike_drift_states(st_j, motion.edges, motion.bins, fs)
                    if (motion.use_raw and units.bank is not None)
                    else None
                )
                events.times, events.labels, events.amplitudes, d_mp, d_kf, d_scored, _ = (
                    score_dirty_spikes_with_verifier_net(
                        fit.verifier,
                        signal.zca,
                        st_j,
                        su_j,
                        sa_j,
                        is_d_sp,
                        bank_p2_ver,
                        units.channels,
                        sp_states=sp_j,
                        verifier_windows=windows_p2,
                        prob_thresh=float(cfg.neural_verifier_thresh),
                        chunk_samples=max(cfg.chunk_samples, 131072),
                        seed=cfg.seed,
                        device=device,
                        log_fn=log,
                    )
                )
                d_scored_mask = d_scored
                if fit.mean_probability is not None and fit.keep_fraction is not None:
                    fit.mean_probability[d_scored] = d_mp[d_scored]
                    fit.keep_fraction[d_scored] = d_kf[d_scored]
            else:
                events.times, events.labels, events.amplitudes = st_j, su_j, sa_j
            del windows_p2
            detail["s6_p2_verify_s"] = time.perf_counter() - t_p2
            log.task("Polish pass 2", 0.88)
            t_p2 = time.perf_counter()
            # Polish dirty templates (optionally skip untouched neighbors whose spike count barely changed)
            reest_delta = float(cfg.selective_pass2_reest_delta)
            if reest_delta > 0.0:
                post_p2_cnts = np.bincount(events.labels, minlength=len(units.waveforms))
                rel_chg = np.abs(post_p2_cnts - pre_p2_cnts).astype(np.float32) / np.maximum(pre_p2_cnts, 1).astype(
                    np.float32
                )
                reest_mask_p2 = dirty_mask & (fit.dirty | (rel_chg >= reest_delta))
            else:
                reest_mask_p2 = dirty_mask
            if np.any(reest_mask_p2):
                if motion.use_raw and units.bank is not None:
                    sp_p2 = assign_spike_drift_states(events.times, motion.edges, motion.bins, fs)
                    units.bank, units.waveforms = reestimate_peeled_templates_by_drift(
                        signal.zca,
                        events.times,
                        events.labels,
                        events.amplitudes,
                        units.waveforms,
                        units.channels,
                        sp_p2,
                        motion.states,
                        T_bank_prev=units.bank,
                        coords=coords,
                        state_centers=motion.centers,
                        pitch=motion.pitch,
                        max_per_unit_state=ctx.budgets["peel_state_max_n"],
                        eb_smooth=bool(cfg.eb_smooth_drift),
                        band_centers=motion.band_centers,
                        update_mask=reest_mask_p2,
                        adaptive_denoise=adap_dn,
                        driftbank_v2=db_v2,
                    )
                else:
                    units.waveforms = reestimate_peeled_templates(
                        signal.zca,
                        events.times,
                        events.labels,
                        events.amplitudes,
                        units.waveforms,
                        units.channels,
                        max_per_unit=ctx.budgets["peel_static_max_n"],
                        update_mask=reest_mask_p2,
                        adaptive_denoise=adap_dn,
                        driftbank_v2=db_v2,
                    )
                for _u in np.flatnonzero(reest_mask_p2):
                    if float(np.max(np.abs(units.waveforms[_u]))) > 0.0:
                        units.peaks[_u] = int(units.channels[_u, int(np.argmax(np.ptp(units.waveforms[_u], axis=0)))])
            detail["s6_p2_reest_s"] = time.perf_counter() - t_p2
            st_sa_ref, sa_sa_ref = events.times, events.amplitudes
            events.times, events.labels, units.waveforms, units.channels, units.peaks, n_sh_p2, keep_shp2 = (
                prune_coincident_shadows(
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
            )
            counts.shadows += n_sh_p2
            d_scored_mask = d_scored_mask[keep_shp2]
            if units.bank is not None:
                units.bank = units.bank[:, keep_shp2]
            if fit.mean_probability is not None and fit.keep_fraction is not None:
                fit.mean_probability = fit.mean_probability[keep_shp2]
                fit.keep_fraction = fit.keep_fraction[keep_shp2]

            (
                events.times,
                events.labels,
                units.waveforms,
                units.channels,
                units.peaks,
                n_mg_p2,
                keep_mgp2,
                mg_p2_mask,
            ) = ccg_verified_merge_templates(
                coords,
                fs,
                dur_s,
                events.times,
                events.labels,
                units.waveforms,
                units.channels,
                units.peaks,
                cos_thresh=cfg.merge_cosine_thresh,
                max_contam=cfg.merge_max_contam,
                ref_ms=cfg.refractory_ms,
                motion_active=bool(motion.info.get("active", False)),
                pitch=motion.pitch,
                T_bank=units.bank,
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
            counts.merges += n_mg_p2
            d_scored_mask = d_scored_mask[keep_mgp2]
            if fit.mean_probability is not None and fit.keep_fraction is not None:
                fit.mean_probability = fit.mean_probability[keep_mgp2]
                fit.keep_fraction = fit.keep_fraction[keep_mgp2]
            if len(st_sa_ref) == len(events.times):
                events.amplitudes = sa_sa_ref
            elif len(st_sa_ref) > 0 and len(events.times) > 0:
                pos_p2 = np.clip(np.searchsorted(st_sa_ref, events.times), 0, len(st_sa_ref) - 1)
                events.amplitudes = np.where(st_sa_ref[pos_p2] == events.times, sa_sa_ref[pos_p2], 1.0).astype(
                    np.float32
                )
            else:
                events.amplitudes = np.ones(len(events.times), dtype=np.float32)
            t_p2 = time.perf_counter()
            if units.bank is not None:
                if n_mg_p2 > 0 and np.any(mg_p2_mask):
                    sp_mp2 = assign_spike_drift_states(events.times, motion.edges, motion.bins, fs)
                    units.bank, units.waveforms = reestimate_peeled_templates_by_drift(
                        signal.zca,
                        events.times,
                        events.labels,
                        events.amplitudes,
                        units.waveforms,
                        units.channels,
                        sp_mp2,
                        motion.states,
                        T_bank_prev=units.bank[:, keep_mgp2],
                        coords=coords,
                        state_centers=motion.centers,
                        pitch=motion.pitch,
                        max_per_unit_state=ctx.budgets["peel_state_max_n"],
                        eb_smooth=bool(cfg.eb_smooth_drift),
                        band_centers=motion.band_centers,
                        update_mask=mg_p2_mask,
                        adaptive_denoise=adap_dn,
                        driftbank_v2=db_v2,
                    )
                    for _u in np.flatnonzero(mg_p2_mask):
                        if float(np.max(np.abs(units.waveforms[_u]))) > 0.0:
                            units.peaks[_u] = int(
                                units.channels[_u, int(np.argmax(np.ptp(units.waveforms[_u], axis=0)))]
                            )
                else:
                    units.bank = units.bank[:, keep_mgp2]
            elif n_mg_p2 > 0 and np.any(mg_p2_mask):
                units.waveforms = reestimate_peeled_templates(
                    signal.zca,
                    events.times,
                    events.labels,
                    events.amplitudes,
                    units.waveforms,
                    units.channels,
                    max_per_unit=ctx.budgets["peel_static_max_n"],
                    update_mask=mg_p2_mask,
                    adaptive_denoise=adap_dn,
                    driftbank_v2=db_v2,
                )
                for _u in np.flatnonzero(mg_p2_mask):
                    if float(np.max(np.abs(units.waveforms[_u]))) > 0.0:
                        units.peaks[_u] = int(units.channels[_u, int(np.argmax(np.ptp(units.waveforms[_u], axis=0)))])
            detail["s6_p2_merge_reest_s"] = time.perf_counter() - t_p2
            # Drop any dirty unit that emptied out, collapsed in norm, or degraded below neural quality gate in Pass 2
            if len(units.waveforms) > 0:
                cnt_p2 = np.bincount(events.labels, minlength=len(units.waveforms))
                norms_p2 = np.linalg.norm(units.waveforms.reshape(len(units.waveforms), -1), axis=1).astype(np.float32)
                keep_p2 = (cnt_p2 >= ctx.budgets["min_output_spikes"]) & (
                    norms_p2 >= max(5.6, cfg.min_template_norm - 1.2)
                )
                if fit.use_gate and fit.mean_probability is not None and fit.keep_fraction is not None:
                    nn_min_p = float(cfg.neural_unit_min_p)
                    nn_min_kf = float(cfg.neural_unit_min_kf)
                    bad_d_ver = (
                        d_scored_mask
                        & ((fit.mean_probability < nn_min_p) | (fit.keep_fraction < nn_min_kf))
                        & (norms_p2 < cfg.min_template_norm)
                    )
                    keep_p2 &= ~bad_d_ver
                if bool(cfg.stage6c_mua_firewall) and np.any(d_scored_mask):
                    from .metrics import refractory_stats as _ref_stats_p2

                    m_max_c = float(cfg.stage6c_mua_max_contam)
                    m_min_rf = float(cfg.stage6c_mua_min_rf)
                    ord_p2 = np.argsort(events.labels, kind="mergesort")
                    us_p2 = events.labels[ord_p2]
                    uu_p2, si_p2, ci_p2 = np.unique(us_p2, return_index=True, return_counts=True)
                    for u_p, s_p, c_p in zip(uu_p2, si_p2, ci_p2):
                        u_pi = int(u_p)
                        if (not keep_p2[u_pi]) or (not d_scored_mask[u_pi]):
                            continue
                        tr_p = np.sort(events.times[ord_p2[s_p : s_p + c_p]])
                        nr_p, ct_p, pr_p = _ref_stats_p2(tr_p, fs, dur_s, ref_ms=1.5)
                        rf_p = float(nr_p) / max(float(c_p), 1.0)
                        if (
                            norms_p2[u_pi] < 18.0 and nr_p >= 5 and ct_p > m_max_c and rf_p > m_min_rf and pr_p < 0.005
                        ) or (nr_p >= 8 and ct_p > 0.80 and rf_p > 0.035 and pr_p < 0.001):
                            keep_p2[u_pi] = False
                if not np.all(keep_p2):
                    kp_idx = np.flatnonzero(keep_p2)
                    o2n = np.full(len(units.waveforms), -1, dtype=np.int32)
                    o2n[kp_idx] = np.arange(len(kp_idx), dtype=np.int32)
                    nu_p2 = o2n[events.labels]
                    vm = nu_p2 >= 0
                    events.times, events.labels, events.amplitudes = events.times[vm], nu_p2[vm], events.amplitudes[vm]
                    units.waveforms, units.channels, units.peaks = (
                        units.waveforms[kp_idx],
                        units.channels[kp_idx],
                        units.peaks[kp_idx],
                    )
                    units.norms = norms_p2[kp_idx]
                    if units.bank is not None:
                        units.bank = units.bank[:, kp_idx]
                else:
                    units.norms = norms_p2
            else:
                units.norms = np.empty(0, np.float32)
            pass2_summary = (
                f"{len(dirty_ids):,}/{len(dirty_mask):,} rematched | OMP {detail['s6_mp2_s']:.1f}s"
                f" | verify {detail['s6_p2_verify_s']:.1f}s | {n_mg_p2} merges | {len(events.times):,} spikes"
            )
        timings["s6_sel_p2_s"] = time.perf_counter() - t_sp2
    if stage_cb is not None:
        stage_cb("7_s6c_p2_done", events.times, events.labels)
    log.advance("6.6", pass2_summary)
