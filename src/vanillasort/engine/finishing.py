"""Recover weak residual units and reconsider ambiguous assignments."""

from __future__ import annotations

import gc
import time

import numpy as np
import torch

from .artifacts import filter_final_spikes
from .bank import (
    assign_spike_drift_states,
)
from .buffers import close_zca_buffer
from .deduplication import remove_same_unit_duplicates
from .fragments import merge_final_fragments
from .merging import (
    ccg_verified_merge_templates,
    split_static_amplitude_modes,
)
from .reassignment import peeled_map_reassign_spikes
from .reconciliation import dissolve_parasitic_clones_and_reassign
from .recovery import LogRateCandidates, add_log_rate_spikes
from .refinement import post_6d_competitive_attn_refiner
from .rescue import rescue_residual_weak_units
from .settings import SortResult, resolve_dynamic_budgets
from .state import (
    Features,
    Matching,
    Motion,
    RunContext,
    Spikes,
    Templates,
    Traces,
)
from .streaming import disk_counters, verifier_io_summary


def recover_spikes(
    ctx: RunContext, signal: Traces, motion: Motion, features: Features, units: Templates, fit: Matching, events: Spikes
) -> None:
    """Recover weak residual units and reconsider ambiguous assignments."""
    cfg = ctx.cfg
    log = ctx.log
    device = ctx.device
    stage_cb = ctx.on_stage
    coords = ctx.source.locations
    fs = ctx.source.fs
    timings = ctx.timings
    diag = ctx.diagnostics
    counts = ctx.counts
    adap_dn = cfg.adaptive_tmpl_denoise
    db_v2 = cfg.driftbank_v2

    before_rescue = len(events.times)
    # Stage 6d: Focused Post-OMP Peeled-Residual Weak-Unit Rescue
    counts.rescued = 0
    timings["s6_rescue_s"] = 0.0
    if bool(cfg.enable_residual_rescue) and len(units.waveforms) > 0:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        t_rsq = time.perf_counter()
        sp_states_base_f = (
            assign_spike_drift_states(events.times, motion.edges, motion.bins, fs)
            if (motion.use_raw and units.bank is not None)
            else None
        )
        use_res_st = features.use_student and (features.student is not None)
        use_sp_u = bool(cfg.residual_spatial_union) and use_res_st
        (
            events.times,
            events.labels,
            events.amplitudes,
            units.waveforms,
            units.channels,
            units.peaks,
            units.norms,
            counts.rescued,
            units.bank,
        ) = rescue_residual_weak_units(
            signal.zca,
            coords,
            fs,
            events.times,
            events.labels,
            events.amplitudes,
            units.waveforms,
            units.channels,
            units.peaks,
            units.norms,
            features.temporal,
            features.basis,
            features.backbone,
            U_feat=features.embedding,
            T_bank_base=units.bank,
            sp_states_base=sp_states_base_f,
            motion_info=motion.info,
            drift_segs=motion.segments if motion.use_raw else None,
            drift_t_edges=motion.edges if motion.use_raw else None,
            drift_bin_states=motion.bins if motion.use_raw else None,
            state_centers=motion.centers if motion.use_raw else None,
            pitch=motion.pitch,
            th_residual=cfg.th_residual,
            th_match_z=cfg.th_match_z if (use_res_st and fit.verifier is not None) else max(5.0, cfg.th_match_z),
            amp_min=cfg.amp_min,
            amp_max=cfg.amp_max,
            min_spikes=ctx.budgets["min_output_spikes"],
            min_snr=cfg.min_template_snr,
            min_norm=cfg.min_template_norm,
            wing_max_waves=ctx.budgets["wing_max_waves"],
            chunk_samples=cfg.chunk_samples,
            student_det=features.student if use_res_st else None,
            M_det_cal=features.projection if use_res_st else None,
            b_det_cal=features.bias if use_res_st else None,
            student_prob_thresh=float(cfg.residual_student_prob),
            student_direct_keep=float(cfg.residual_student_direct_keep),
            student_patch_stride=int(cfg.residual_student_stride),
            scan_target_s=ctx.budgets["res_scan_target_s"],
            max_events=ctx.budgets["res_max_events"],
            spatial_union=use_sp_u,
            spatial_union_th=float(cfg.residual_spatial_th),
            verifier_net=fit.verifier if use_res_st else None,
            verifier_cache_gib=fit.cache_gib,
            verifier_thresh=float(cfg.neural_verifier_thresh),
            pre_omp_min_zb=float(cfg.residual_min_zb) if cfg.residual_min_zb is not None else float(cfg.pre_omp_min_zb),
            min_pk=float(cfg.residual_min_pk),
            dup_cos=float(cfg.residual_dup_cos),
            strict_gate=bool(cfg.residual_strict_gate),
            adaptive_denoise=adap_dn,
            driftbank_v2=db_v2,
            return_bank=True,
            device=device,
            log_fn=log,
        )
        timings["s6_rescue_s"] = time.perf_counter() - t_rsq
    if stage_cb is not None:
        stage_cb("8_s6d_post_rescue", events.times, events.labels)

    log.advance(
        "6.7",
        f"+{counts.rescued:,} units | {len(events.times) - before_rescue:+,} spikes"
        if timings["s6_rescue_s"]
        else "skipped",
    )
    re_info = {}
    # Optional P0: Dissolve parasitic dirty/lag-shifted clones & full-rank reassign clean spikes before Stage 6e
    timings["s6_dissolve_s"] = 0.0
    if bool(cfg.recall_p0_dissolve_parasites) and len(units.waveforms) > 1 and len(events.times) > 0:
        d_span_p0 = float(np.ptp(motion.centers)) if (motion.centers is not None and len(motion.centers) >= 2) else 0.0
        (
            events.times,
            events.labels,
            events.amplitudes,
            units.waveforms,
            units.channels,
            units.peaks,
            units.norms,
            units.bank,
            p0_info,
        ) = dissolve_parasitic_clones_and_reassign(
            signal.zca,
            coords,
            fs,
            events.times,
            events.labels,
            events.amplitudes,
            units.waveforms,
            units.channels,
            units.peaks,
            units.norms,
            T_bank=units.bank if motion.use_raw else None,
            drift_t_edges=motion.edges if motion.use_raw else None,
            drift_bin_states=motion.bins if motion.use_raw else None,
            motion_active=bool(motion.info.get("active", False)),
            drift_span_um=d_span_p0,
            chunk_samples=max(cfg.chunk_samples, 131072),
            log_fn=log,
        )
        timings["s6_dissolve_s"] = float(p0_info.get("seconds", 0.0))
        diag["recall_p0"] = p0_info

    # Stage 6e: Optional KS4 Exact Full-Rank Collision-Peeled MAP Local Competitive Reassignment (Backend B4)
    timings["s6_reassign_s"] = 0.0
    if bool(cfg.ks4_peeled_reassign) and len(units.waveforms) > 1 and len(events.times) > 0:
        events.times, events.labels, events.amplitudes, re_info = peeled_map_reassign_spikes(
            signal.zca,
            coords,
            fs,
            events.times,
            events.labels,
            events.amplitudes,
            units.waveforms,
            units.channels,
            units.peaks,
            T_bank=units.bank if motion.use_raw else None,
            drift_t_edges=motion.edges if motion.use_raw else None,
            drift_bin_states=motion.bins if motion.use_raw else None,
            chunk_samples=max(cfg.chunk_samples, 131072),
            log_fn=log,
        )
        timings["s6_reassign_s"] = float(re_info.get("seconds", 0.0))
        if stage_cb is not None:
            stage_cb("8b_s6e_post_reassign", events.times, events.labels)

    log.advance(
        "6.8",
        f"{re_info['n_reassigned']:,} spikes moved | {re_info.get('n_cand', 0):,} candidates" if re_info else "skipped",
    )
    log.task("Train refiner", 0.0)


def finalize(
    ctx: RunContext, signal: Traces, motion: Motion, features: Features, units: Templates, fit: Matching, events: Spikes
) -> SortResult:
    """Refine assignments, screen artifacts and produce the final sorted events."""
    cfg = ctx.cfg
    log = ctx.log
    device = ctx.device
    n_samp = ctx.source.samples
    n_ch = ctx.source.channels
    coords = ctx.source.locations
    fs = ctx.source.fs
    dur_s = ctx.source.samples / ctx.source.fs
    timings = ctx.timings
    diag = ctx.diagnostics
    detail = ctx.detail
    io = ctx.io
    counts = ctx.counts
    ks4_arch = cfg.ks4_arch
    fp_filter = cfg.post_6f_fp_filter

    # Stage 6f: Post-6d Multi-Template Cross-Attention Refiner 2.0 (Role 4A reassign/prune + Role 4B residual recall)
    n_weak_boost_sp = 0
    attn_info = {}
    log_rate = None
    log_rate_enabled = bool(cfg.post_6f_log_rate)
    timings["s6_weak_boost_s"] = 0.0
    if bool(cfg.enable_post_attn_refiner) and len(units.waveforms) > 0:
        if device.type == "cuda":
            torch.cuda.empty_cache()
        ctx.budgets = resolve_dynamic_budgets(
            cfg, n_samp, n_ch, fs, n_det_events=len(features.times), n_units=len(units.waveforms)
        )
        if log_rate_enabled and fs == 30_000 and ks4_arch and motion.use_raw:
            log_rate = LogRateCandidates.start(units.waveforms, units.channels)
        events.times, events.labels, events.amplitudes, attn_info = post_6d_competitive_attn_refiner(
            signal.zca,
            coords,
            fs,
            events.times,
            events.labels,
            events.amplitudes,
            units.waveforms,
            units.channels,
            units.peaks,
            T_bank=units.bank if motion.use_raw else None,
            drift_segs=motion.segments if motion.use_raw else None,
            drift_t_edges=motion.edges if motion.use_raw else None,
            drift_bin_states=motion.bins if motion.use_raw else None,
            pitch=motion.pitch,
            th_match_z=cfg.th_match_z,
            enable_role_4a=bool(cfg.enable_role_4a),
            role_4a_contam_gate=float(cfg.role_4a_contam_gate),
            enable_role_4b_wide=bool(cfg.enable_role_4b_wide),
            log_rate=log_rate,
            n_train=ctx.budgets["refiner_n_train"],
            train_steps=ctx.budgets["refiner_train_steps"],
            n_bg_chunks=ctx.budgets["verifier_bg_chunks"],
            chunk_samples=max(cfg.chunk_samples, 131072),
            seed=cfg.seed,
            ks4_arch=ks4_arch,
            device=device,
            log_fn=log,
        )
        timings["s6_weak_boost_s"] = float(attn_info.get("seconds", 0.0))
        n_weak_boost_sp = int(attn_info.get("n_added", 0))
    log.advance(
        "6.9",
        f"4A moved {attn_info['n_reassigned']:,}, pruned {attn_info['n_pruned']:,} | 4B +{n_weak_boost_sp:,} spikes"
        if attn_info
        else "skipped",
    )
    log.task("Dedup + final QC", 0.0)
    t_post = time.perf_counter()
    merge_enabled = bool(cfg.post_6f_merge)
    guard = cfg.post_6f_guard if merge_enabled else "off"
    final_info = dict(proposed=0, accepted=0, reserved=[])
    reserved = np.zeros(len(units.waveforms), dtype=bool)
    if merge_enabled and len(units.waveforms) > 1 and len(events.times) > 0:
        st_sa_p6, sa_sa_p6 = events.times, events.amplitudes
        events.times, events.labels, units.waveforms, units.channels, units.peaks, n_mg_p6, keep_mgp6, _ = (
            ccg_verified_merge_templates(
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
                T_bank=units.bank if motion.use_raw else None,
                drift_t_edges=motion.edges,
                drift_bin_states=motion.bins,
                n_drift_states=motion.states,
                state_centers=motion.centers,
                band_centers=motion.band_centers,
                ks4_arch=ks4_arch,
                ks4_merge_v2=bool(cfg.ks4_merge_v2),
                post_6f_guard=guard,
                final_info=final_info,
                return_keep=True,
                return_merged_mask=True,
                log_fn=log,
            )
        )
        reserved[final_info["reserved"]] = True
        reserved = reserved[keep_mgp6]
        if n_mg_p6 > 0 or len(st_sa_p6) != len(events.times) or len(units.norms) != len(units.waveforms):
            counts.merges += n_mg_p6
            events.times = np.clip(events.times, 0, n_samp - 1)
            if units.bank is not None:
                units.bank = units.bank[:, keep_mgp6]
            units.norms = np.linalg.norm(units.waveforms.reshape(len(units.waveforms), -1), axis=1).astype(np.float32)
            if len(st_sa_p6) == len(events.times):
                events.amplitudes = sa_sa_p6
            elif len(st_sa_p6) > 0 and len(events.times) > 0:
                pos_p6 = np.clip(np.searchsorted(st_sa_p6, events.times), 0, len(st_sa_p6) - 1)
                events.amplitudes = np.where(st_sa_p6[pos_p6] == events.times, sa_sa_p6[pos_p6], 1.0).astype(np.float32)
            else:
                events.amplitudes = np.ones(len(events.times), dtype=np.float32)
    n_ks4_dups = 0
    if ks4_arch and len(events.times) > 1:
        events.times, events.labels, events.amplitudes, n_ks4_dups = remove_same_unit_duplicates(
            events.times, events.labels, events.amplitudes, dt=15
        )
        if n_ks4_dups > 0:
            log(f"  [Stage 6f] KS4 same-unit dedup (<=0.5ms): removed {n_ks4_dups:,} duplicate spikes")

    # Optional Post-Stage-6f Final Output Curation: runs AFTER all peeling (OMP, Pass 2, 6d, 6f)
    # so background peelers protect GT precision during matching and only final dirty/diffuse outputs are evicted!
    n_p6f_pk = n_p6f_mua = n_p6f_cnt = 0
    do_qc = bool(cfg.post_6f_curation) and len(units.waveforms) > 0
    do_split = bool(cfg.post_6f_static_split) and motion.states == 1 and len(events.times) >= 400
    split_details = []
    if do_qc or do_split:
        U_p6f = len(units.waveforms)
        ord_p6 = np.argsort(events.labels, kind="mergesort")
        us_p6 = events.labels[ord_p6]
        uu_p6, si_p6, ci_p6 = np.unique(us_p6, return_index=True, return_counts=True)
        u_map_p6 = {int(u): (int(s_i), int(c_i)) for u, s_i, c_i in zip(uu_p6, si_p6, ci_p6)}
        keep_p6 = np.ones(U_p6f, dtype=bool)
    if do_qc:
        from .metrics import refractory_stats as _ref_stats_p6f

        min_pk_p6f = float(cfg.post_6f_min_pk)
        mua_ct_p6f = float(cfg.post_6f_mua_max_contam)
        mua_rf_p6f = float(cfg.post_6f_mua_min_rf)
        mua_norm_p6f = float(cfg.post_6f_mua_max_norm)
        min_sp_p6f = int(ctx.budgets["min_output_spikes"])
        pk_p6f = np.max(np.abs(units.waveforms), axis=(1, 2))
        if motion.use_raw and units.bank is not None and units.bank.shape[1] == U_p6f:
            pk_p6f = np.maximum(pk_p6f, np.percentile(np.max(np.abs(units.bank), axis=(2, 3)), 75, axis=0))
        for u_i in range(U_p6f):
            if u_i not in u_map_p6:
                keep_p6[u_i] = False
                n_p6f_cnt += 1
                continue
            s_i, c_i = u_map_p6[u_i]
            if c_i < min_sp_p6f:
                keep_p6[u_i] = False
                n_p6f_cnt += 1
                continue
            if float(pk_p6f[u_i]) < min_pk_p6f:
                keep_p6[u_i] = False
                n_p6f_pk += 1
                continue
            tr_i = np.sort(events.times[ord_p6[s_i : s_i + c_i]])
            nr_i, ct_i, pr_i = _ref_stats_p6f(tr_i, fs, dur_s, ref_ms=1.5)
            rf_i = float(nr_i) / max(float(c_i), 1.0)
            norm_i = float(units.norms[u_i]) if u_i < len(units.norms) else float(np.linalg.norm(units.waveforms[u_i]))
            if (norm_i < mua_norm_p6f and nr_i >= 5 and ct_i > mua_ct_p6f and rf_i > mua_rf_p6f and pr_i < 0.005) or (
                nr_i >= 8 and ct_i > 0.80 and rf_i > 0.035 and pr_i < 0.001
            ):
                keep_p6[u_i] = False
                n_p6f_mua += 1
    if do_split:
        events.labels, parents, split_details = split_static_amplitude_modes(
            events.times,
            events.labels,
            events.amplitudes,
            n_samp,
            ord_p6,
            u_map_p6,
            keep_p6,
            reserved,
            small_groups=bool(cfg.post_6f_static_small_groups),
        )
        if len(parents):
            # Both modes share the fitted waveform basis. Do not rescale amplitudes.
            units.waveforms = np.concatenate((units.waveforms, units.waveforms[parents]))
            units.channels = np.concatenate((units.channels, units.channels[parents]))
            units.peaks = np.concatenate((units.peaks, units.peaks[parents]))
            units.norms = np.concatenate((units.norms, units.norms[parents]))
            keep_p6 = np.r_[keep_p6, np.ones(len(parents), dtype=bool)]
            log(f"  [Stage 6f] Stable amplitude splits: {len(parents)} (both modes retained)")
    if do_qc and not np.all(keep_p6):
        kp6 = np.flatnonzero(keep_p6)
        o2n6 = np.full(len(keep_p6), -1, dtype=np.int32)
        o2n6[kp6] = np.arange(len(kp6), dtype=np.int32)
        nu6 = o2n6[events.labels]
        vm6 = nu6 >= 0
        events.times, events.labels, events.amplitudes = events.times[vm6], nu6[vm6], events.amplitudes[vm6]
        units.waveforms, units.channels, units.peaks, units.norms = (
            units.waveforms[kp6],
            units.channels[kp6],
            units.peaks[kp6],
            units.norms[kp6],
        )
        log(
            f"  [Stage 6f] Post-peel output curation: kept {len(kp6) - len(split_details)}/{U_p6f} units "
            f"(pk_drop={n_p6f_pk}, mua_drop={n_p6f_mua}, cnt_drop={n_p6f_cnt})"
        )
    diag["role_4b_wide"] = dict(
        candidates=int(attn_info.get("wide_candidates", 0)),
        scanned=int(attn_info.get("wide_scanned", 0)),
        added=int(attn_info.get("wide_added", 0)),
    )
    diag["post_6f"] = dict(
        guard=guard,
        proposed=final_info["proposed"],
        accepted=final_info["accepted"],
        static_splits=split_details,
    )
    fit.verifier = None
    features.student = None
    if signal.zca is not None:
        close_zca_buffer(signal.zca, signal.path, unlink=True)
        signal.zca = None
    if signal.raw is not None:
        close_zca_buffer(signal.raw, signal.raw_path, unlink=True)
        signal.raw = None
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    close_zca_buffer(None, signal.path, unlink=True)
    close_zca_buffer(None, signal.raw_path, unlink=True)

    # FP screens use post-D1 IDs. Recover eligible residuals before M8.
    result = SortResult(
        spike_times=events.times,
        spike_labels=events.labels,
        spike_amplitudes=events.amplitudes,
        unit_ids=np.arange(len(units.waveforms), dtype=np.int32),
        templates=units.waveforms,
        template_channels=units.channels,
        template_norms=units.norms,
        unit_channels=units.peaks,
        timings=timings,
        diagnostics=diag,
    )
    log.task("Screen false positives", 0.35)
    t_filter = time.perf_counter()
    fp_info = filter_final_spikes(result, coords, fs, n_samp, fp_filter)
    detail["s6_fp_filter_s"] = time.perf_counter() - t_filter
    diag["post_6f"]["fp_filter"] = fp_info
    if "skipped" not in fp_info:
        log(
            f"  [Stage 6f] Final filter ({fp_filter}): excluded {fp_info['removed']:,} events "
            f"(tail={fp_info['tail']:,}, lag={fp_info['lag']:,}, both={fp_info['both']:,}) "
            f"in {detail['s6_fp_filter_s']:.2f}s"
        )

    log.task("Log-rate recovery", 0.66)
    t_recover = time.perf_counter()
    recovery = add_log_rate_spikes(result, log_rate, coords, dur_s)
    recovery["enabled"] = log_rate_enabled
    if not log_rate_enabled:
        recovery["skipped"] = "disabled"
    elif motion.states == 1:
        recovery["skipped"] = "single_state"
    elif fs != 30_000:
        recovery["skipped"] = "sampling_rate"
    diag["post_6f"]["log_rate"] = recovery
    detail["s6_log_rate_s"] = time.perf_counter() - t_recover
    if log_rate is not None:
        log(
            f"  [Stage 6f] Log-rate recovery: +{recovery['added']:,} events on {recovery['units']} units, "
            f"{recovery['skipped_units']} units over budget"
        )
    del log_rate

    log.task("M8 fragment merge", 0.85)
    t_m8 = time.perf_counter()
    m8 = merge_final_fragments(result, coords, fs, n_samp, enabled=cfg.post_6f_m8_15)
    detail["s6_m8_15_s"] = time.perf_counter() - t_m8
    diag["post_6f"]["m8_15"] = m8
    counts.merges += m8["accepted"]
    if m8["accepted"]:
        log(
            f"  [Stage 6f] M8_15: merged {m8['accepted']} fragments, reassigned {m8['moved']:,} spikes "
            f"and removed {m8['deduplicated']:,} duplicates in {detail['s6_m8_15_s']:.2f}s"
        )

    timings["s6_post_s"] = time.perf_counter() - t_post
    elapsed = time.perf_counter() - ctx.start
    detail["unattributed_s"] = elapsed - sum(timings.values())
    timings["wall_s"] = elapsed
    io["system_disks"] = {
        drive: dict(read_bytes=read - ctx.disks_before[drive][0], write_bytes=written - ctx.disks_before[drive][1])
        for drive, (read, written) in disk_counters().items()
        if drive in ctx.disks_before
    }
    io["verifier_cache"] = verifier_io_summary(io, cfg.verifier_cache_gib)
    log(
        f"  [Timing] P1 re-est={timings['s6_reest_s']:.2f}s, child rebuild={timings['s6_rebuild_s']:.2f}s, "
        f"merge re-est={timings['s6_merge_reest_s']:.2f}s, P2={timings['s6_sel_p2_s']:.2f}s "
        f"(OMP={detail['s6_mp2_s']:.2f}s, verify={detail.get('s6_p2_verify_s', 0):.2f}s), "
        f"other={detail['unattributed_s']:.2f}s"
    )
    diag["curation"] = dict(
        pre_merges=counts.pre_merges,
        drift_states=motion.states,
        isofit_dropped=counts.isofit_dropped,
        shadows_p1=counts.first_shadows,
        shadows_p2=counts.shadows,
        splits=counts.splits,
        rf_splits=counts.recordfit_splits,
        residual_added=counts.added,
        residual_rescued=counts.rescued,
        weak_boost_spikes=n_weak_boost_sp,
        ks4_dups=n_ks4_dups,
        merges=counts.merges,
    )

    if log.enabled:
        additions = f"+{recovery['added']:,}" if not recovery.get("skipped") else "skipped"
        qc_dropped = n_p6f_pk + n_p6f_mua + n_p6f_cnt
        log.finish(
            result,
            dur_s,
            f"QC -{qc_dropped} units | dedup -{n_ks4_dups:,} | D1 {len(split_details)}"
            f" | FP filter -{fp_info['removed']:,} | log-rate {additions} | M8 {m8['accepted']}",
        )
    if log.legacy:
        rt = dur_s / max(timings["wall_s"], 1e-6)
        print("-" * 92, flush=True)
        print(
            f"[VanillaSort DONE] Wall={timings['wall_s']:.2f}s ({rt:.1f}x realtime) | "
            f"Final: {len(result.unit_ids)} units, {len(result.spike_times):,} spikes | "
            f"(S1={timings['s1_zca_s'] + timings['s1_drift_s']:.1f}s, "
            f"S2={timings['s2_harvest_s'] + timings['s2_detect_s']:.1f}s, "
            f"S3+4={timings['s3_huidu_ft_s'] + timings['s4_huidu_denoise_s']:.1f}s, "
            f"S5={timings['s5_cluster_s'] + timings['s5b_prep_s']:.1f}s, "
            f"S6={sum(v for k, v in timings.items() if k.startswith('s6_')):.1f}s)",
            flush=True,
        )
        print("=" * 92, flush=True)

    return result
