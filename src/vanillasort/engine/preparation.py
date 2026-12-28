"""Load the checkpoints, whiten the signal and estimate drift."""

from __future__ import annotations

import time

import numpy as np
import torch

from ..checkpoints import load_detector, load_huidurep
from .denoising import adapt_huidurep_backbone
from .detection import (
    detect_universal_gpu,
    detect_vanilladet_stratified_gpu,
    harvest_detector_clean_spikes,
)
from .discovery import discover_templates
from .distillation import detect_distilled_vanilladet_gpu
from .drift import estimate_and_register_drift
from .runtime import seed_torch
from .settings import DEFAULT_BASELINE, resolve_dynamic_budgets
from .state import (
    Features,
    Motion,
    RunContext,
    Templates,
    Traces,
)
from .streaming import disk_counters
from .whitening import gpu_bandpass_and_zca


def prepare_traces(ctx: RunContext, signal: Traces, motion: Motion, features: Features) -> None:
    """Load the checkpoints, whiten the signal and estimate drift."""
    cfg = ctx.cfg
    log = ctx.log
    source = ctx.source
    ckpt_cfg = ctx.checkpoints
    timings = ctx.timings
    diag = ctx.diagnostics
    detail = ctx.detail
    io = ctx.io

    fp_filter = cfg.post_6f_fp_filter
    if fp_filter not in ("combined", "tail", "off"):
        raise ValueError(f"Unknown post_6f_fp_filter: {fp_filter!r}")
    ctx.start = time.perf_counter()

    read_fn, n_samp, n_ch = source.read, source.samples, source.channels
    coords, fs = source.locations, source.fs
    dur_s = n_samp / fs
    ctx.device = torch.device(cfg.device)
    seed_torch(cfg.seed, ctx.device)
    np.random.seed(cfg.seed)

    log.start(ctx.start, ctx.device, n_ch, dur_s, fs, cfg)
    if log.legacy:
        print("=" * 92, flush=True)
        print(
            f"[VanillaSort | HuiduRep Backbone] {n_ch} ch x {dur_s:.1f}s @ {fs / 1000:.1f} kHz | "
            f"device={ctx.device} | huidurep={cfg.use_huidurep}(alpha={cfg.huidu_blend_alpha}) | "
            f"th_uni={cfg.th_universal} th_match_z={cfg.th_match_z}",
            flush=True,
        )
        print("=" * 92, flush=True)

    diag.update(default_baseline=DEFAULT_BASELINE, timing_detail=detail, io=io)
    ctx.disks_before = disk_counters()

    # Load pretrained VanillaDet & HuiduRep checkpoints
    t_load = time.perf_counter()
    features.detector = load_detector(ckpt_cfg, ctx.device)
    features.pretrained = load_huidurep(ckpt_cfg, ctx.device) if cfg.use_huidurep else None
    timings["load_models_s"] = time.perf_counter() - t_load
    log.advance("1a", "VanillaDet + HuiduRep" if cfg.use_huidurep else "VanillaDet")

    # Stage 1: Unified Physical Frontend (GPU Bandpass + Local ZCA + Early Drift)
    signal.zca, W_zca, zca_info = gpu_bandpass_and_zca(
        read_fn,
        n_samp,
        n_ch,
        fs,
        coords,
        low_hz=cfg.bandpass_low_hz,
        high_hz=cfg.bandpass_high_hz,
        order=cfg.bandpass_order,
        zca_k=cfg.zca_k_neighbors,
        zca_eps=cfg.zca_eps,
        adaptive_car=cfg.adaptive_car,
        det_input_mode=cfg.det_input_mode,
        det_zca_eps=cfg.det_zca_eps,
        gain_to_uV=source.gain,
        device=ctx.device,
        log_fn=log,
    )
    timings["s1_zca_s"] = zca_info["seconds"]
    signal.path = zca_info.pop("_zca_memmap_path", None)
    if hasattr(signal.zca, "io_stats"):
        io["raw"] = signal.zca.io_stats
    signal.projection = zca_info.get("M_det")
    signal.bias = zca_info.get("b_det")
    diag["zca"] = {k: v for k, v in zca_info.items() if k not in ("bp_landmarks", "z_bias", "M_det", "b_det")}

    log.advance("1b", f"{cfg.bandpass_low_hz:g}-{cfg.bandpass_high_hz:g} Hz | {zca_info.get('storage', 'ZCA')}")
    motion.info = estimate_and_register_drift(
        signal.zca,
        coords,
        fs,
        mode=cfg.motion_correction,
        min_pitch_frac=cfg.min_motion_pitch_frac,
        pre_landmarks=zca_info.get("bp_landmarks"),
        W_zca=W_zca,
        z_bias=zca_info.get("z_bias"),
        device=ctx.device,
        log_fn=log,
        keep_unwarped=True,
        ks4_drift_align=bool(cfg.ks4_drift_align),
        drift_polar_eps=float(cfg.drift_polar_eps),
    )
    zca_warped = motion.info.pop("_zca_warped", None)
    zca_warped_path = motion.info.pop("_zca_warped_path", None)
    signal.raw = motion.info.pop("_zca_unwarped", None)
    signal.raw_path = motion.info.pop("_zca_unwarped_path", None)
    if zca_warped is not None:
        # Zero-copy Stage 1b path: original `zca` stayed untouched as `zca_raw`,
        # and `zca_warped` holds the single-pass registered array for Stage 2-5!
        if hasattr(zca_warped, "io_stats"):
            io["warped"] = zca_warped.io_stats
        signal.raw = signal.zca
        signal.raw_path = signal.path
        signal.zca = zca_warped
        signal.path = zca_warped_path
    timings["s1_drift_s"] = motion.info["seconds"]
    diag["motion"] = motion.info
    motion.pitch = float(motion.info["pitch"])
    motion.active = bool(motion.info.get("active", False))
    drift_kind = ("nonrigid" if motion.info.get("nonrigid") else "rigid") if motion.active else "static"
    log.advance("2", f"{drift_kind} | span {motion.info.get('span_um', 0):.1f} um")

    ctx.budgets = resolve_dynamic_budgets(cfg, n_samp, n_ch, fs)


def find_units(ctx: RunContext, signal: Traces, motion: Motion, features: Features, units: Templates) -> tuple:
    """Detect events, adapt HuiduRep and discover the initial template set."""
    cfg = ctx.cfg
    log = ctx.log
    device = ctx.device
    ckpt_cfg = ctx.checkpoints
    n_samp = ctx.source.samples
    n_ch = ctx.source.channels
    coords = ctx.source.locations
    fs = ctx.source.fs
    dur_s = ctx.source.samples / ctx.source.fs
    timings = ctx.timings
    diag = ctx.diagnostics

    # Stage 2: Distilled 1D-CNN (100% scan) | Stratified VanillaDet | Threshold
    use_split_domain = bool(cfg.stage4_use_det_proj) and (signal.projection is not None)
    features.use_student = bool(cfg.residual_use_student_det) and bool(cfg.enable_residual_rescue)
    features.projection = None
    features.bias = None
    features.student = None
    ks4_arch = bool(cfg.ks4_arch)
    det_mode = str(cfg.detector_mode).lower()
    if det_mode == "distilled":
        features.times, det_c, det_s, w60_clean, features.temporal, features.basis, det_info = (
            detect_distilled_vanilladet_gpu(
                signal.zca,
                coords,
                fs,
                features.detector,
                int(ckpt_cfg["chunk_len"]),
                prob_thresh=cfg.vanilladet_prob_thresh,
                teacher_batch=ctx.teacher_batch,
                n_teacher_chunks=ctx.budgets["teacher_chunks"],
                train_steps=cfg.distill_train_steps,
                max_harvest_events=ctx.budgets["harvest_max_events"],
                huidu_k_ch=cfg.huidu_max_channels,
                n_temporal_pcs=cfg.n_temporal_pcs,
                n_template_pcs=cfg.n_template_pcs,
                pitch=motion.pitch,
                M_det=signal.projection,
                b_det=signal.bias,
                direct_keep=cfg.det_direct_keep,
                primary_snr=float(cfg.det_primary_snr),
                secondary_snr=float(cfg.det_secondary_snr),
                patch_stride=int(cfg.det_patch_stride),
                align_on_zca=bool(cfg.det_align_on_zca),
                harvest_on_det_proj=use_split_domain,
                return_student=features.use_student,
                ks4_arch=ks4_arch,
                student_fast_bn=bool(cfg.student_det_fast_bn),
                student_hid=int(cfg.student_det_hid),
                device=device,
                log_fn=log,
            )
        )
        features.projection = det_info.pop("_M_det_cal", None)
        features.bias = det_info.pop("_b_det_cal", None)
        features.student = det_info.pop("_student", None)
        U21_6 = det_info.pop("_U21_6", None)
        timings["s2_harvest_s"] = 0.0
        timings["s2_detect_s"] = det_info["seconds"]
        diag["harvest"] = det_info
        diag["detect"] = det_info
        eff_disc_dur_s = dur_s
        ctx.budgets = resolve_dynamic_budgets(cfg, n_samp, n_ch, fs, n_det_events=len(features.times))
        eff_min_cluster = ctx.budgets["min_cluster_spikes"]
        features.detector = None
        if device.type == "cuda":
            torch.cuda.empty_cache()
    elif det_mode == "vanilladet":
        features.times, det_c, det_s, w60_clean, features.temporal, features.basis, det_info = (
            detect_vanilladet_stratified_gpu(
                signal.zca,
                coords,
                fs,
                features.detector,
                int(ckpt_cfg["chunk_len"]),
                prob_thresh=cfg.vanilladet_prob_thresh,
                patch_stride=cfg.det_patch_stride,
                target_sec=cfg.vanilladet_target_sec,
                max_harvest_events=ctx.budgets["harvest_max_events"],
                huidu_k_ch=cfg.huidu_max_channels,
                n_temporal_pcs=cfg.n_temporal_pcs,
                n_template_pcs=cfg.n_template_pcs,
                pitch=motion.pitch,
                device=device,
                log_fn=log,
            )
        )
        U21_6 = det_info.pop("_U21_6", None)
        timings["s2_harvest_s"] = 0.0
        timings["s2_detect_s"] = det_info["seconds"]
        diag["harvest"] = det_info
        diag["detect"] = det_info
        eff_disc_dur_s = float(det_info.get("scanned_s", dur_s))
        cov_frac = float(det_info.get("cov_frac", 1.0))
        ctx.budgets = resolve_dynamic_budgets(cfg, n_samp, n_ch, fs, n_det_events=len(features.times))
        eff_min_cluster = max(
            10,
            min(
                ctx.budgets["min_cluster_spikes"],
                int(round(ctx.budgets["min_cluster_spikes"] * max(cov_frac / 0.16, 0.67))),
            ),
        )
        features.detector = None
        if device.type == "cuda":
            torch.cuda.empty_cache()
    else:
        w60_clean, features.temporal, features.basis, harv_info = harvest_detector_clean_spikes(
            signal.zca,
            coords,
            features.detector,
            int(ckpt_cfg["chunk_len"]),
            max_events=ctx.budgets["harvest_max_events"],
            prob_thresh=cfg.det_harvest_prob,
            huidu_k_ch=cfg.huidu_max_channels,
            n_temporal_pcs=cfg.n_temporal_pcs,
            n_template_pcs=cfg.n_template_pcs,
            device=device,
            log_fn=log,
        )
        U21_6 = harv_info.pop("_U21_6", None)
        timings["s2_harvest_s"] = harv_info["seconds"]
        diag["harvest"] = harv_info

        # Release Detector VRAM immediately before HuiduRep FT & GPU matching
        features.detector = None
        if device.type == "cuda":
            torch.cuda.empty_cache()

        features.times, det_c, det_s, det_info = detect_universal_gpu(
            signal.zca,
            coords,
            features.temporal,
            th_universal=cfg.th_universal,
            nms_samples=cfg.detect_nms_samples,
            pitch=motion.pitch,
            chunk_samples=cfg.chunk_samples,
            device=device,
            log_fn=log,
        )
        timings["s2_detect_s"] = det_info["seconds"]
        diag["detect"] = det_info
        eff_disc_dur_s = dur_s
        ctx.budgets = resolve_dynamic_budgets(cfg, n_samp, n_ch, fs, n_det_events=len(features.times))
        eff_min_cluster = ctx.budgets["min_cluster_spikes"]
    diag["dynamic_budgets"] = dict(ctx.budgets)
    if bool(cfg.dynamic_scaling):
        log(
            f"  [Budget]   Dynamic scaling (dur={dur_s:.0f}s, C={n_ch}, det={len(features.times):,}): "
            f"cap/ch={ctx.budgets['discover_cap_per_ch']}, min_sp={eff_min_cluster}/{ctx.budgets['min_output_spikes']}, "
            f"tmpl_n={ctx.budgets['tmpl_max_n']}/{ctx.budgets['init_state_max_n']}/{ctx.budgets['peel_state_max_n']}, "
            f"6d={ctx.budgets['res_scan_target_s']:.0f}s/{ctx.budgets['res_max_events'] // 1000}k"
        )

    # Stage 3: HuiduRep Per-Recording Noise2Self Adaptation (~1.7s GPU)
    log.advance("3", f"{len(features.times):,} events | {det_mode} | {eff_disc_dur_s:,.1f}s scanned")
    features.backbone, ft_info = adapt_huidurep_backbone(
        features.pretrained,
        w60_clean,
        steps=ctx.budgets["huidu_ft_steps"],
        lr=cfg.huidu_ft_lr,
        batch_size=cfg.huidu_ft_batch,
        blend_alpha=cfg.huidu_blend_alpha if cfg.use_huidurep else 0.0,
        device=device,
        log_fn=log,
    )
    features.pretrained = None
    timings["s3_huidu_ft_s"] = ft_info["seconds"]
    diag["huidu_ft"] = ft_info
    ft_status = "adapted" if ft_info.get("ft_accepted") else "pretrained"
    log.advance("4", f"HuiduRep {ft_status} | {ft_info.get('steps', 0)} steps" if cfg.use_huidurep else "disabled")

    # Stage 4 & 5: HuiduRep Residual Denoising + Local Graph Clustering + Dedup
    evr4_s2 = float(diag.get("harvest", {}).get("wpca4_evr", 1.0))
    c21_mode = cfg.use_core21_features
    if isinstance(c21_mode, bool):
        use_c21 = c21_mode and (U21_6 is not None)
    else:
        cm_s = str(c21_mode).lower()
        use_c21 = (U21_6 is not None) and (cm_s == "on" or (cm_s == "auto" and evr4_s2 < float(cfg.feature_evr_thresh)))
    features.embedding = U21_6 if use_c21 else features.temporal
    eff_pca_dims = max(int(cfg.cluster_pca_dims), 10) if use_c21 else int(cfg.cluster_pca_dims)
    if use_c21:
        log(
            f"  [Stage 4]  EVR-adaptive high-diversity mode: SVD4 EVR={evr4_s2:.3f} < {float(cfg.feature_evr_thresh):.2f} -> Core21 U21_6 + {eff_pca_dims}D PCA"
        )
    adap_dn = bool(cfg.adaptive_tmpl_denoise)
    units.waveforms, units.channels, units.peaks, _unit_cnts, disc_info = discover_templates(
        signal.zca,
        coords,
        fs,
        features.times,
        det_c,
        features.embedding,
        features.backbone,
        scores=det_s,
        cd_trim_frac=float(cfg.cd_trim_frac),
        huidu_k_ch=cfg.huidu_max_channels,
        discover_cap_per_ch=ctx.budgets["discover_cap_per_ch"],
        pca_dims=eff_pca_dims,
        knn_k=cfg.knn_k,
        louvain_res=cfg.louvain_resolution,
        min_cluster_spikes=eff_min_cluster,
        template_channels=cfg.template_channels,
        min_template_norm=max(5.8, cfg.min_template_norm - 1.2),
        effective_duration_s=eff_disc_dur_s,
        cluster_all_spikes=bool(cfg.cluster_all_spikes),
        M_feat=features.projection if use_split_domain else None,
        b_feat=features.bias if use_split_domain else None,
        adaptive_denoise=adap_dn,
        ks4_bipartite_cluster=cfg.ks4_bipartite_cluster,
        distill_huidurep=bool(cfg.distill_huidurep),
        tmpl_max_n=ctx.budgets["tmpl_max_n"],
        device=device,
        log_fn=log,
    )
    timings["s4_huidu_denoise_s"] = disc_info.get("s4_s", 0.0)
    timings["s5_cluster_s"] = disc_info.get("s5_s", 0.0)
    unit_ts = disc_info.pop("_unit_ts", None)
    unit_scores = disc_info.pop("_unit_scores", None)
    diag["discover"] = disc_info
    if log.key == "4":  # Early exit when no discovery events are available.
        log.advance("5", "no discovery events")
    return unit_ts, unit_scores
