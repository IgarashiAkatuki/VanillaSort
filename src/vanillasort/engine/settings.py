"""Configuration, workload budgets and typed sorting results."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

DEFAULT_BASELINE = "2026-12-27-log-rate"


@dataclass
class SortConfig:
    """Zero per-dataset magic parameters: every threshold scales from ZCA unit noise or probe pitch."""

    # Stage 1: Unified physical frontend
    bandpass_low_hz: float = 300.0
    bandpass_high_hz: float = 5000.0
    bandpass_order: int = 5
    zca_k_neighbors: int = 32
    zca_eps: float = 1e-2
    adaptive_car: str = "off"  # "off" | "auto" (distant-pair + even/odd checkerboard gated Smooth-CAR)
    det_input_mode: str = "zca"  # "zca" | "bp" (zero-RAM inverse M_bp -> native BP+AdapCAR+MAD for Stage 2!)
    det_zca_eps: float = 0.35  # Gentle ZCA (0.35) for Stage 2 detector (0.0=off)
    motion_correction: str = "auto"  # "auto" | "on" | "off"
    min_motion_pitch_frac: float = 0.25
    ks4_drift_align: bool = (
        True  # Item 3: KS4-style GPU iterative mean-fingerprint drift alignment + robust long-run gain calibration
    )
    drift_polar_eps: float = (
        0.25  # Stage 1b: Polar ZCA whitening regularization for Kriging warp (gated on |disp| >= 0.35*y_pitch; 0.0=off)
    )

    # Stage 2: On-the-fly distilled 1D-CNN detector (Route B) / stratified VanillaDet / threshold
    detector_mode: str = "distilled"  # "distilled" | "vanilladet" | "threshold"
    use_vanilladet_discovery: bool = True  # legacy alias when detector_mode="vanilladet"
    vanilladet_prob_thresh: float = 0.18  # Calibrated operating point with Event-SNR gate
    det_direct_keep: float | None = 0.35  # Polarity-neutral ranked Event-SNR gate direct-keep threshold (None=off)
    det_primary_snr: float = 3.2  # Ranked Event-SNR gate: primary channel max |sig| in +/-12 samples
    det_secondary_snr: float = 2.2  # Ranked Event-SNR gate: 2nd-channel max |sig| in +/-12 samples
    det_patch_stride: int = (
        4  # 4=disjoint strips | 2=50%-overlapping strips (eliminates strip-boundary S3-6 blind spots)
    )
    det_align_on_zca: bool = True  # Align +/-3 fine peaks on sharp ZCA instead of detector signal
    stage4_use_det_proj: bool = (
        False  # Zero-RAM Split-Domain: Stage 3-5a features in M_det domain, Stage 5b/6 on sharp ZCA
    )
    vanilladet_target_sec: float = 30.0  # Stratified coverage when detector_mode="vanilladet"
    distill_teacher_chunks: int = 1536  # ~2.8s GPU teacher scan across all 4ch patches
    distill_train_steps: int = 140  # ~1.0s GPU BF16 distillation of 45K-param 1D-CNN
    student_det_fast_bn: bool = False  # Optional eval-fused BatchNorm StudentConvDet (faster Stage 2)
    student_det_hid: int = 48  # StudentConvDet hidden width (48 default; 32 optional faster)
    det_harvest_max_events: int = 10000
    det_harvest_prob: float = 0.45
    n_temporal_pcs: int = 4
    n_template_pcs: int = 8
    use_template_basis: bool = True  # Fit U_t8 directly via Frobenius-optimal SVD of discovered multi-channel templates
    eb_smooth_drift: bool = (
        True  # Item 3: Cross-state Kriging-aligned Empirical-Bayes DriftBank + n_eff channel denoising
    )
    adaptive_tmpl_denoise: bool = (
        True  # Dynamic energy-ranked James-Stein channel soft-shrinkage + MP-SVD low-rank template denoise
    )
    driftbank_v2: bool = (
        True  # DC-preserving Kriging + Stage 6b cross-state peeled EB + Huber sub-sample aligned templates
    )
    th_universal: float = 5.2  # fallback threshold if detector_mode="threshold"
    detect_nms_samples: int = 18

    # Stage 3 & 4: HuiduRep per-recording adaptation & residual denoising backbone
    use_huidurep: bool = True
    distill_huidurep: bool = True  # On-the-fly ResStudentDenoiser distillation for Stage 4 (R^2>0.996, -245s on 1200s!)
    huidu_ft_steps: int = 60
    huidu_ft_lr: float = 5e-4
    huidu_ft_batch: int = 128
    huidu_blend_alpha: float = 0.50  # 50/50 residual blend: (1-a)*wPCA + a*Huidu_CleanFT
    huidu_max_channels: int = 11
    discover_cap_per_channel: int = 2400
    cluster_all_spikes: bool = True  # Pass ALL full-recording spikes to HuiduRep + FAISS kNN transfer
    cd_trim_frac: float = 0.0  # Within-cluster CD_TRIM25: trim bottom frac of det_s before template/DriftBank median
    enable_pre_omp_noise_gate: bool = (
        False  # Pre-OMP cross-fold held-out zb firewall (evicts noise clusters before OMP & Verifier)
    )
    pre_omp_min_zb: float = 3.35  # Minimum cross-fold held-out z_ho before OMP (universal [3.17, 3.50] gap)
    pre_omp_min_pk: float = 1.6  # Stage 5b pre-OMP template peak floor (ZCA sigma)
    pre_omp_glitch_filter: bool = False  # Stage 5b pre-OMP 1-sample glitch & edge-clipped peak screen
    stage6c_mua_firewall: bool = False  # Stage 6c post-RecordFit irreducible MUA firewall (before Pass 2 / 6d / 6f)
    stage6c_mua_max_contam: float = 0.45
    stage6c_mua_min_rf: float = 0.020
    residual_min_pk: float = 1.50  # Stage 6d minimum template peak amplitude (ZCA sigma)
    residual_dup_cos: float = 0.78  # Stage 6d base/candidate duplicate cosine reject threshold
    residual_min_zb: float | None = None  # Stage 6d held-out zb threshold (None -> pre_omp_min_zb)
    residual_strict_gate: bool = (
        False  # Stage 6d stricter nn_ok wing-bypass, refractory & post-OMP DriftBank dedup gate
    )
    post_6f_merge: bool = False  # Opt in to the final CCG merge independently of static amplitude splitting.
    post_6f_curation: bool = True  # Post-Stage-6f output curation (after all peeling finishes: drops diffuse pk<2.2 & irreducible MUA with 0 unpeeling harm!)
    post_6f_min_pk: float = 2.20  # Post-6f final peeled template peak floor (ZCA sigma)
    post_6f_mua_max_contam: float = 0.50
    post_6f_mua_min_rf: float = 0.007
    post_6f_mua_max_norm: float = 14.5

    # Stage 5: Non-parametric local graph clustering
    use_core21_features: str | bool = "auto"  # "auto" (EVR<0.91 -> Core21 U21_6 + 10D PCA) | "on" | "off"
    feature_evr_thresh: float = 0.91  # Intrinsic rank threshold: switch to Core21(6)+10D PCA when 4-PC EVR < 0.91 (high waveform/polarity diversity)
    cluster_pca_dims: int = 6
    knn_k: int = 16
    louvain_resolution: float = 0.55
    ks4_bipartite_cluster: bool | str = (
        "hnsw"  # Full-spike Stage 5 clustering when np_ev > discover_cap_per_channel ("hnsw"/True | "ks4_td" | False)
    )
    min_cluster_spikes: int = 15
    template_half_width: int = 20  # 41-sample template [-20..+20]
    template_channels: int = 24  # sparse multi-channel support per template

    # Stage 6: Backend mode ("pure_cluster" | "clean_omp1" | "full_2pass")
    backend_mode: str = "clean_omp1"  # Single-pass GPU (DriftBank) OMP + RecordFit 1D-ICL split!
    th_match_z: float = 4.3  # exact empirical matched-filter z-score (paired with SpikeVerifierNet)
    bonferroni_th_z: bool = False  # Optional Gaussian Bonferroni adjustment for scalar isofit (Route 1)
    post_omp_cos_ratio: float = 0.0  # Optional scalar post-OMP isolated cosine filter (Route 1: 0.70)
    post_omp_cos_min: float = 0.28  # Absolute floor for post-OMP isolated cosine filter
    post_omp_zres_k: float | None = None  # Optional protected residual energy z-score k*MAD (Route 1: 5.0)
    post_omp_cos_protect: float = 0.78  # Protect high-cosine drifting spikes from z_res drop
    use_neural_verifier: bool = True  # Per-recording self-supervised verifier (~2-6s GPU)
    verifier_arch: str = "cnn"  # "cnn" (SpikeVerifierNet) | "attn" (Multi-template Cross-Attention SpikeAttnRefiner)
    neural_verifier_thresh: float = 0.65  # Posterior P(true spike) threshold for verifier
    low_snr_verifier_cal: bool = False  # Plan 5: low-SNR upsampling in SpikeVerifierNet training
    enable_weak_recall_boost: bool = False  # Plan 1+5: conditioned full-rank lower-thresh re-match + high-tau refractory-braked recall boost for clean weak units!
    enable_post_attn_refiner: bool = True  # Plan 4 (NEW DEFAULT!): Post-Stage-6d Multi-Template Cross-Attention Refiner 2.0 (4/4 datasets clean sweep!)
    enable_role_4a: bool = (
        True  # Stage 6f Role 4A competitive reassignment/pruning (can gate/ablate vs Stage 6e MAP reassign)
    )
    role_4a_contam_gate: float = 0.35  # Gate Stage 6f Role 4A to contaminated units (c0 >= 0.35) or refractory violations (after Stage 6e MAP reassign)
    enable_clean_2pass: bool = (
        False  # Plan 3: Seeded Symmetric Clean 2-Pass Peeling ("先剥强、再聚弱") replacing patch-style Stage 6d!
    )
    pass1_min_snr: float = (
        8.5  # Plan 3 Pass-1 strong/medium unit SNR_eff cutoff (weak seeds + residual solved cleanly in Pass 2!)
    )
    pass2_th_match_z: float = (
        4.2  # Plan 3 Pass-2 weak-unit OMP z-score threshold (followed by dedicated Pass-2 SpikeVerifierNet)
    )
    attn_reassign: bool = True  # Allow SpikeAttnRefiner non-greedy reassignment to competing neighbor templates
    attn_reassign_thresh: float = 0.78  # Minimum neighbor posterior for non-greedy reassignment
    use_neural_unit_gate: bool = (
        True  # Unified Stage 6c: SpikeVerifierNet unit posteriors replace broken raw_cos/wing drops
    )
    neural_unit_min_p: float = 0.68  # Minimum unit mean posterior P for neural Stage 6c gate
    neural_unit_min_kf: float = 0.45  # Minimum unit OMP->verifier keep fraction for neural Stage 6c gate
    enable_pre_omp_unimodal_merge: bool = (
        True  # Pre-OMP RecordFit 1D-ICL unimodal dual: merges selection-biased twins before OMP!
    )
    amp_min: float = 0.45
    amp_max: float = 1.95
    enable_residual_discovery: bool = False
    enable_residual_rescue: bool = True  # Fast focused post-OMP peeled-residual weak-unit rescue (only rescans U_new!)
    residual_use_student_det: bool = (
        True  # Reuse Stage-2 distilled StudentConvDet (stride2, 0.12/0.30) + Pre-OMP zb + VerifierNet in Stage 6d!
    )
    residual_student_prob: float = 0.12
    residual_student_direct_keep: float = 0.30
    residual_student_stride: int = 4  # Slim Student-s4 6d (2x faster Stage 6d, preserves GT 61/104/172 + higher Mic/P!)
    residual_scan_target_s: float = 120.0  # Target uniformly-strided scan duration (s) for Stage 6d discovery
    residual_max_events: int = 100000  # Max residual discovery events fed into Stage 6d HuiduRep+Louvain
    residual_spatial_union: bool = (
        False  # Dual-Detector Stage 6d: union StudentConvDet with 2D spatial-pooled MF (catches broad S2-3!)
    )
    residual_spatial_th: float = 4.7  # Empirical MAD z-threshold for 2D spatial-pooled MF in Stage 6d union
    enable_selective_pass2: bool = True  # Lightweight clean-peeled Pass 2 re-match ONLY on validated RecordFit-split / CCG-merged units + local high-conf neighbors!
    selective_pass2_radius_um: float = 20.0  # Tight spatial overlap radius for dirty-unit Pass 2 competition (~1*pitch; protects clean units, Stage 6e handles outer MAP!)
    selective_pass2_reest_delta: float = (
        0.10  # Skip Pass-2 template re-est for non-core neighbors whose spike count changed < 10%
    )
    enable_recordfit_split: bool = True  # <1s CPU orthogonal-shape 1D tied-GMM + ICL post-OMP split
    recordfit_peel: bool = (
        False  # Raw ZCA + BF gate preserves all 256ch 600s valid splits (peel=True drops 39 valid splits)
    )
    recordfit_use_bf: bool = True  # Bayesian cross-partition refractory gate (prevents 600s over-splitting!)
    recordfit_before_merge: bool = (
        True  # Run RecordFit BEFORE CCG-Merge so ejected stray fragments re-merge into parents!
    )
    ks4_peeled_resplit: bool = True  # Item 2: KS4 collision-peeled drift-aligned multi-D recursive split (amplitude+shape + unweighted bimod + CCG/BF triple lock)
    ks4_resplit_v2: bool = True  # Backend B2: Unscreened full-unit peeled multi-D resplit with lag-invariant cosine + continuous drift dd_est + KS4 swarmsplitter lock
    ks4_merge_v2: bool = True  # Backend B1: Exact lag sign fix + close is_dm/low-exp false-merge holes + KS4 statistically-proven CCG merge (cos>=0.72 & 2x doublets)
    ks4_peeled_reassign: bool = True  # Backend B4: Exact full-rank collision-peeled local competitive MAP reassignment (with KS4 Gaussian amplitude prior + destination refractory guard)
    ks4_omp_amp_prior: float = 20.0  # Backend B5: KS4 Gaussian amplitude prior lambda (20.0) inside GPU OMP collision ranking so strong templates stop stealing weak-unit spikes during Pass 1/2 peeling
    th_residual: float = 5.2
    refractory_ms: float = 1.5
    merge_cosine_thresh: float = 0.84
    merge_max_contam: float = 0.18
    min_template_snr: float = 4.8  # exact matched-filter SNR_eff floor
    min_template_norm: float = 6.8  # 24-ch whitened norm floor
    relax_clean_low_snr: bool = True  # Protect clean-refractory low-rate S3-6 units in Stage 6c (with cosine guard)
    min_low_snr_cos: float = 0.46  # Minimum active-channel waveform cosine for relaxed low-SNR Stage 6c rescue
    min_output_spikes: int = 15

    # Compute / runtime
    dynamic_scaling: bool = False  # Optional duration/event/unit budget scaling (default False: Fixed+4+5+KS4-Arch dominates on 300s 384ch & synth)
    long_dur_scaling: bool = (
        False  # Item 4: Strictly dur_s > 300s variance/coverage scaling (bit-exact unchanged on dur_s <= 300s!)
    )
    ks4_arch: bool = True  # KS4-inspired Stage 6 upgrades: unified static/drift OMP amp_lo, static Verifier/Refiner amp cal, Role 4B weak-unit norm cap, censored-CCG + amp-mode merge guard & dt=15 dedup
    device: str = "cuda"
    chunk_samples: int = 65536
    # True: live/redirected progress, False: silent, "legacy": original detailed logs.
    verbose: bool | Literal["legacy"] = True
    seed: int = 42
    # P3. Stage 6 FP16 prefix filled during the first scan. Zero leaves it off.
    zca_cache_gib: float = 0.0
    # P2. Opt in with a positive host budget in GiB, e.g. verifier_cache_gib=8.
    # Zero keeps the regular prefetch path and still runs every verifier pass.
    verifier_cache_gib: float = 0.0
    # This guard applies only when post_6f_merge is enabled.
    post_6f_guard: str = "strict"  # "strict", "light" (low cosine plus contamination), or "off"
    post_6f_static_split: bool = True  # Preserve both stable amplitude modes on single-state recordings
    enable_role_4b_wide: bool = True  # A1. Screen broad, low-peak templates in multi-state KS4 mode.
    post_6f_static_small_groups: bool = True  # D1. Allow smaller samples in the static split tests.
    # Applied after QC and D1. "combined" adds fixed-lag screening to "tail".
    post_6f_fp_filter: str = "combined"  # "combined", "tail", or "off" (30 kHz only)
    # Opt-in P0 Recall recovery (OFF by default to keep baseline bit-exact until 2700s validation)
    recall_p0_dissolve_parasites: bool = (
        False  # P0_v2: dissolve parasitic dirty/lag-shifted clones & full-rank reassign clean spikes
    )
    # Refractory fragment consolidation after D1 and FP screening (30 kHz).
    post_6f_m8_15: bool = True
    # Residual recovery with a rate-dependent threshold and volume guard.
    # Multi-state KS4 mode, 30 kHz, between final FP screening and M8.
    post_6f_log_rate: bool = True


def resolve_dynamic_budgets(
    cfg: SortConfig,
    n_samples: int,
    n_channels: int,
    fs: float,
    *,
    n_det_events: int | None = None,
    n_units: int | None = None,
) -> dict[str, Any]:
    """Compute principled duration-, channel-, event-, and unit-scaled runtime budgets.
    Leaves short recordings (<=180s, <=128ch) identical to legacy defaults while scaling smoothly
    on long (300s-2700s) and high-channel (256-384ch) recordings. When `cfg.dynamic_scaling=False`,
    returns the exact fixed legacy config values."""
    dur_s = float(n_samples) / max(float(fs), 1.0)
    if not bool(getattr(cfg, "dynamic_scaling", True)):
        if bool(getattr(cfg, "long_dur_scaling", False)) and dur_s > 300.0:
            # Item 4 (Clean): Strictly dur_s > 300s scaling of ONLY template estimation variance caps,
            # wing wave pool, and Stage 6d residual scan coverage. Leaves short recordings (<=300s)
            # 100% BIT-EXACT unchanged, never raises min_output_spikes, and keeps cal_chunks=3 &
            # verifier/refiner budgets fixed (avoids DOWN-state 5th-pct noise underestimate on cortex!).
            sr_l = math.sqrt(dur_s / 300.0)
            res_scan_l = float(min(dur_s, max(float(cfg.residual_scan_target_s), min(300.0, 0.25 * dur_s))))
            res_max_l = int(np.clip(round(float(cfg.residual_max_events) * sr_l), int(cfg.residual_max_events), 200000))
            return dict(
                dur_s=dur_s,
                teacher_chunks=int(cfg.distill_teacher_chunks),
                harvest_max_events=int(cfg.det_harvest_max_events),
                huidu_ft_steps=int(cfg.huidu_ft_steps),
                discover_cap_per_ch=int(cfg.discover_cap_per_channel),
                min_cluster_spikes=int(cfg.min_cluster_spikes),
                min_output_spikes=int(cfg.min_output_spikes),
                tmpl_max_n=int(np.clip(round(256.0 * sr_l), 256, 512)),
                init_state_max_n=int(np.clip(round(160.0 * sr_l), 160, 320)),
                peel_state_max_n=int(np.clip(round(200.0 * sr_l), 200, 400)),
                peel_static_max_n=int(np.clip(round(300.0 * sr_l), 300, 600)),
                cal_chunks=3,
                wing_max_waves=int(np.clip(round(160.0 * sr_l), 160, 256)),
                res_scan_target_s=res_scan_l,
                res_max_events=res_max_l,
                verifier_n_train_pos=16000,
                verifier_train_steps=240,
                verifier_bg_chunks=4,
                refiner_n_train=32000,
                refiner_train_steps=320,
            )
        return dict(
            dur_s=dur_s,
            teacher_chunks=int(cfg.distill_teacher_chunks),
            harvest_max_events=int(cfg.det_harvest_max_events),
            huidu_ft_steps=int(cfg.huidu_ft_steps),
            discover_cap_per_ch=int(cfg.discover_cap_per_channel),
            min_cluster_spikes=int(cfg.min_cluster_spikes),
            min_output_spikes=int(cfg.min_output_spikes),
            tmpl_max_n=256,
            init_state_max_n=160,
            peel_state_max_n=200,
            peel_static_max_n=300,
            cal_chunks=3,
            wing_max_waves=160,
            res_scan_target_s=float(cfg.residual_scan_target_s),
            res_max_events=int(cfg.residual_max_events),
            verifier_n_train_pos=16000,
            verifier_train_steps=240,
            verifier_bg_chunks=4,
            refiner_n_train=32000,
            refiner_train_steps=320,
        )

    dur_ratio = max(1.0, dur_s / 180.0)
    ch_ratio = max(1.0, float(n_channels) / 128.0)
    sr_dur = math.sqrt(dur_ratio)

    # Stage 2: detector distillation & clean waveform harvest scale with sqrt(ch * duration)
    teacher_chunks = int(
        np.clip(
            round(float(cfg.distill_teacher_chunks) * math.sqrt(ch_ratio * max(1.0, dur_s / 300.0))),
            int(cfg.distill_teacher_chunks),
            3072,
        )
    )
    harvest_max_events = int(
        np.clip(
            round(float(cfg.det_harvest_max_events) * math.sqrt(ch_ratio * dur_ratio)),
            int(cfg.det_harvest_max_events),
            24000,
        )
    )
    huidu_ft_steps = int(
        np.clip(
            round(
                float(cfg.huidu_ft_steps) * ((harvest_max_events / max(float(cfg.det_harvest_max_events), 1.0)) ** 0.25)
            ),
            int(cfg.huidu_ft_steps),
            80,
        )
    )

    # Stage 4/5: clustering cap per channel scales gently with (dur_ratio, ev_per_ch)^0.28
    # (paired with log-amplitude stratified sampling + full-train split/merge so Louvain stays sharp!)
    if n_det_events is not None and n_det_events > 0:
        ev_per_ch = float(n_det_events) / max(float(n_channels), 1.0)
        ev_rate_per_ch = ev_per_ch / max(dur_s, 1.0)
        ev_ratio = max(1.0, ev_per_ch / 2500.0)
        ev_dens_factor = float(np.clip(math.sqrt(max(1.0, ev_rate_per_ch / 12.0)), 1.0, 1.25))
    else:
        ev_ratio = dur_ratio
        ev_dens_factor = 1.0

    discover_cap_per_ch = int(
        np.clip(
            round(float(cfg.discover_cap_per_channel) * (max(dur_ratio, ev_ratio) ** 0.25)),
            int(cfg.discover_cap_per_channel),
            3600,
        )
    )

    # Pre-OMP discovery seed floor (min_cluster_spikes) scales ONLY logarithmically with duration
    # so weak S3-6 units detected at low pre-OMP recall are NEVER dropped before OMP rescues them!
    # Post-OMP final unit floor (min_output_spikes) scales as dur_ratio^0.55 * ev_dens_factor (<=0.08 Hz)
    # AFTER OMP has recovered full spike trains, pruning long-recording 0.03 Hz ghost fragments cleanly.
    dur_pow = dur_ratio**0.55
    rate_cap = int(round(0.08 * dur_s))
    min_cluster_spikes = max(
        int(cfg.min_cluster_spikes),
        int(round(float(cfg.min_cluster_spikes) + 2.5 * math.log2(dur_ratio))),
    )
    min_output_spikes = max(
        int(cfg.min_output_spikes),
        min(
            max(int(cfg.min_output_spikes), rate_cap),
            int(round(float(cfg.min_output_spikes) * dur_pow * ev_dens_factor)),
        ),
    )

    # Template estimation waveform caps scale as sqrt(dur_ratio) for lower template variance on long runs
    tmpl_max_n = int(np.clip(round(256.0 * sr_dur), 256, 512))
    init_state_max_n = int(np.clip(round(160.0 * sr_dur), 160, 320))
    peel_state_max_n = int(np.clip(round(200.0 * sr_dur), 200, 360))
    peel_static_max_n = int(np.clip(round(300.0 * sr_dur), 300, 512))

    # Noise calibration & split-half wing wave pools scale smoothly with sqrt(dur_ratio)
    cal_chunks = int(np.clip(round(3.0 * sr_dur), 3, 7))
    wing_max_waves = int(np.clip(round(160.0 * sr_dur), 160, 256))
    verifier_bg_chunks = int(np.clip(round(4.0 * sr_dur), 4, 8))

    # Stage 6d residual weak-unit rescue budgets scale gently with duration & detected event density
    res_scan_target_s = float(min(dur_s, max(float(cfg.residual_scan_target_s), min(180.0, 0.25 * dur_s))))
    res_ev_scale = math.sqrt(max(1.0, res_scan_target_s / 120.0)) * (ch_ratio**0.25)
    res_max_events = int(
        np.clip(round(float(cfg.residual_max_events) * res_ev_scale), int(cfg.residual_max_events), 140000)
    )

    # Stage 6a SpikeVerifierNet & Stage 6f AttnRefiner self-supervised training budgets scale with U
    u_cnt = int(n_units or 0)
    verifier_n_train_pos = int(np.clip(max(16000, 20 * u_cnt), 16000, 32000))
    verifier_train_steps = int(np.clip(round(240.0 * math.sqrt(verifier_n_train_pos / 16000.0)), 240, 320))
    refiner_n_train = int(np.clip(max(32000, 44 * u_cnt), 32000, 56000))
    refiner_train_steps = int(np.clip(round(320.0 * math.sqrt(refiner_n_train / 32000.0)), 320, 420))

    return dict(
        dur_s=dur_s,
        teacher_chunks=teacher_chunks,
        harvest_max_events=harvest_max_events,
        huidu_ft_steps=huidu_ft_steps,
        discover_cap_per_ch=discover_cap_per_ch,
        min_cluster_spikes=min_cluster_spikes,
        min_output_spikes=min_output_spikes,
        tmpl_max_n=tmpl_max_n,
        init_state_max_n=init_state_max_n,
        peel_state_max_n=peel_state_max_n,
        peel_static_max_n=peel_static_max_n,
        cal_chunks=cal_chunks,
        wing_max_waves=wing_max_waves,
        res_scan_target_s=res_scan_target_s,
        res_max_events=res_max_events,
        verifier_n_train_pos=verifier_n_train_pos,
        verifier_train_steps=verifier_train_steps,
        verifier_bg_chunks=verifier_bg_chunks,
        refiner_n_train=refiner_n_train,
        refiner_train_steps=refiner_train_steps,
    )


@dataclass
class SortResult:
    """Output container for VanillaSort."""

    spike_times: np.ndarray  # int64 [N_spikes] sorted chronologically
    spike_labels: np.ndarray  # int32 [N_spikes] unit IDs (0..U-1)
    spike_amplitudes: np.ndarray  # float32 [N_spikes] matched amplitudes
    unit_ids: np.ndarray  # int32 [U]
    templates: np.ndarray  # float32 [U, 41, C_supp]
    template_channels: np.ndarray  # int32 [U, C_supp]
    template_norms: np.ndarray  # float32 [U]
    unit_channels: np.ndarray  # int32 [U] primary channel per unit
    timings: dict[str, float] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    # Sparse original rows omitted by the final event filter, including reason bits.
    excluded_spikes: np.ndarray | None = None

    # Sparse undo of label compaction, time shifts and duplicate removal.
    m8_history: dict[str, np.ndarray] | None = None
    # Indices of supplemental 4B events in the pre-M8 arrays.
    log_rate_rows: np.ndarray | None = None

    def before_m8_spikes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return the screened events with the original, pre-M8 unit labels."""
        current = self.spike_times, self.spike_labels, self.spike_amplitudes
        h = self.m8_history
        if h is None:
            return current
        retained = np.ones(len(current[0]), dtype=bool)
        retained[h["added_rows"]] = False
        n = len(retained) - len(h["added_rows"]) + len(h["old_rows"])
        keep = np.ones(n, dtype=bool)
        keep[h["old_rows"]] = False
        times, labels, amplitudes = (np.empty(n, dtype=x.dtype) for x in current)
        times[keep] = self.spike_times[retained]
        labels[keep] = h["source_ids"][self.spike_labels[retained]]
        amplitudes[keep] = self.spike_amplitudes[retained]
        for out, key in zip((times, labels, amplitudes), ("time", "label", "amplitude")):
            out[h["old_rows"]] = h[key]
        return times, labels, amplitudes

    def before_log_rate_spikes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Get the screened event stream before supplemental 4B recovery and M8."""
        current = self.before_m8_spikes()
        rows = self.log_rate_rows
        if rows is None or not len(rows):
            return current
        keep = np.ones(len(current[0]), dtype=bool)
        keep[rows] = False
        return current[0][keep], current[1][keep], current[2][keep]

    def unfiltered_spikes(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Get times, labels and amplitudes immediately before final event filtering.

        Restore by row index so simultaneous spikes keep their order and amplitudes.
        Labels refer to the template bank before M8 compaction.
        """
        current = self.before_log_rate_spikes()
        excluded = self.excluded_spikes
        if excluded is None or not len(excluded):
            return current
        n = len(current[0]) + len(excluded)
        keep = np.ones(n, dtype=bool)
        keep[excluded["row"]] = False
        times, labels, amplitudes = (np.empty(n, dtype=x.dtype) for x in current)
        for out, values, field_name in zip((times, labels, amplitudes), current, ("time", "label", "amplitude")):
            out[keep] = values
            out[excluded["row"]] = excluded[field_name]
        return times, labels, amplitudes
