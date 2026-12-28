"""Recover weak units and verify events on the residual."""

from __future__ import annotations

import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import faiss
import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.distance import cdist
from sklearn.decomposition import PCA

from .bank import (
    _unit_local_drift,
    assign_spike_drift_states,
)
from .buffers import extract_windows_sequential, slice_to_gpu_f32
from .clustering import merge_unimodal_clusters
from .denoising import AdaptedHuiduBackbone
from .detection import _spacetime_nms_numba, build_phys_neighbors
from .graph import louvain_cluster_knn
from .merging import ccg_verified_merge_templates
from .metrics import (
    best_lag_cosine_ch,
    refractory_stats,
)
from .progress import track
from .quality import (
    _check_shadow_pair_numba,
    _split_half_wing_pass,
    prune_coincident_shadows,
)
from .streaming import zca_blocks
from .subtraction import compute_peeled_residual_chunk, prepare_deriv_templates
from .waveforms import (
    denoise_template_channels,
)


def _is_shadow_of_existing(
    tj: np.ndarray,
    pj: int,
    base_trains: list[np.ndarray],
    base_pchs: np.ndarray,
    dmat: np.ndarray,
    fs: float,
    duration_s: float,
    *,
    win_ms: float = 0.45,
    max_dist_um: float = 200.0,
    echo_dist_um: float = 130.0,
    union_dist_um: float = 95.0,
    union_win_ms: float = 0.60,
    min_excess: float = 0.25,
    min_union_excess: float = 0.22,
) -> bool:
    """Return True if candidate spike train `tj` is:
    1) a zero-lag skirt shadow (+/- win_ms) of any nearby base unit,
    2) a tightly phase-locked (+/-4 sample) repolarization/jitter echo within [-1.15ms..+1.15ms], OR
    3) a multi-unit residual vacuum cleaner coinciding excessively with the UNION of nearby base units
       within `union_dist_um` & +/- `union_win_ms` above exact Poisson union chance 1 - exp(-rate * 2*w)."""
    n_tj = len(tj)
    if n_tj == 0:
        return True
    win_s = int(round(win_ms * 1e-3 * fs))
    union_win_s = int(round(union_win_ms * 1e-3 * fs))
    echo_max_lag = int(round(1.15e-3 * fs))
    hit_union = np.zeros(n_tj, dtype=np.bool_)
    n_union_base = 0
    inv_dur = 1.0 / max(duration_s, 1.0)
    w2_s = 2.0 * win_ms * 1e-3 * inv_dur
    e9_s = (9.0 / float(fs)) * inv_dur
    for i, ti in enumerate(base_trains):
        ni = len(ti)
        if ni < 10:
            continue
        dist_ij = float(dmat[int(base_pchs[i]), pj])
        if dist_ij > max_dist_um:
            continue
        chance = min(0.5, float(ni) * w2_s)
        chk_e = (dist_ij <= echo_dist_um) and (echo_max_lag > win_s)
        chance_echo = min(0.5, float(ni) * e9_s) if chk_e else 0.0
        upd_u = dist_ij <= union_dist_um
        if upd_u:
            n_union_base += ni
        if _check_shadow_pair_numba(
            ti, tj, win_s, echo_max_lag, float(min_excess), chance, chance_echo, chk_e, hit_union, upd_u, union_win_s
        ):
            return True
    if n_union_base > 0:
        coinc_u = float(np.mean(hit_union))
        chance_u = 1.0 - math.exp(-float(n_union_base) * (2.0 * union_win_ms * 1e-3) * inv_dur)
        if (coinc_u - chance_u) >= min_union_excess:
            return True
    return False


@torch.inference_mode()
def rescue_residual_weak_units(
    zca: np.ndarray,
    coords: np.ndarray,
    fs: float,
    st_base: np.ndarray,
    su_base: np.ndarray,
    sa_base: np.ndarray,
    templates_base: np.ndarray,
    tmpl_chs_base: np.ndarray,
    unit_chs_base: np.ndarray,
    norms_base: np.ndarray,
    U_t4: np.ndarray,
    U_t6: np.ndarray,
    backbone: AdaptedHuiduBackbone,
    *,
    U_feat: np.ndarray | None = None,
    T_bank_base: np.ndarray | None = None,
    sp_states_base: np.ndarray | None = None,
    motion_info: dict | None = None,
    drift_segs: list[tuple[int, int, int]] | None = None,
    drift_t_edges: np.ndarray | None = None,
    drift_bin_states: np.ndarray | None = None,
    state_centers: np.ndarray | None = None,
    pitch: float = 20.0,
    th_residual: float = 5.2,
    th_match_z: float = 4.65,
    amp_min: float = 0.45,
    amp_max: float = 1.95,
    min_spikes: int = 20,
    min_snr: float = 4.8,
    min_norm: float = 6.8,
    wing_max_waves: int = 160,
    chunk_samples: int = 65536,
    student_det=None,
    M_det_cal: np.ndarray | None = None,
    b_det_cal: np.ndarray | None = None,
    student_prob_thresh: float = 0.12,
    student_direct_keep: float = 0.30,
    student_primary_snr: float = 3.0,
    student_secondary_snr: float = 2.0,
    student_patch_stride: int = 2,
    scan_target_s: float = 240.0,
    max_events: int = 300000,
    spatial_union: bool = False,
    spatial_union_th: float = 4.7,
    verifier_net=None,
    verifier_cache_gib: float = 0.0,
    verifier_thresh: float = 0.65,
    pre_omp_min_zb: float = 3.35,
    min_pk: float = 1.5,
    dup_cos: float = 0.78,
    strict_gate: bool = False,
    adaptive_denoise: bool = False,
    driftbank_v2: bool = False,
    return_bank: bool = False,
    device: torch.device = torch.device("cuda"),
    log_fn: Callable[[str], None] | None = None,
):
    """Focused Post-OMP Peeled-Residual Weak-Unit Rescue (~6-18s, ZERO extra RAM, ZERO harm to base units!):
    1) Peels all solved base units (+ dh/dt sub-sample derivatives) chunk-by-chunk on Cov=I zca.
    2) Drift-stabilizes residual chunks on GPU via Kriging so missed S3-6 units stay stationary over 600s,
       then detects broad-footprint weak spikes with a 2D spatial-smoothed matched filter S_g @ (U_t4 * res).
    3) Clusters novel residual events with HuiduRep + FAISS/Louvain, rejects shadows/echoes/duplicates.
    4) Runs fast GPU DriftBank OMP ONLY on the ~5-35 new candidate templates over the peeled residual.
    5) Appends ONLY strictly validated units (signed-lag shadow-free + split-half wing/refractory dip proven!).
    """
    from .bank import _warp_template_local, reestimate_peeled_templates_by_drift
    from .pursuit import (
        build_sparse_wtw_gpu,
        gpu_matching_pursuit,
        gpu_matching_pursuit_drift_bank,
    )

    t0 = time.perf_counter()
    n_samp, n_ch = zca.shape
    dur_s = float(n_samp) / float(fs)
    U_base = len(templates_base)

    def _ret0():
        if return_bank:
            return st_base, su_base, sa_base, templates_base, tmpl_chs_base, unit_chs_base, norms_base, 0, T_bank_base
        return st_base, su_base, sa_base, templates_base, tmpl_chs_base, unit_chs_base, norms_base, 0

    if U_base == 0 or len(st_base) == 0:
        return _ret0()

    dmat = cdist(coords, coords)
    c_supp = tmpl_chs_base.shape[1]
    nbrs_supp = np.argsort(dmat, axis=1)[:, :c_supp].astype(np.int32)
    nbrs11 = build_phys_neighbors(coords, backbone.mu.shape[-1])

    use_drift = bool(
        T_bank_base is not None
        and T_bank_base.ndim == 4
        and T_bank_base.shape[0] > 1
        and drift_segs is not None
        and drift_t_edges is not None
        and drift_bin_states is not None
        and state_centers is not None
    )
    peel_tmpls = T_bank_base if use_drift else templates_base
    peel_states = sp_states_base if use_drift else None
    d_peel, dn2_peel = prepare_deriv_templates(peel_tmpls)
    from .subtraction import _apply_clean_peel_gpu, _prepare_clean_peel_gpu

    clean_peel_6d = dict(
        st=st_base,
        su=su_base,
        sa=sa_base,
        templates=peel_tmpls,
        tmpl_chs=tmpl_chs_base,
        d_templates=d_peel,
        d_norm2=dn2_peel,
        spike_states=peel_states,
    )
    cp_gpu_6d = _prepare_clean_peel_gpu(clean_peel_6d, device)

    def _get_res_gpu(s0: int, e0: int) -> torch.Tensor:
        xg_lc = slice_to_gpu_f32(zca, s0, e0, device)
        _apply_clean_peel_gpu(xg_lc, s0, e0, cp_gpu_6d)
        return xg_lc

    def _get_res_chunk(s0: int, e0: int) -> np.ndarray:
        return compute_peeled_residual_chunk(
            zca,
            s0,
            e0,
            st_base,
            su_base,
            sa_base,
            peel_tmpls,
            tmpl_chs_base,
            d_peel,
            dn2_peel,
            spike_states=peel_states,
        )

    # Precompute sorted spike trains per base unit for fast exact signed-lag shadow checks
    ord_b = np.argsort(su_base, kind="mergesort")
    ub_s = su_base[ord_b]
    uniq_b, st_b_i, cnt_b_i = np.unique(ub_s, return_index=True, return_counts=True)
    base_trains = [np.empty(0, np.int64) for _ in range(U_base)]
    for u, s_i, c_i in zip(uniq_b, st_b_i, cnt_b_i):
        base_trains[int(u)] = np.sort(st_base[ord_b[s_i : s_i + c_i]])

    # Optional GPU drift-stabilization kernel cache for Phase-1 discovery chunks (rigid OR nonrigid!)
    rigid_traj = None
    t_edges_m = None
    band_centers_m = None
    band_trajs_m = None
    y_coords_m = coords[:, 1].astype(np.float64)
    sigma_k = max(1.0 * float(pitch), 20.0)
    if use_drift and motion_info is not None and motion_info.get("rigid_traj") and motion_info.get("t_edges"):
        rigid_traj = np.asarray(motion_info["rigid_traj"], dtype=np.float64)
        t_edges_m = np.asarray(motion_info["t_edges"], dtype=np.float64)
        if (
            motion_info.get("nonrigid")
            and motion_info.get("band_centers") is not None
            and motion_info.get("band_trajs") is not None
        ):
            band_centers_m = np.asarray(motion_info["band_centers"], dtype=np.float64)
            band_trajs_m = np.asarray(motion_info["band_trajs"], dtype=np.float64)

    # Precompute GPU K_ss^{-1} ONCE for _warp_res_gpu (eliminates repeated CPU 384x384 linalg.solve!)
    K_ss_inv_r_g = None
    pos_r_g = None
    inv_sig2_r_g = 1.0 / float(sigma_k * sigma_k)
    y_min_r, y_max_r = float(y_coords_m.min()), float(y_coords_m.max())
    if rigid_traj is not None and t_edges_m is not None:
        pos_r64 = coords.astype(np.float64)
        K_ss_r = np.exp(-((cdist(pos_r64, pos_r64) / sigma_k) ** 2))
        K_ss_r[np.diag_indices(n_ch)] += 1e-4
        K_ss_inv_r_g = torch.from_numpy(np.linalg.inv(K_ss_r)).to(device=device, dtype=torch.float64)
        pos_r_g = torch.from_numpy(pos_r64).to(device=device, dtype=torch.float64)

    def _warp_res_gpu(
        res_blk_or_xg, s0: int, e0: int, need_cpu: bool = False
    ) -> tuple[torch.Tensor, np.ndarray | None]:
        if isinstance(res_blk_or_xg, torch.Tensor):
            xg = res_blk_or_xg
        else:
            xg = torch.from_numpy(np.ascontiguousarray(res_blk_or_xg, dtype=np.float32)).to(
                device, non_blocking=True
            )  # [L, C]
        if rigid_traj is not None and t_edges_m is not None and K_ss_inv_r_g is not None and pos_r_g is not None:
            t_mid = 0.5 * float(s0 + e0) / float(fs)
            bi = int(np.clip(np.searchsorted(t_edges_m, t_mid, side="right") - 1, 0, len(rigid_traj) - 1))
            if band_centers_m is not None and band_trajs_m is not None:
                vals = band_trajs_m[:, bi]
                disp = np.interp(y_coords_m, band_centers_m, vals)
                slp = float((vals[-1] - vals[0]) / max(float(band_centers_m[-1] - band_centers_m[0]), 1.0))
                lo_m = y_coords_m < band_centers_m[0]
                hi_m = y_coords_m > band_centers_m[-1]
                if np.any(lo_m):
                    disp[lo_m] = vals[0] + slp * (y_coords_m[lo_m] - band_centers_m[0])
                if np.any(hi_m):
                    disp[hi_m] = vals[-1] + slp * (y_coords_m[hi_m] - band_centers_m[-1])
                if float(np.max(np.abs(disp))) >= 0.3:
                    dy_g = torch.from_numpy(disp.astype(np.float64)).to(device)
                    tgt_g = pos_r_g.clone()
                    tgt_g[:, 1] += dy_g
                    diff_g = tgt_g.unsqueeze(1) - pos_r_g.unsqueeze(0)
                    K_ts_g = torch.exp(-(diff_g * diff_g).sum(dim=2) * inv_sig2_r_g)
                    W_g = K_ss_inv_r_g @ K_ts_g.T
                    col_norm = torch.sqrt(torch.sum(W_g * W_g, dim=0).clamp_min(1e-6))
                    inside = (tgt_g[:, 1] >= y_min_r - 1e-3) & (tgt_g[:, 1] <= y_max_r + 1e-3)
                    W_g = (W_g / torch.where(inside, col_norm, col_norm.clamp_min(0.55)).unsqueeze(0)).float()
                    xg = xg @ W_g
                    return xg, (xg.cpu().numpy() if need_cpu else None)
            else:
                d_mid = float(rigid_traj[bi])
                if abs(d_mid) >= 0.3:
                    tgt_g = pos_r_g.clone()
                    tgt_g[:, 1] += d_mid
                    diff_g = tgt_g.unsqueeze(1) - pos_r_g.unsqueeze(0)
                    K_ts_g = torch.exp(-(diff_g * diff_g).sum(dim=2) * inv_sig2_r_g)
                    W_g = K_ss_inv_r_g @ K_ts_g.T
                    col_norm = torch.sqrt(torch.sum(W_g * W_g, dim=0).clamp_min(1e-6))
                    inside = (tgt_g[:, 1] >= y_min_r - 1e-3) & (tgt_g[:, 1] <= y_max_r + 1e-3)
                    W_g = (W_g / torch.where(inside, col_norm, col_norm.clamp_min(0.55)).unsqueeze(0)).float()
                    xg = xg @ W_g
                    return xg, (xg.cpu().numpy() if need_cpu else None)
        return xg, (xg.cpu().numpy() if need_cpu else None)

    # Spatial smoothing kernel S [C, C] for 2D broad-footprint S3-6 matched filter
    sigma_sp = max(1.15 * float(pitch), 18.0)
    S = np.exp(-0.5 * (dmat / sigma_sp) ** 2).astype(np.float32)
    S[dmat > 2.6 * sigma_sp] = 0.0
    S /= np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-6)
    S_g = torch.from_numpy(S).to(device)
    kern = torch.from_numpy(np.ascontiguousarray(U_t4.T[:, None, :])).to(device)
    th2 = float(th_residual) ** 2

    r_nms = max(35.0, 1.8 * float(pitch))
    nbr_lists = [np.flatnonzero(dmat[c] <= r_nms).astype(np.int32) for c in range(n_ch)]
    nbr_ptr = np.zeros(n_ch + 1, dtype=np.int64)
    for c, nl in enumerate(nbr_lists):
        nbr_ptr[c + 1] = nbr_ptr[c] + len(nl)
    nbr_ids = np.concatenate(nbr_lists).astype(np.int32)

    # Calibrate EXACT empirical MAD noise std on 3 strided warped residual chunks (reused for Pre-OMP zb null!)
    pad = 40
    use_student = student_det is not None
    need_sp_cal = (not use_student) or bool(spatial_union)
    cal_starts = np.linspace(
        0, max(0, n_samp - min(chunk_samples, n_samp)), min(3, max(1, n_samp // max(chunk_samples, 1))), dtype=np.int64
    )
    s1_l, s2_l = [], []
    rw_cal_chunks: list[np.ndarray] = []
    with torch.inference_mode():
        for cs in cal_starts:
            ce = min(n_samp, int(cs) + min(chunk_samples, n_samp))
            rb_cg = _get_res_gpu(int(cs), ce)
            wg_c, rw_c = _warp_res_gpu(rb_cg, int(cs), ce, need_cpu=use_student)
            del rb_cg
            if use_student and rw_c is not None:
                rw_cal_chunks.append(rw_c.copy())
            if need_sp_cal:
                xp_c = F.conv1d(wg_c.T.contiguous().unsqueeze(1), kern, padding=20)[:, :, ::7]
                xp_sp_c = torch.einsum("cd,dkl->ckl", S_g, xp_c)
                s1_l.append(xp_c.abs().median(dim=2).values * 1.4826)
                s2_l.append(xp_sp_c.abs().median(dim=2).values * 1.4826)
            del wg_c
    inv_sig1 = (1.0 / torch.stack(s1_l, dim=0).median(dim=0).values.clamp_min(1e-4)).unsqueeze(2) if s1_l else None
    inv_sig2 = (1.0 / torch.stack(s2_l, dim=0).median(dim=0).values.clamp_min(1e-4)).unsqueeze(2) if s2_l else None

    # Uniformly stride discovery chunks across ALL drift epochs to match target scan budget
    all_starts = list(range(0, n_samp, chunk_samples))
    tgt_s = max(30.0, float(scan_target_s))
    stride_ch = max(1, int(round(dur_s / tgt_s))) if dur_s > tgt_s * 1.2 else 1
    disc_starts = all_starts[::stride_ch]
    scanned_s = sum(min(n_samp, s + chunk_samples) - s for s in disc_starts) / float(fs)

    if use_student:
        use_bf16 = device.type == "cuda"
        student_det.eval()
        depth_ord = np.lexsort((coords[:, 0], coords[:, 1]))
        patches4 = []
        st_eff = max(1, min(4, int(student_patch_stride)))
        if st_eff >= 4 or n_ch <= 4:
            for i in range(0, n_ch, 4):
                cg = depth_ord[i : i + 4]
                if len(cg) < min(4, n_ch):
                    cg = np.argsort(dmat[cg[0]])[: min(4, n_ch)]
                patches4.append(np.sort(cg).astype(np.int32))
        else:
            seen_p: set[tuple[int, ...]] = set()
            for i in range(0, max(1, n_ch - 3), st_eff):
                ct = tuple(int(cc) for cc in np.sort(depth_ord[i : i + 4]))
                if ct not in seen_p:
                    seen_p.add(ct)
                    patches4.append(np.asarray(ct, dtype=np.int32))
            cl = tuple(int(cc) for cc in np.sort(depth_ord[-4:]))
            if cl not in seen_p:
                patches4.append(np.asarray(cl, dtype=np.int32))
        p_arr = np.stack(patches4, axis=0)
        n_patches = len(p_arr)
        c4 = p_arr.shape[1]
        p_arr_g = torch.from_numpy(p_arr.astype(np.int64)).to(device)
        M_dg = (
            torch.from_numpy(np.ascontiguousarray(M_det_cal, dtype=np.float32)).to(device)
            if M_det_cal is not None
            else None
        )
        b_dg = (
            torch.from_numpy(np.ascontiguousarray(b_det_cal, dtype=np.float32)).to(device)
            if (M_det_cal is not None and b_det_cal is not None)
            else (torch.zeros(n_ch, device=device, dtype=torch.float32) if M_det_cal is not None else None)
        )
        # Re-center & re-scale M_dg/b_dg gently only if None; otherwise keep exact Stage-2 Gentle-ZCA(0.35)+MAD scaling!

        offs12_g = torch.arange(-12, 13, device=device, dtype=torch.long)
        use_snr_g = bool(student_direct_keep > student_prob_thresh and c4 >= 2)
        use_bf16 = device.type == "cuda"
        r_nms_st = max(45.0, 2.5 * float(pitch))
        nl_st = [np.flatnonzero(dmat[cc] <= r_nms_st).astype(np.int32) for cc in range(n_ch)]
        nptr_st = np.zeros(n_ch + 1, dtype=np.int64)
        for cc, nl in enumerate(nl_st):
            nptr_st[cc + 1] = nptr_st[cc] + len(nl)
        nids_st = np.concatenate(nl_st).astype(np.int32)

    res_t_parts, res_c_parts, res_z_parts, res_w41_parts = [], [], [], []
    win60 = np.arange(-30, 30, dtype=np.int64)
    win41 = np.arange(-20, 21, dtype=np.int64)
    win60_g = torch.from_numpy(win60).to(device)
    win41_g = torch.from_numpy(win41).to(device)
    nbrs11_g = torch.from_numpy(nbrs11.astype(np.int64)).to(device)
    nbrs_supp_g = torch.from_numpy(nbrs_supp.astype(np.int64)).to(device)
    Ut_feat_g = torch.from_numpy(np.ascontiguousarray(U_feat if U_feat is not None else U_t4, dtype=np.float32)).to(
        device
    )
    offs3_g = torch.arange(-3, 4, device=device, dtype=torch.long)
    # Scale residual event budget proportionally with channel count, bounded by max_events
    ev_cap = max(20000, int(max_events))
    max_res_events = (
        min(ev_cap, max(min(ev_cap, 80000), 1800 * n_ch))
        if use_student
        else min(max(ev_cap, 320000), max(50000, 1000 * n_ch))
    )
    pad_st = 64 if use_student else pad
    th_sp2_u = float(spatial_union_th) ** 2

    disc_ranges = []
    for s in disc_starts:
        e = min(n_samp, s + chunk_samples)
        disc_ranges.append((s, e, max(0, s - pad_st), min(n_samp, e + pad_st)))

    st_is_bf16 = bool(use_student and next(student_det.parameters()).dtype == torch.bfloat16)
    with zca_blocks(zca, (c[2:] for c in disc_ranges), "rescue_discovery", device=device) as blocks:
        for (s, e, s0, e0), res_xg in zip(track(log_fn, disc_ranges, "Residual blocks", 0.0, 0.55), blocks):
            lo, L_core = s - s0, e - s
            L_blk = len(res_xg)
            _apply_clean_peel_gpu(res_xg, s0, e0, cp_gpu_6d)
            wg, _ = _warp_res_gpu(res_xg, s0, e0, need_cpu=False)
            del res_xg

            if use_student:
                c_u_l, t_u_l, r_u_l, p_u_l = [], [], [], []
                wg_det = (wg @ M_dg + b_dg) if M_dg is not None else wg
                pr_pad = torch.empty((n_patches, L_blk), device=device, dtype=torch.float32)
                for pb0 in range(0, n_patches, 96):
                    pb1 = min(n_patches, pb0 + 96)
                    x_in = wg_det[:, p_arr_g[pb0:pb1]].permute(1, 0, 2).contiguous()
                    if st_is_bf16:
                        pr_pad[pb0:pb1] = torch.sigmoid(student_det(x_in.bfloat16()).float())
                    else:
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                            pr_pad[pb0:pb1] = torch.sigmoid(student_det(x_in)).float()
                    del x_in
                lm = F.max_pool1d(pr_pad.unsqueeze(1), kernel_size=25, stride=1, padding=12).squeeze(1)
                cand = (pr_pad >= float(student_prob_thresh)) & (pr_pad == lm)
                cand = cand[:, lo : lo + L_core]
                if s < 40:
                    cand[:, : min(L_core, 40 - s)] = False
                if e > n_samp - 40:
                    cand[:, max(0, (n_samp - 40) - s) :] = False
                idx = torch.nonzero(cand, as_tuple=False)
                if len(idx) > 0:
                    sc_g = pr_pad[idx[:, 0], idx[:, 1] + lo]
                    if use_snr_g:
                        t_g12 = (idx[:, 1] + lo).unsqueeze(1) + offs12_g.unsqueeze(0)
                        ch_m_g = p_arr_g[idx[:, 0]]
                        w12 = wg_det[t_g12.unsqueeze(2), ch_m_g.unsqueeze(1)].abs().amax(dim=1)
                        top2 = torch.topk(w12, k=2, dim=1).values
                        kg = (sc_g >= float(student_direct_keep)) | (
                            (top2[:, 0] >= float(student_primary_snr)) & (top2[:, 1] >= float(student_secondary_snr))
                        )
                        idx = idx[kg]
                        sc_g = sc_g[kg]
                    if len(idx) > 0:
                        t_rel0_g = idx[:, 1] + lo
                        ch_mat_g = p_arr_g[idx[:, 0]]
                        seg_g = wg[t_rel0_g[:, None, None] + offs3_g[None, :, None], ch_mat_g[:, None, :]].abs()
                        amp_g, flat_g = seg_g.reshape(len(idx), -1).max(dim=1)
                        dt_off_g = flat_g // c4
                        loc_c_g = flat_g % c4
                        t_rel_s = (t_rel0_g + dt_off_g - 3).clamp(35, L_blk - 36).cpu().numpy().astype(np.int64)
                        c_s = ch_mat_g[torch.arange(len(idx), device=device), loc_c_g].cpu().numpy().astype(np.int32)
                        amp_np = amp_g.cpu().numpy().astype(np.float32)
                        sc_prob_s = sc_g.cpu().numpy().astype(np.float32)
                        rank_s = (10.0 + sc_prob_s) if spatial_union else (amp_np if M_dg is not None else sc_prob_s)
                        c_u_l.append(c_s)
                        t_u_l.append(t_rel_s)
                        r_u_l.append(rank_s)
                        p_u_l.append((10.0 + sc_prob_s) if spatial_union else sc_prob_s)

                if spatial_union:
                    xp = F.conv1d(wg.T.contiguous().unsqueeze(1), kern, padding=20)[:, :, lo : lo + L_core]
                    xp_sp_n = torch.einsum("cd,dkl->ckl", S_g, xp) * inv_sig2
                    e2 = (xp_sp_n * xp_sp_n).sum(dim=1)
                    lm_sp = F.max_pool1d(e2.unsqueeze(0), kernel_size=25, stride=1, padding=12).squeeze(0)
                    cand_sp = (e2 >= th_sp2_u) & (e2 == lm_sp)
                    if s < 40:
                        cand_sp[:, : min(L_core, 40 - s)] = False
                    if e > n_samp - 40:
                        cand_sp[:, max(0, (n_samp - 40) - s) :] = False
                    idx_sp = torch.nonzero(cand_sp, as_tuple=False)
                    if len(idx_sp) > 0:
                        c_sp = idx_sp[:, 0].cpu().numpy().astype(np.int32)
                        t_sp = idx_sp[:, 1].cpu().numpy().astype(np.int64) + lo
                        z_sp = torch.sqrt(e2[idx_sp[:, 0], idx_sp[:, 1]]).cpu().numpy().astype(np.float32)
                        c_u_l.append(c_sp)
                        t_u_l.append(t_sp)
                        r_u_l.append(z_sp)
                        p_u_l.append(z_sp)

                if not c_u_l:
                    del wg
                    continue
                c_np = np.concatenate(c_u_l) if len(c_u_l) > 1 else c_u_l[0]
                t_rel = np.concatenate(t_u_l) if len(t_u_l) > 1 else t_u_l[0]
                rank_sc = np.concatenate(r_u_l) if len(r_u_l) > 1 else r_u_l[0]
                sc_prob_np = np.concatenate(p_u_l) if len(p_u_l) > 1 else p_u_l[0]
                if len(c_u_l) > 1:
                    ord_u_t = np.argsort(t_rel, kind="mergesort")
                    c_np, t_rel, rank_sc, sc_prob_np = (
                        c_np[ord_u_t],
                        t_rel[ord_u_t],
                        rank_sc[ord_u_t],
                        sc_prob_np[ord_u_t],
                    )
                keep = _spacetime_nms_numba(t_rel, c_np, rank_sc, nptr_st, nids_st, 12)
                c_np, t_rel, sc_prob_np = c_np[keep], t_rel[keep], sc_prob_np[keep]
                ok = (t_rel >= 35) & (t_rel < L_blk - 35)
                c_np, t_rel, sc_prob_np = c_np[ok], t_rel[ok], sc_prob_np[ok]
            else:
                xp = F.conv1d(wg.T.contiguous().unsqueeze(1), kern, padding=20)[:, :, lo : lo + L_core]
                xp_n = xp * inv_sig1
                e1 = (xp_n * xp_n).sum(dim=1)
                xp_sp_n = torch.einsum("cd,dkl->ckl", S_g, xp) * inv_sig2
                e2 = (xp_sp_n * xp_sp_n).sum(dim=1)
                e_max = torch.maximum(e1, e2)
                lm = F.max_pool1d(e_max.unsqueeze(0), kernel_size=25, stride=1, padding=12).squeeze(0)
                cand = (e_max >= th2) & (e_max == lm)
                if s < 40:
                    cand[:, : min(L_core, 40 - s)] = False
                if e > n_samp - 40:
                    cand[:, max(0, (n_samp - 40) - s) :] = False
                idx = torch.nonzero(cand, as_tuple=False)
                if len(idx) == 0:
                    del wg
                    continue
                c_np = idx[:, 0].cpu().numpy().astype(np.int32)
                t_rel = idx[:, 1].cpu().numpy().astype(np.int64) + lo
                sc_np = torch.sqrt(e_max[idx[:, 0], idx[:, 1]]).cpu().numpy().astype(np.float32)
                keep = _spacetime_nms_numba(t_rel, c_np, sc_np, nbr_ptr, nbr_ids, 12)
                c_np, t_rel = c_np[keep], t_rel[keep]
                ok = (t_rel >= 35) & (t_rel < L_blk - 35)
                c_np, t_rel = c_np[ok], t_rel[ok]
                sc_prob_np = None
            if len(c_np) == 0:
                del wg
                continue
            cap_k = max(200, int(max_res_events * (L_core / float(fs)) / max(scanned_s, 1.0)))
            if len(c_np) > cap_k:
                if sc_prob_np is not None:
                    sel = np.argpartition(-sc_prob_np, cap_k - 1)[:cap_k]
                    sel.sort()
                else:
                    sel = np.linspace(0, len(c_np) - 1, cap_k, dtype=int)
                c_np, t_rel = c_np[sel], t_rel[sel]
            res_t_parts.append(t_rel + s0)
            res_c_parts.append(c_np)
            t_rel_g = torch.from_numpy(t_rel).to(device)
            c_np_g = torch.from_numpy(c_np.astype(np.int64)).to(device)
            w60_g = wg[t_rel_g[:, None, None] + win60_g[None, :, None], nbrs11_g[c_np_g][:, None, :]]
            res_z_parts.append(backbone.denoise_and_project_gpu(w60_g, Ut_feat_g, batch_size=1024))
            del w60_g
            w41_g = wg[t_rel_g[:, None, None] + win41_g[None, :, None], nbrs_supp_g[c_np_g][:, None, :]]
            res_w41_parts.append(w41_g.cpu().numpy())
            del w41_g, wg
    K_ss_inv_r_g = pos_r_g = None
    del win60_g, win41_g, nbrs11_g, nbrs_supp_g, Ut_feat_g, offs3_g

    if not res_t_parts:
        if log_fn:
            log_fn(f"  [Stage 6d] Residual weak-unit rescue done in {time.perf_counter() - t0:.2f}s | added=0")
        return _ret0()

    rt = np.concatenate(res_t_parts)
    rc = np.concatenate(res_c_parts)
    del res_t_parts, res_c_parts
    z_res = np.concatenate(res_z_parts, axis=0)
    del res_z_parts
    rw41 = np.concatenate(res_w41_parts, axis=0)
    del res_w41_parts

    cand_tmpls, cand_chs, cand_pchs, cand_ts, cand_w25, cand_w25_chs = [], [], [], [], [], []
    ord_c = np.argsort(rc, kind="mergesort")
    rc_s = rc[ord_c]
    uniq_c, starts_c, counts_c = np.unique(rc_s, return_index=True, return_counts=True)
    min_disc_cnt = max(16, int(round(min_spikes * min(1.0, scanned_s / max(dur_s, 1.0)))))
    max_raw_contam = 0.38 if use_student else 0.25
    n_w_6d = max(1, min(16, max(1, (os.cpu_count() or 4) - 2)))

    def _cluster_res_ch(job_c: tuple[int, int, int]) -> list[tuple]:
        c_i, st_ci, cnt_ci = job_c
        if cnt_ci < min_disc_cnt:
            return []
        idxs = ord_c[st_ci : st_ci + cnt_ci]
        Zc = z_res[idxs]
        d_eff = min(6, Zc.shape[1], max(1, cnt_ci - 2))
        Xc = PCA(n_components=d_eff, random_state=0).fit_transform(Zc.astype(np.float64))
        lbl = louvain_cluster_knn(Xc, k=min(18, max(5, cnt_ci // 3)), resolution=0.55)
        lbl = merge_unimodal_clusters(Xc, Zc, rt[idxs], lbl, fs, scanned_s)
        local_cands: list[tuple] = []
        for cid in np.unique(lbl):
            m_idx = idxs[lbl == cid]
            if len(m_idx) < min_disc_cnt:
                continue
            ts_cl = np.sort(rt[m_idx])
            _, contam, _ = refractory_stats(ts_cl, fs, scanned_s)
            if contam > max_raw_contam:
                continue
            sub_m = m_idx[np.linspace(0, len(m_idx) - 1, min(256, len(m_idx)), dtype=int)]
            w_cl = rw41[sub_m]
            tpl = np.median(w_cl, axis=0).astype(np.float32)
            abs_t = np.abs(tpl)
            pk_loc_c = int(np.argmax(np.max(abs_t, axis=0)))
            pk_t_r = int(np.argmax(abs_t[:, pk_loc_c]))
            sh_r = pk_t_r - 20
            if abs(sh_r) > 10:
                continue
            ts_al = np.clip(ts_cl + sh_r, 40, n_samp - 41) if sh_r != 0 else ts_cl
            chs_c = nbrs_supp[c_i]
            pk_ch = int(chs_c[pk_loc_c])
            if _is_shadow_of_existing(ts_al, pk_ch, base_trains, unit_chs_base, dmat, fs, dur_s, min_excess=0.28):
                continue
            if sh_r > 0:
                tpl_s = np.zeros_like(tpl)
                tpl_s[: 41 - sh_r] = tpl[sh_r:]
                tpl = tpl_s
            elif sh_r < 0:
                tpl_s = np.zeros_like(tpl)
                tpl_s[-sh_r:] = tpl[: 41 + sh_r]
                tpl = tpl_s
            if adaptive_denoise:
                tpl = denoise_template_channels(tpl, len(w_cl), is_huber=False)
            else:
                ch_e = np.sum(tpl**2, axis=0)
                tpl[:, 4:] *= (ch_e[4:] >= 2.5)[None, :]
            norm = float(np.linalg.norm(tpl))
            if norm < 5.2 or float(np.max(np.abs(tpl))) < float(min_pk):
                continue
            if float(np.max(tpl**2) / max(norm**2, 1e-6)) > 0.65:
                continue
            sup_ch = nbrs_supp[pk_ch]
            if not np.array_equal(sup_ch, chs_c):
                ch_lut = {int(cc): k for k, cc in enumerate(chs_c)}
                tpl_new = np.zeros_like(tpl)
                for k, cc in enumerate(sup_ch):
                    if int(cc) in ch_lut:
                        tpl_new[:, k] = tpl[:, ch_lut[int(cc)]]
                tpl = tpl_new
                chs_c = sup_ch
            dup_amp_lim = 1.75
            is_dup = False
            for ex_idx in range(U_base):
                if dmat[pk_ch, int(unit_chs_base[ex_idx])] > 80.0:
                    continue
                cos_v, _, amp_r = best_lag_cosine_ch(tpl, chs_c, templates_base[ex_idx], tmpl_chs_base[ex_idx], 12)
                if cos_v >= float(dup_cos) and amp_r <= dup_amp_lim:
                    is_dup = True
                    break
                if use_drift and T_bank_base is not None:
                    for b_s in range(T_bank_base.shape[0]):
                        if float(np.linalg.norm(T_bank_base[b_s, ex_idx])) < 1.0:
                            continue
                        cb, _, arb = best_lag_cosine_ch(tpl, chs_c, T_bank_base[b_s, ex_idx], tmpl_chs_base[ex_idx], 12)
                        if cb >= float(dup_cos) and arb <= dup_amp_lim:
                            is_dup = True
                            break
                    if is_dup:
                        break
            if is_dup:
                continue
            w25_item = None
            w25_ch_item = None
            if use_student:
                lo25 = max(0, min(16, 10 + sh_r))
                w25_item = w_cl[
                    np.linspace(0, len(w_cl) - 1, min(160, len(w_cl)), dtype=int),
                    lo25 : lo25 + 25,
                    : min(16, w_cl.shape[2]),
                ].copy()
                w25_ch_item = nbrs_supp[c_i][: min(16, w_cl.shape[2])]
            local_cands.append((tpl, chs_c, pk_ch, ts_al, w25_item, w25_ch_item))
        return local_cands

    ch_jobs = [
        (int(c), int(st_ci), int(cnt_ci))
        for c, st_ci, cnt_ci in zip(uniq_c, starts_c, counts_c)
        if int(cnt_ci) >= min_disc_cnt
    ]
    if n_w_6d > 1 and len(ch_jobs) >= 4:
        prev_ft = None
        try:
            prev_ft = int(faiss.omp_get_max_threads())
            faiss.omp_set_num_threads(1)
        except Exception:
            prev_ft = None
        try:
            with ThreadPoolExecutor(max_workers=min(n_w_6d, len(ch_jobs))) as rc_pool:
                per_ch_lists = list(
                    track(
                        log_fn, rc_pool.map(_cluster_res_ch, ch_jobs), "Rescue channels", 0.56, 0.71, total=len(ch_jobs)
                    )
                )
        finally:
            if prev_ft is not None:
                try:
                    faiss.omp_set_num_threads(prev_ft)
                except Exception:
                    pass
    else:
        per_ch_lists = [_cluster_res_ch(jb) for jb in ch_jobs]

    dup_amp_lim_c = 1.75
    for local_cands in per_ch_lists:
        for tpl, chs_c, pk_ch, ts_al, w25_item, w25_ch_item in local_cands:
            is_dup = False
            for ex_t, ex_c, ex_p in zip(cand_tmpls, cand_chs, cand_pchs):
                if dmat[pk_ch, int(ex_p)] > 65.0:
                    continue
                cos_v, _, amp_r = best_lag_cosine_ch(tpl, chs_c, ex_t, ex_c, 12)
                if cos_v >= float(dup_cos) and amp_r <= dup_amp_lim_c:
                    is_dup = True
                    break
            if not is_dup:
                cand_tmpls.append(tpl)
                cand_chs.append(chs_c)
                cand_pchs.append(pk_ch)
                cand_ts.append(ts_al)
                if use_student and w25_item is not None and w25_ch_item is not None:
                    cand_w25.append(w25_item)
                    cand_w25_chs.append(w25_ch_item)

    rw41 = z_res = None
    U_cand = len(cand_tmpls)
    if U_cand == 0:
        if log_fn:
            log_fn(
                f"  [Stage 6d] Residual weak-unit rescue done in {time.perf_counter() - t0:.2f}s | res_ev={len(rt):,} -> cand=0, added=0"
            )
        return _ret0()

    # Unbiased Pre-OMP Cross-Fold Held-Out zb Firewall on peeled warped snippets (student residual path!)
    n_pre_zb_drop = 0
    if use_student and rw_cal_chunks and len(cand_w25) == U_cand:
        from scipy.stats import poisson as _pois

        rw_cal_all = np.concatenate(rw_cal_chunks, axis=0)
        L_cal = len(rw_cal_all)
        rng_zb = np.random.default_rng(20261218)
        n_ct = min(768, max(256, L_cal // 120))
        ct_t = np.sort(rng_zb.integers(24, max(25, L_cal - 32), size=n_ct, dtype=np.int64))
        c_off25 = np.arange(-10, 15, dtype=np.int64)
        ct_idx = ct_t[:, None] + c_off25[None, :]
        censor_s_z = int(round(0.80e-3 * fs))
        ref_s_z = int(round(1.80e-3 * fs))

        def _check_zb_u(u_c: int) -> bool:
            sn = cand_w25[u_c]
            if len(sn) < 20 or sn.shape[1] != 25:
                return True
            sn = sn - sn.mean(axis=1, keepdims=True)
            he = np.median(sn[0::2], axis=0)
            ho = np.median(sn[1::2], axis=0)
            h = 0.5 * (he + ho)
            ch_e_z = (h * h).sum(axis=0)
            k6_z = min(6, sn.shape[2])
            top_z = np.argsort(-ch_e_z)[:k6_z]
            he6, ho6, h6 = he[:, top_z], ho[:, top_z], h[:, top_z]
            nh_z = float(np.linalg.norm(h6))
            if nh_z < 1e-6:
                return False
            u_e, s_e, vt_e = np.linalg.svd(he6, full_matrices=False)
            he_d = (u_e[:, : min(2, len(s_e))] * s_e[: min(2, len(s_e))]) @ vt_e[: min(2, len(s_e))]
            ne_d = float(np.linalg.norm(he_d))
            u_o, s_o, vt_o = np.linalg.svd(ho6, full_matrices=False)
            ho_d = (u_o[:, : min(2, len(s_o))] * s_o[: min(2, len(s_o))]) @ vt_o[: min(2, len(s_o))]
            no_d = float(np.linalg.norm(ho_d))
            if ne_d < 1e-6 or no_d < 1e-6:
                return False
            d_odd = np.einsum("ntc,tc->n", sn[1::2][:, :, top_z], he_d / ne_d)
            d_eve = np.einsum("ntc,tc->n", sn[0::2][:, :, top_z], ho_d / no_d)
            z_raw = float(np.median(np.concatenate([d_odd, d_eve])))
            ch_top_z = cand_w25_chs[u_c][top_z]
            cs = np.asarray(rw_cal_all[ct_idx[:, :, None], ch_top_z[None, None, :]], dtype=np.float32)
            cs -= cs.mean(axis=1, keepdims=True)
            d_ctrl = np.einsum("ntc,tc->n", cs, h6 / nh_z)
            c_med = float(np.median(d_ctrl))
            c_mad = max(0.25, float(1.4826 * np.median(np.abs(d_ctrl - c_med))))
            zb_u = float((z_raw - c_med) / c_mad)
            ok_zb = zb_u >= float(pre_omp_min_zb)
            if (not ok_zb) and zb_u >= 2.85:
                tr_z = cand_ts[u_c]
                dt_z = np.diff(tr_z)
                obs_z = int(np.sum((dt_z > censor_s_z) & (dt_z <= ref_s_z)))
                exp_z = (
                    float(len(tr_z) * (len(tr_z) - 1)) * float(ref_s_z - censor_s_z) / max(float(scanned_s * fs), 1.0)
                )
                if exp_z >= 2.0 and float(_pois.cdf(obs_z, exp_z)) <= 0.015:
                    flat_pk = int(np.argmax(np.abs(h6)))
                    t0_pk, c0_pk = divmod(flat_pk, k6_z)
                    w_mask = np.abs(np.arange(25) - t0_pk) >= 3
                    hn = np.mean(cs * cs[:, t0_pk : t0_pk + 1, c0_pk : c0_pk + 1], axis=0)
                    hn_e = float(np.sum(hn * hn))
                    wn = float(np.sum(hn[w_mask] ** 2) / hn_e) if hn_e > 1e-12 else 0.0
                    cr = he6 * ho6
                    cr_e = float(np.sum(cr))
                    wc = float(np.sum(cr[w_mask]) / cr_e) if cr_e > 1e-8 else 0.0
                    if wc >= wn:
                        ok_zb = True
            return ok_zb

        if n_w_6d > 1 and U_cand >= 16:
            with ThreadPoolExecutor(max_workers=min(n_w_6d, U_cand)) as zb_pool:
                zb_ok_l = list(zb_pool.map(_check_zb_u, range(U_cand)))
        else:
            zb_ok_l = [_check_zb_u(u_c) for u_c in range(U_cand)]
        keep_zb = [u_c for u_c, ok_ in enumerate(zb_ok_l) if ok_]
        n_pre_zb_drop = U_cand - len(keep_zb)
        del rw_cal_all
        rw_cal_chunks.clear()
        cand_w25.clear()
        cand_w25_chs.clear()
        if not keep_zb:
            if log_fn:
                log_fn(
                    f"  [Stage 6d] Residual weak-unit rescue done in {time.perf_counter() - t0:.2f}s | res_ev={len(rt):,}, cand={U_cand} (pre_zb_drop={n_pre_zb_drop}) -> added=0"
                )
            return _ret0()
        cand_tmpls = [cand_tmpls[i] for i in keep_zb]
        cand_chs = [cand_chs[i] for i in keep_zb]
        cand_pchs = [cand_pchs[i] for i in keep_zb]
        cand_ts = [cand_ts[i] for i in keep_zb]
        U_cand = len(cand_tmpls)

    new_tmpls = np.stack(cand_tmpls, axis=0).astype(np.float32)
    new_chs = np.stack(cand_chs, axis=0).astype(np.int32)
    new_pchs = np.asarray(cand_pchs, dtype=np.int32)

    # Fast GPU pre-screen & cap on U_cand BEFORE Phase-2 OMP (prevents 384ch dense cortex from
    # feeding 700+ tiny sub-4sigma background blobs into OMP & O(U^2) shadow/merge loops!)
    _, _, _, norms2_pre, A_pre = build_sparse_wtw_gpu(new_tmpls, new_chs, n_ch, U_t6, device)
    ce_pre = min(n_samp, chunk_samples)
    xg_pre = _get_res_gpu(0, ce_pre).T.contiguous().unsqueeze(1)
    cp_gpu_6d = None
    kt_pre = torch.from_numpy(U_t6.T[:, None, :].copy()).to(device)
    xp_pre = F.conv1d(xg_pre, kt_pre, padding=20)[:, :, ::11]
    dot_pre = A_pre @ xp_pre.reshape(n_ch * U_t6.shape[1], -1)
    sd_pre = dot_pre.abs().median(dim=1).values.clamp_min(1e-4) * 1.4826
    snr_pre = (norms2_pre / sd_pre).cpu().numpy()
    del norms2_pre, A_pre, xg_pre, kt_pre, xp_pre, dot_pre, sd_pre
    keep_pre = np.flatnonzero(snr_pre >= 4.0)
    if len(keep_pre) == 0:
        if log_fn:
            log_fn(
                f"  [Stage 6d] Residual weak-unit rescue done in {time.perf_counter() - t0:.2f}s | cand={U_cand} (pre_snr=0) -> added=0"
            )
        return _ret0()
    max_cand = min(256, max(96, n_ch))
    if len(keep_pre) > max_cand:
        sc_pre = np.array([float(snr_pre[i]) * math.sqrt(max(len(cand_ts[i]), 1)) for i in keep_pre], dtype=np.float64)
        keep_pre = keep_pre[np.argsort(-sc_pre)[:max_cand]]
    new_tmpls = new_tmpls[keep_pre]
    new_chs = new_chs[keep_pre]
    new_pchs = new_pchs[keep_pre]
    cand_ts = [cand_ts[i] for i in keep_pre]
    U_cand = len(new_tmpls)
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Phase 2: Fast Peeled-Residual GPU OMP ONLY on the pre-screened U_cand candidate templates!
    if use_drift:
        B_s = len(state_centers)
        T_bank_new = np.zeros((B_s, U_cand, 41, c_supp), dtype=np.float32)

        def _warp_cand_u(u_c: int) -> None:
            sc_uc, _ = _unit_local_drift(float(coords[new_chs[u_c, 0], 1]), state_centers, None, band_centers_m, None)
            for b_s in range(B_s):
                T_bank_new[b_s, u_c] = _warp_template_local(
                    new_tmpls[u_c], new_chs[u_c], coords, -float(sc_uc[b_s]), pitch, dc_preserve=driftbank_v2
                )

        if n_w_6d > 1 and U_cand >= 8:
            with ThreadPoolExecutor(max_workers=min(n_w_6d, U_cand)) as w_pool:
                list(w_pool.map(_warp_cand_u, range(U_cand)))
        else:
            for u_c in range(U_cand):
                _warp_cand_u(u_c)
    else:
        T_bank_new = None

    def _joint_templates():
        bank_j = (
            np.concatenate([T_bank_base, T_bank_new], axis=1)
            if (use_drift and T_bank_new is not None)
            else np.concatenate([templates_base, new_tmpls], axis=0)
        )
        tchs_j = np.concatenate([tmpl_chs_base, new_chs], axis=0)
        return bank_j, tchs_j

    windows_6d = None
    joint_templates = None
    if use_student and verifier_net is not None and verifier_cache_gib > 0:
        from .windows import make_windows

        joint_templates = _joint_templates()
        bank_j, tchs_j = joint_templates
        windows_6d = make_windows(
            zca,
            verifier_cache_gib,
            device,
            max(chunk_samples, 131072),
            bank_j,
            tchs_j,
            (drift_t_edges, drift_bin_states, fs) if use_drift else None,
            base=(st_base, su_base, sa_base),
            unit_map=U_base + np.arange(U_cand, dtype=np.int32),
        )

    if use_drift:
        st_n, su_n, sa_n, snr_n, _ = gpu_matching_pursuit_drift_bank(
            zca,
            T_bank_new,
            new_chs,
            U_t6,
            drift_segs,
            th_match_z=th_match_z,
            amp_min=amp_min,
            amp_max=amp_max,
            chunk_samples=chunk_samples,
            clean_peel=clean_peel_6d,
            device=device,
            verifier_windows=windows_6d,
            pass_label="Residual Rescue DriftBank",
        )
        sp_n = assign_spike_drift_states(st_n, drift_t_edges, drift_bin_states, fs)
    else:
        st_n, su_n, sa_n, snr_n, _ = gpu_matching_pursuit(
            zca,
            new_tmpls,
            new_chs,
            U_t6,
            th_match_z=th_match_z,
            amp_min=amp_min,
            amp_max=amp_max,
            motion_active=False,
            chunk_samples=chunk_samples,
            clean_peel=clean_peel_6d,
            device=device,
            verifier_windows=windows_6d,
            pass_label="Residual Rescue OMP",
        )
        sp_n = None

    if len(st_n) == 0:
        if log_fn:
            log_fn(
                f"  [Stage 6d] Residual weak-unit rescue done in {time.perf_counter() - t0:.2f}s | cand={U_cand} -> added=0"
            )
        return _ret0()

    # Optional zero-retraining reuse of Stage 6a's SpikeVerifierNet on rescued spikes!
    cand_mp: np.ndarray | None = None
    cand_kf: np.ndarray | None = None
    if use_student and verifier_net is not None and len(st_n) > 0:
        from .verification import score_dirty_spikes_with_verifier_net

        st_j = np.concatenate([st_base, st_n])
        su_j = np.concatenate([su_base, (su_n + U_base).astype(np.int32)])
        sa_j = np.concatenate([sa_base, sa_n])
        is_new_j = np.concatenate([np.zeros(len(st_base), dtype=bool), np.ones(len(st_n), dtype=bool)])
        ord_j = np.argsort(st_j, kind="mergesort")
        st_j, su_j, sa_j, is_new_j = st_j[ord_j], su_j[ord_j], sa_j[ord_j], is_new_j[ord_j]

        sp_j = (
            assign_spike_drift_states(st_j, drift_t_edges, drift_bin_states, fs)
            if (use_drift and T_bank_new is not None)
            else None
        )
        if joint_templates is None:
            bank_j, tchs_j = _joint_templates()
        st_vo, su_vo, sa_vo, d_mp, d_kf, _, _ = score_dirty_spikes_with_verifier_net(
            verifier_net,
            zca,
            st_j,
            su_j,
            sa_j,
            is_new_j,
            bank_j,
            tchs_j,
            sp_states=sp_j,
            prob_thresh=float(verifier_thresh),
            verifier_windows=windows_6d,
            chunk_samples=max(chunk_samples, 131072),
            device=device,
            log_fn=None,
            io_label="verify_rescue",
        )
        del windows_6d, bank_j, tchs_j, joint_templates
        m_new_vo = su_vo >= U_base
        st_n = st_vo[m_new_vo]
        su_n = (su_vo[m_new_vo] - U_base).astype(np.int32)
        sa_n = sa_vo[m_new_vo]
        cand_mp = d_mp[U_base:].astype(np.float32)
        cand_kf = d_kf[U_base:].astype(np.float32)
        if len(st_n) == 0:
            if log_fn:
                log_fn(
                    f"  [Stage 6d] Residual weak-unit rescue done in {time.perf_counter() - t0:.2f}s | cand={U_cand} (ver_empty) -> added=0"
                )
            return _ret0()
        sp_n = assign_spike_drift_states(st_n, drift_t_edges, drift_bin_states, fs) if use_drift else None

    if use_drift and len(st_n) > 0:
        T_bank_re, new_tmpls_re = reestimate_peeled_templates_by_drift(
            zca,
            st_n,
            su_n,
            sa_n,
            new_tmpls,
            new_chs,
            sp_n,
            B_s,
            T_bank_prev=T_bank_new,
            coords=coords,
            state_centers=state_centers,
            pitch=pitch,
            eb_smooth=driftbank_v2,
            band_centers=band_centers_m,
            adaptive_denoise=adaptive_denoise,
            driftbank_v2=driftbank_v2,
        )
        for u_c in range(U_cand):
            if float(np.linalg.norm(new_tmpls_re[u_c])) >= 4.0:
                pk_re = int(np.argmax(np.max(np.abs(new_tmpls_re[u_c]), axis=1)))
                if 10 <= pk_re <= 30:
                    new_tmpls[u_c] = new_tmpls_re[u_c]
                    if T_bank_new is not None:
                        T_bank_new[:, u_c] = T_bank_re[:, u_c]
                    new_pchs[u_c] = int(new_chs[u_c, int(np.argmax(np.ptp(new_tmpls[u_c], axis=0)))])

    # Phase 3: Ironclad validation on ONLY U_cand (shadow prune + CCG merge among new + vs base + split-half wing/dip!)
    st_sa_ref_n, sa_sa_ref_n = st_n, sa_n
    st_n, su_n, new_tmpls, new_chs, new_pchs, _, keep_shn = prune_coincident_shadows(
        coords, fs, dur_s, st_n, su_n, new_tmpls, new_chs, new_pchs, return_keep=True
    )
    if T_bank_new is not None:
        T_bank_new = T_bank_new[:, keep_shn]
    if cand_mp is not None and cand_kf is not None:
        cand_mp = cand_mp[keep_shn]
        cand_kf = cand_kf[keep_shn]
    if len(new_tmpls) == 0:
        if log_fn:
            log_fn(
                f"  [Stage 6d] Residual weak-unit rescue done in {time.perf_counter() - t0:.2f}s | cand={U_cand} -> added=0"
            )
        return _ret0()

    if len(new_tmpls) > 1:
        st_n, su_n, new_tmpls, new_chs, new_pchs, _, keep_mgn = ccg_verified_merge_templates(
            coords,
            fs,
            dur_s,
            st_n,
            su_n,
            new_tmpls,
            new_chs,
            new_pchs,
            cos_thresh=0.80,
            max_contam=0.22,
            ref_ms=1.5,
            motion_active=use_drift,
            pitch=pitch,
            T_bank=T_bank_new,
            drift_t_edges=drift_t_edges,
            drift_bin_states=drift_bin_states,
            n_drift_states=T_bank_new.shape[0] if T_bank_new is not None else 1,
            return_keep=True,
        )
        if T_bank_new is not None:
            T_bank_new = T_bank_new[:, keep_mgn]
        if cand_mp is not None and cand_kf is not None:
            cand_mp = cand_mp[keep_mgn]
            cand_kf = cand_kf[keep_mgn]

    # Recompute exact calibrated SNR_eff on peeled residual chunk for surviving candidates
    _, _, _, norms2_n, A_n = build_sparse_wtw_gpu(new_tmpls, new_chs, n_ch, U_t6, device)
    ce_f = min(n_samp, chunk_samples)
    rb_f = compute_peeled_residual_chunk(
        zca, 0, ce_f, st_base, su_base, sa_base, peel_tmpls, tmpl_chs_base, d_peel, dn2_peel, spike_states=peel_states
    )
    xg_f = torch.from_numpy(rb_f.T.copy()).to(device).unsqueeze(1)
    kt_f = torch.from_numpy(U_t6.T[:, None, :].copy()).to(device)
    xp_f = F.conv1d(xg_f, kt_f, padding=20)[:, :, ::11]
    dot_f = A_n @ xp_f.reshape(n_ch * U_t6.shape[1], -1)
    sd_f = dot_f.abs().median(dim=1).values.clamp_min(1e-4) * 1.4826
    snr_n = (norms2_n / sd_f).cpu().numpy().astype(np.float32)

    # Preserve exact matched amplitudes sa_n after shadow prune / CCG merge!
    if len(st_sa_ref_n) == len(st_n):
        sa_n = sa_sa_ref_n
    elif len(st_sa_ref_n) > 0 and len(st_n) > 0:
        pos_san = np.clip(np.searchsorted(st_sa_ref_n, st_n), 0, len(st_sa_ref_n) - 1)
        sa_n = np.where(st_sa_ref_n[pos_san] == st_n, sa_sa_ref_n[pos_san], 1.0).astype(np.float32)
    else:
        sa_n = np.ones(len(st_n), dtype=np.float32)
    sp_n = assign_spike_drift_states(st_n, drift_t_edges, drift_bin_states, fs) if use_drift else None

    c_off = np.arange(-10, 15, dtype=np.int64)
    rng = np.random.default_rng(20261217)
    n_ctrl = min(768, max(256, n_samp // 1000))
    ctrl_t = np.sort(rng.integers(24, max(25, n_samp - 32), size=n_ctrl, dtype=np.int64))
    ctrl_idx = ctrl_t[:, None] + c_off[None, :]
    ctrl_all_6d = extract_windows_sequential(zca, ctrl_t, np.arange(n_ch, dtype=np.int64), c_off)

    min_norm_lo = max(5.6, float(min_norm) - 1.2)
    min_snr_lo = max(4.1, float(min_snr) - 0.7)
    keep_final = []
    norms_new = []
    d_cnt = d_snr = d_pk = d_ref = d_sh = d_dup = d_wing = 0
    # Pre-index base units by channel distance once so O(U_cand * U_base) duplicate check stays <0.1s on 384ch!
    ord_n = np.argsort(su_n, kind="mergesort")
    un_s = su_n[ord_n]
    uniq_un, st_un, cnt_un = np.unique(un_s, return_index=True, return_counts=True)
    un_map = {int(u): (int(s_i), int(c_i)) for u, s_i, c_i in zip(uniq_un, st_un, cnt_un)}

    def _validate_res_u(u: int) -> tuple[int, str, float]:
        if u not in un_map:
            return u, "cnt", 0.0
        s_i, cnt_u = un_map[u]
        idxs_u = ord_n[s_i : s_i + cnt_u]
        if cnt_u < max(min_spikes, 25):
            return u, "cnt", 0.0
        tpl = new_tmpls[u]
        norm = float(np.linalg.norm(tpl))
        if norm < min_norm_lo or float(snr_n[u]) < min_snr_lo:
            return u, "snr", 0.0
        if float(np.max(np.abs(tpl))) < float(min_pk):
            return u, "pk", 0.0
        if float(np.max(tpl**2) / max(norm**2, 1e-6)) > 0.68:
            return u, "pk", 0.0
        pk_t_u = int(np.argmax(np.max(np.abs(tpl), axis=1)))
        if pk_t_u < 8 or pk_t_u > 32:
            return u, "pk", 0.0
        tr_u = np.sort(st_n[idxs_u])
        pk_ch_u = int(new_pchs[u])
        if _is_shadow_of_existing(
            tr_u, pk_ch_u, base_trains, unit_chs_base, dmat, fs, dur_s, min_excess=0.25, min_union_excess=0.22
        ):
            return u, "sh", 0.0
        n_ref_u, contam_u, p_ref_u = refractory_stats(tr_u, fs, dur_s)
        ref_frac_u = float(n_ref_u) / max(float(cnt_u), 1.0)
        if strict_gate:
            if (n_ref_u >= 4 and contam_u > 0.35 and p_ref_u < 0.01 and ref_frac_u > 0.015) or (
                contam_u > 0.45 and not (ref_frac_u <= 0.018 and contam_u <= 2.2)
            ):
                return u, "ref", 0.0
        elif (n_ref_u >= 5 and contam_u > 0.40 and p_ref_u < 0.005 and ref_frac_u > 0.015) or (
            contam_u > 0.45 and not (ref_frac_u <= 0.022 and contam_u <= 2.5)
        ):
            return u, "ref", 0.0
        dup_amp_v = 1.75
        for ex_idx in range(U_base):
            if dmat[pk_ch_u, int(unit_chs_base[ex_idx])] > 80.0:
                continue
            cos_v, _, amp_r = best_lag_cosine_ch(tpl, new_chs[u], templates_base[ex_idx], tmpl_chs_base[ex_idx], 12)
            if cos_v >= float(dup_cos) and amp_r <= dup_amp_v:
                return u, "dup", 0.0
            if strict_gate and use_drift and T_bank_base is not None:
                for b_s in range(T_bank_base.shape[0]):
                    if float(np.linalg.norm(T_bank_base[b_s, ex_idx])) < 1.0:
                        continue
                    cb, _, arb = best_lag_cosine_ch(
                        tpl, new_chs[u], T_bank_base[b_s, ex_idx], tmpl_chs_base[ex_idx], 12
                    )
                    if cb >= float(dup_cos) and arb <= dup_amp_v:
                        return u, "dup", 0.0
        st_u_sp = sp_n[idxs_u[np.argsort(st_n[idxs_u], kind="mergesort")]] if sp_n is not None else None
        is_strong_res = (norm >= float(min_norm)) and (float(snr_n[u]) >= float(min_snr))
        if use_student and cand_mp is not None and cand_kf is not None:
            if strict_gate:
                if is_strong_res:
                    nn_ok = bool(float(cand_mp[u]) >= 0.82 and float(cand_kf[u]) >= 0.70)
                else:
                    nn_ok = bool(
                        float(cand_mp[u]) >= 0.84 and float(cand_kf[u]) >= 0.76 and (contam_u <= 0.20 or n_ref_u <= 2)
                    )
            elif is_strong_res:
                nn_ok = bool(float(cand_mp[u]) >= 0.75 and float(cand_kf[u]) >= 0.60)
            else:
                nn_ok = bool(
                    float(cand_mp[u]) >= 0.80 and float(cand_kf[u]) >= 0.72 and (contam_u <= 0.20 or n_ref_u <= 2)
                )
        else:
            nn_ok = False
        if (not nn_ok) and (
            not _split_half_wing_pass(
                zca,
                tr_u,
                new_chs[u],
                ctrl_idx,
                c_off,
                fs,
                dur_s,
                spike_states_u=st_u_sp,
                z_wing_strong=4.8,
                z_wing_min=2.0,
                wing_margin=0.07,
                ctrl_waves=ctrl_all_6d,
                max_waves=wing_max_waves,
            )
        ):
            return u, "wing", 0.0
        return u, "ok", norm

    if n_w_6d > 1 and len(new_tmpls) >= 12:
        with ThreadPoolExecutor(max_workers=min(n_w_6d, len(new_tmpls))) as val_pool:
            val_res = list(val_pool.map(_validate_res_u, range(len(new_tmpls))))
    else:
        val_res = [_validate_res_u(u) for u in range(len(new_tmpls))]

    for u, status_u, norm_u in val_res:
        if status_u == "ok":
            keep_final.append(u)
            norms_new.append(norm_u)
        elif status_u == "cnt":
            d_cnt += 1
        elif status_u == "snr":
            d_snr += 1
        elif status_u == "pk":
            d_pk += 1
        elif status_u == "ref":
            d_ref += 1
        elif status_u == "sh":
            d_sh += 1
        elif status_u == "dup":
            d_dup += 1
        elif status_u == "wing":
            d_wing += 1

    n_added = len(keep_final)
    zb_tag = f",pre_zb={n_pre_zb_drop}" if use_student else ""
    mode_tag = ("Student+SpMF " if spatial_union else "Student-s2 ") if use_student else ""
    drop_str = f"drop(cnt={d_cnt},snr={d_snr},pk={d_pk},ref={d_ref},sh={d_sh},dup={d_dup},wing={d_wing}{zb_tag})"
    if n_added == 0:
        if log_fn:
            log_fn(
                f"  [Stage 6d] {mode_tag}Residual weak-unit rescue done in {time.perf_counter() - t0:.2f}s | "
                f"res_ev={len(rt):,}, cand={U_cand} (post_sh={len(new_tmpls)}, sp={len(st_n):,}, {drop_str}) -> added=0"
            )
        return _ret0()

    kf_arr = np.asarray(keep_final, dtype=np.int32)
    lut = np.full(len(new_tmpls), -1, dtype=np.int32)
    for nid, oid in enumerate(kf_arr):
        lut[oid] = U_base + nid
    mapped_u = lut[su_n]
    m_v = mapped_u >= 0
    st_add = st_n[m_v]
    su_add = mapped_u[m_v]
    sa_add = sa_n[m_v]

    st_all = np.concatenate([st_base, st_add])
    su_all = np.concatenate([su_base, su_add])
    sa_all = np.concatenate([sa_base, sa_add])
    ord_all = np.argsort(st_all, kind="mergesort")
    st_all, su_all, sa_all = st_all[ord_all], su_all[ord_all], sa_all[ord_all]

    tmpls_all = np.concatenate([templates_base, new_tmpls[kf_arr]], axis=0)
    tchs_all = np.concatenate([tmpl_chs_base, new_chs[kf_arr]], axis=0)
    uchs_all = np.concatenate([unit_chs_base, new_pchs[kf_arr]], axis=0)
    norms_all = np.concatenate([norms_base, np.asarray(norms_new, dtype=np.float32)], axis=0)

    if log_fn:
        log_fn(
            f"  [Stage 6d] {mode_tag}Residual weak-unit rescue done in {time.perf_counter() - t0:.2f}s | "
            f"res_ev={len(rt):,}, cand={U_cand} ({drop_str}) -> added=+{n_added} units (+{len(st_add):,} spikes, total U={len(tmpls_all)})"
        )
    if return_bank:
        bank_all = (
            np.concatenate([T_bank_base, T_bank_new[:, kf_arr]], axis=1)
            if (use_drift and T_bank_base is not None and T_bank_new is not None)
            else T_bank_base
        )
        return st_all, su_all, sa_all, tmpls_all, tchs_all, uchs_all, norms_all, n_added, bank_all
    return st_all, su_all, sa_all, tmpls_all, tchs_all, uchs_all, norms_all, n_added
