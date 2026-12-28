"""Map spikes to drift states and construct state-specific template banks."""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .buffers import extract_windows_sequential
from .peeling import (
    _extract_peeled_waves_sequential,
    _pack_reestimate_jobs,
    _wave_budget,
)
from .streaming import disk_source
from .waveforms import _robust_aligned_template, denoise_template_channels


def _precompute_local_kriging_inv(
    chs: np.ndarray,
    coords: np.ndarray,
    pitch: float,
    *,
    dc_preserve: bool = True,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Precompute (pos_f64, K_ss^{-1}, sig) ONCE per unit so repeated Kriging warps across B states
    avoid 100x redundant 24x24 cdist + LU solves (100% bit-exact!)."""
    from scipy.spatial.distance import cdist

    pos = coords[chs].astype(np.float64)
    sig = max(1.0 * float(pitch), 20.0)
    K_ss = np.exp(-((cdist(pos, pos) / sig) ** 2))
    K_ss[np.diag_indices(len(chs))] += 1e-3 if dc_preserve else 1e-4
    return pos, np.linalg.inv(K_ss), sig


def _kriging_warp_matrix_local(
    chs: np.ndarray,
    coords: np.ndarray,
    disp_y_um: float,
    pitch: float,
    *,
    dc_preserve: bool = True,
    k_cache: tuple[np.ndarray, np.ndarray, float] | None = None,
) -> np.ndarray:
    """Compute local [C_s, C_s] Kriging spatial shift matrix W (float32) that warps waveforms
    recorded on `chs` by `disp_y_um` along probe depth y."""
    C_s = len(chs)
    if abs(float(disp_y_um)) < 0.25 or C_s < 2:
        return np.eye(C_s, dtype=np.float32)
    from scipy.spatial.distance import cdist

    if k_cache is not None:
        pos, K_ss_inv, sig = k_cache
        tgt = pos.copy()
        tgt[:, 1] += float(disp_y_um)
        K_ts = np.exp(-((cdist(tgt, pos) / sig) ** 2))
        W = K_ss_inv @ K_ts.T  # [C_s, C_s]
    else:
        pos = coords[chs].astype(np.float64)
        tgt = pos.copy()
        tgt[:, 1] += float(disp_y_um)
        sig = max(1.0 * float(pitch), 20.0)
        K_ss = np.exp(-((cdist(pos, pos) / sig) ** 2))
        K_ts = np.exp(-((cdist(tgt, pos) / sig) ** 2))
        K_ss[np.diag_indices(C_s)] += 1e-3 if dc_preserve else 1e-4
        W = np.linalg.solve(K_ss, K_ts.T)  # [C_s, C_s]
    if not dc_preserve:
        col_l2 = np.sqrt(np.maximum(np.sum(W**2, axis=0), 1e-6))
        y_min, y_max = float(pos[:, 1].min()), float(pos[:, 1].max())
        inside = (tgt[:, 1] >= y_min - 1e-3) & (tgt[:, 1] <= y_max + 1e-3)
        W /= np.where(inside, col_l2, np.maximum(col_l2, 0.70))[None, :]
    return W.astype(np.float32)


def _warp_template_local(
    tpl: np.ndarray,
    chs: np.ndarray,
    coords: np.ndarray,
    disp_y_um: float,
    pitch: float,
    *,
    dc_preserve: bool = False,
    k_cache: tuple[np.ndarray, np.ndarray, float] | None = None,
) -> np.ndarray:
    """Spatially warp ONE clean denoised [41, C_s] template across its local support channels
    by disp_y_um (exact v5_phys motion_voltage_grid empty-state template synthesis)."""
    if abs(float(disp_y_um)) < 0.25 or tpl.shape[1] < 2:
        return tpl.copy()
    W = _kriging_warp_matrix_local(chs, coords, disp_y_um, pitch, dc_preserve=dc_preserve, k_cache=k_cache)
    out = (tpl @ W).astype(np.float32)
    # Preserve original template energy scale on interior shifts
    n_in = float(np.linalg.norm(tpl))
    n_out = float(np.linalg.norm(out))
    if n_out > 1e-6 and n_in > 1e-6 and n_out > 1.25 * n_in:
        out *= float(1.25 * n_in / n_out)
    return out


def _warp_template_to_target_chs(
    tpl_src: np.ndarray,
    chs_src: np.ndarray,
    chs_dst: np.ndarray,
    coords: np.ndarray,
    disp_y_um: float,
    pitch: float,
    *,
    dc_preserve: bool = True,
) -> np.ndarray:
    """Spatially Kriging-warp a [W, C_src] template onto target channels `chs_dst` after shifting
    coordinates by +disp_y_um (i.e. evaluates src voltage field at coords[chs_dst] + [0, disp_y_um])."""
    C_src = len(chs_src)
    C_dst = len(chs_dst)
    if C_src < 2 or C_dst < 1:
        return np.zeros((tpl_src.shape[0], C_dst), dtype=np.float32)
    from scipy.spatial.distance import cdist

    pos_s = coords[chs_src].astype(np.float64)
    tgt_d = coords[chs_dst].astype(np.float64).copy()
    tgt_d[:, 1] += float(disp_y_um)
    sig = max(1.0 * float(pitch), 20.0)
    K_ss = np.exp(-((cdist(pos_s, pos_s) / sig) ** 2))
    K_ts = np.exp(-((cdist(tgt_d, pos_s) / sig) ** 2))
    K_ss[np.diag_indices(C_src)] += 1e-3 if dc_preserve else 1e-4
    W = np.linalg.solve(K_ss, K_ts.T).astype(np.float32)  # [C_src, C_dst]
    out = (tpl_src @ W).astype(np.float32)
    n_in = float(np.linalg.norm(tpl_src))
    n_out = float(np.linalg.norm(out))
    if n_out > 1e-6 and n_in > 1e-6 and n_out > 1.25 * n_in:
        out *= float(1.25 * n_in / n_out)
    return out


def _synthesize_empty_drift_state(
    raw_b: dict[int, np.ndarray],
    populated: list[int],
    sc_u: np.ndarray,
    b: int,
    chs: np.ndarray,
    coords: np.ndarray,
    pitch: float,
    n_used_b: np.ndarray,
    *,
    adaptive_denoise: bool = False,
    driftbank_v2: bool = False,
    eb_smooth: bool = True,
) -> np.ndarray | None:
    """Synthesize a missing drift state `b` from its nearest populated state via local Kriging
    when the jump is within <= max(2.2*pitch, 45um) and the shifted peak remains inside `chs`."""
    if not populated:
        return None
    b_ref = min(populated, key=lambda br: abs(float(sc_u[br] - sc_u[b])))
    dy = float(sc_u[b_ref] - sc_u[b])
    max_synth_um = max(2.2 * float(pitch), 45.0)
    if abs(dy) > max_synth_um:
        return None
    tpl_ref = raw_b[b_ref]
    norm_ref = float(np.linalg.norm(tpl_ref))
    if norm_ref <= 1.0:
        return None
    y_chs = coords[chs, 1]
    pk_col = int(np.argmax(np.max(np.abs(tpl_ref), axis=0)))
    y_pk_new = float(y_chs[pk_col]) - dy
    if y_pk_new < float(y_chs.min()) - 0.5 * float(pitch) or y_pk_new > float(y_chs.max()) + 0.5 * float(pitch):
        return None
    tw = _warp_template_local(tpl_ref, chs, coords, dy, pitch, dc_preserve=driftbank_v2)
    if float(np.linalg.norm(tw)) < 0.55 * norm_ref or float(np.max(np.abs(tw))) < 1.5:
        return None
    n_eff = max(6.0, 0.50 * float(n_used_b[b_ref]))
    if adaptive_denoise:
        tw = denoise_template_channels(tw, n_eff, is_huber=driftbank_v2)
    else:
        ch_e = np.sum(tw**2, axis=0)
        thr_e = max(2.5, 115.0 / n_eff) if eb_smooth else 2.5
        tw[:, 4:] *= (ch_e[4:] >= thr_e)[None, :]
    return tw


def _interp_extrap_1d(y_val: float, band_centers: np.ndarray, vals: np.ndarray) -> np.ndarray | float:
    """Piecewise-linear depth interpolation with linear endpoint extrapolation (exact match to frontend.py).
    Supports vals shape [M] -> float OR [B, M] -> [B] OR [M, T] (transpose first)."""
    bc = np.asarray(band_centers, dtype=np.float64)
    v = np.asarray(vals, dtype=np.float64)
    if v.ndim == 1:
        if y_val < bc[0]:
            slope = (v[-1] - v[0]) / max(float(bc[-1] - bc[0]), 1.0)
            return float(v[0] + slope * (y_val - bc[0]))
        if y_val > bc[-1]:
            slope = (v[-1] - v[0]) / max(float(bc[-1] - bc[0]), 1.0)
            return float(v[-1] + slope * (y_val - bc[-1]))
        return float(np.interp(y_val, bc, v))
    # Vectorized over axis 0: v shape [N, M]
    if y_val < bc[0]:
        slope = (v[:, -1] - v[:, 0]) / max(float(bc[-1] - bc[0]), 1.0)
        return v[:, 0] + slope * (y_val - bc[0])
    if y_val > bc[-1]:
        slope = (v[:, -1] - v[:, 0]) / max(float(bc[-1] - bc[0]), 1.0)
        return v[:, -1] + slope * (y_val - bc[-1])
    hi = int(np.searchsorted(bc, y_val, side="right"))
    hi = min(max(hi, 1), len(bc) - 1)
    lo = hi - 1
    w = (y_val - bc[lo]) / max(float(bc[hi] - bc[lo]), 1e-6)
    return (1.0 - w) * v[:, lo] + w * v[:, hi]


def _unit_local_drift(
    y_u: float,
    state_centers: np.ndarray,
    rigid_traj: np.ndarray | None = None,
    band_centers: np.ndarray | None = None,
    band_trajs: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return unit-specific 1D (sc_u [B], traj_u [n_t] or None) at depth y_u.
    Identical to global (state_centers, rigid_traj) when rigid; exact interpolated local
    depth trajectory when nonrigid (state_centers shape [B, M])."""
    if state_centers.ndim == 2 and band_centers is not None:
        sc_u = np.asarray(_interp_extrap_1d(y_u, band_centers, state_centers), dtype=np.float64)
        traj_u = (
            np.asarray(_interp_extrap_1d(y_u, band_centers, band_trajs.T), dtype=np.float64)
            if band_trajs is not None
            else rigid_traj
        )
        return sc_u, traj_u
    return np.asarray(state_centers, dtype=np.float64).ravel(), rigid_traj


def build_drift_state_segments(
    motion_info: dict,
    n_samples: int,
    fs: float,
) -> tuple[int, list[tuple[int, int, int]], np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Partition an active drift trajectory into spatial drift states via K-Means
    (1D rigid OR M-band joint non-rigid probe state clustering so top & bottom of non-rigid
    probes NEVER mix opposite-sign drift states!) and coalesce contiguous intervals."""
    from sklearn.cluster import KMeans

    active = bool(motion_info.get("active", False))
    pitch = float(motion_info.get("pitch", 20.0))
    y_pitch = float(motion_info.get("y_pitch", pitch))
    span_um = float(motion_info.get("span_um", 0.0))
    t_edges_l = motion_info.get("t_edges")
    traj_l = motion_info.get("rigid_traj")
    if (not active) or span_um < 0.30 * y_pitch or not t_edges_l or not traj_l or len(traj_l) < 6:
        return 1, [(0, int(n_samples), 0)], None, None, None

    t_edges = np.asarray(t_edges_l, dtype=np.float64)
    traj = np.asarray(traj_l, dtype=np.float64)
    nonrigid = bool(motion_info.get("nonrigid", False))
    bt_l = motion_info.get("band_trajs")
    bc_l = motion_info.get("band_centers")
    use_nr = bool(nonrigid and bt_l is not None and bc_l is not None and len(bt_l) >= 2 and len(bt_l[0]) == len(traj))

    n_states = 1
    bin_states = None
    state_centers = None
    if not use_nr:
        # Deterministic 1D Minimax Spatial Quantization (using vertical row spacing y_pitch):
        # Covers the full [min, max] excursion (including rapid heavy-tailed drift jolts!) with
        # bounded <= step_um/2 error, preventing KMeans dense-core centroid crowding from collapsing
        # 20um bursty drift down to B=2 states!
        step_um = max(0.13 * y_pitch, 2.5)
        min_sep_um = min(0.11 * y_pitch, 2.0)
        lo_t, hi_t = float(np.min(traj)), float(np.max(traj))
        ptp_t = hi_t - lo_t
        n_bins = int(np.clip(math.ceil(ptp_t / step_um), 2, 18))
        edges_sp = np.linspace(lo_t - 1e-6, hi_t + 1e-6, n_bins + 1)
        b_idx = np.clip(np.searchsorted(edges_sp, traj, side="right") - 1, 0, n_bins - 1)
        centers_l: list[float] = []
        counts_l: list[int] = []
        for k_b in range(n_bins):
            m_b = b_idx == k_b
            c_b = int(m_b.sum())
            if c_b > 0:
                centers_l.append(float(traj[m_b].mean()))
                counts_l.append(c_b)
        while len(centers_l) > 2:
            diffs_c = [centers_l[k_c + 1] - centers_l[k_c] for k_c in range(len(centers_l) - 1)]
            mi = int(np.argmin(diffs_c))
            if diffs_c[mi] < min_sep_um:
                tot_c = counts_l[mi] + counts_l[mi + 1]
                centers_l[mi] = (centers_l[mi] * counts_l[mi] + centers_l[mi + 1] * counts_l[mi + 1]) / tot_c
                counts_l[mi] = tot_c
                centers_l.pop(mi + 1)
                counts_l.pop(mi + 1)
                continue
            merged_tiny = False
            for k_c in range(len(centers_l)):
                if counts_l[k_c] < 2:
                    d_l = (centers_l[k_c] - centers_l[k_c - 1]) if k_c > 0 else 1e9
                    d_r = (centers_l[k_c + 1] - centers_l[k_c]) if k_c + 1 < len(centers_l) else 1e9
                    if min(d_l, d_r) < 2.0 * step_um:
                        tgt = (k_c - 1) if d_l <= d_r else (k_c + 1)
                        a_m, b_m = (tgt, k_c) if tgt < k_c else (k_c, tgt)
                        tot_c = counts_l[a_m] + counts_l[b_m]
                        centers_l[a_m] = (centers_l[a_m] * counts_l[a_m] + centers_l[b_m] * counts_l[b_m]) / tot_c
                        counts_l[a_m] = tot_c
                        centers_l.pop(b_m)
                        counts_l.pop(b_m)
                        merged_tiny = True
                        break
            if not merged_tiny:
                break
        if len(centers_l) >= 2:
            sc_init = np.asarray(centers_l, dtype=np.float64)
            bin_states = np.argmin(np.abs(traj[:, None] - sc_init[None, :]), axis=1).astype(np.int32)
            state_centers = np.array(
                [
                    float(traj[bin_states == k_c].mean()) if np.any(bin_states == k_c) else float(sc_init[k_c])
                    for k_c in range(len(sc_init))
                ],
                dtype=np.float64,
            )
            n_states = len(state_centers)
    else:
        V = np.asarray(bt_l, dtype=np.float64).T  # [n_t, M]
        step_um = max(0.14 * pitch, 2.8)
        b_max = min(20, max(2, int(round(span_um / step_um)) + 2), len(V) // 3)
        min_sep_um = min(0.12 * pitch, 2.2)
        for b_try in range(b_max, 1, -1):
            km = KMeans(n_clusters=b_try, n_init=8, random_state=0).fit(V)
            raw_c = km.cluster_centers_.astype(np.float64)  # [b_try, M]
            ord_c = np.argsort(raw_c.mean(axis=1))
            sc_try = raw_c[ord_c]
            if b_try == 2:
                sep_ok = True
            else:
                d_inf = np.max(np.abs(sc_try[:, None, :] - sc_try[None, :, :]), axis=2)
                np.fill_diagonal(d_inf, np.inf)
                sep_ok = float(np.min(d_inf)) >= min_sep_um
            if sep_ok:
                inv_c = np.empty(b_try, dtype=np.int32)
                inv_c[ord_c] = np.arange(b_try, dtype=np.int32)
                bin_states = inv_c[km.labels_].astype(np.int32)
                state_centers = sc_try
                n_states = b_try
                break
        # Anti-collapse fallback for heavy-tailed non-rigid drift: merge only the closest pair
        # from b_max until all distinct state pairs are >= min_sep_um apart.
        if n_states == 2 and b_max >= 4 and span_um >= 3.0 * min_sep_um:
            km0 = KMeans(n_clusters=b_max, n_init=8, random_state=0).fit(V)
            lbl0 = km0.labels_.astype(np.int32)
            sc_l = [km0.cluster_centers_[k_c].astype(np.float64) for k_c in range(b_max)]
            cnt_l = [int(np.sum(lbl0 == k_c)) for k_c in range(b_max)]
            while len(sc_l) > 2:
                sc_arr = np.stack(sc_l, axis=0)
                d_inf = np.max(np.abs(sc_arr[:, None, :] - sc_arr[None, :, :]), axis=2)
                np.fill_diagonal(d_inf, np.inf)
                min_d = float(np.min(d_inf))
                if min_d >= min_sep_um:
                    break
                ia, ib = np.unravel_index(int(np.argmin(d_inf)), d_inf.shape)
                a_m, b_m = (int(ia), int(ib)) if ia < ib else (int(ib), int(ia))
                tot_c = max(cnt_l[a_m] + cnt_l[b_m], 1)
                sc_l[a_m] = (sc_l[a_m] * cnt_l[a_m] + sc_l[b_m] * cnt_l[b_m]) / tot_c
                cnt_l[a_m] = tot_c
                sc_l.pop(b_m)
                cnt_l.pop(b_m)
            sc_arr = np.stack(sc_l, axis=0)
            ord_c = np.argsort(sc_arr.mean(axis=1))
            state_centers = sc_arr[ord_c]
            d_to_c = np.max(np.abs(V[:, None, :] - state_centers[None, :, :]), axis=2)
            bin_states = np.argmin(d_to_c, axis=1).astype(np.int32)
            n_states = len(state_centers)
    if n_states < 2 or bin_states is None or state_centers is None:
        return 1, [(0, int(n_samples), 0)], None, None, None

    segs: list[tuple[int, int, int]] = []
    for bi, b in enumerate(bin_states):
        s = int(round(t_edges[bi] * fs))
        e = min(int(n_samples), int(round(t_edges[bi + 1] * fs)))
        if e <= s:
            continue
        if segs and segs[-1][2] == int(b) and segs[-1][1] == s:
            segs[-1] = (segs[-1][0], e, int(b))
        else:
            segs.append((s, e, int(b)))
    if not segs:
        return 1, [(0, int(n_samples), 0)], None, None, None
    return n_states, segs, t_edges, bin_states, state_centers


def assign_spike_drift_states(
    times: np.ndarray,
    t_edges: np.ndarray | None,
    bin_states: np.ndarray | None,
    fs: float,
) -> np.ndarray:
    """Assign each spike timestamp to its drift state b in {0..B-1}."""
    if t_edges is None or bin_states is None or len(times) == 0:
        return np.zeros(len(times), dtype=np.int32)
    t_sec = times.astype(np.float64) / float(fs)
    bi = np.clip(np.searchsorted(t_edges, t_sec, side="right") - 1, 0, len(bin_states) - 1)
    return bin_states[bi]


def build_init_drift_bank_from_discovery(
    zca_raw: np.ndarray,
    coords: np.ndarray,
    unit_ts: list[np.ndarray],
    tmpl_chs: np.ndarray,
    t_edges: np.ndarray,
    bin_states: np.ndarray,
    state_centers: np.ndarray,
    fs: float,
    pitch: float,
    rigid_traj: np.ndarray | None = None,
    eb_smooth: bool = False,
    band_centers: np.ndarray | None = None,
    band_trajs: np.ndarray | None = None,
    unit_scores: list[np.ndarray | None] | None = None,
    cd_trim_frac: float = 0.0,
    adaptive_denoise: bool = False,
    driftbank_v2: bool = False,
    max_per_unit_state: int = 160,
) -> tuple[np.ndarray, np.ndarray]:
    """Bridge registered Stage-5 discovery clusters directly onto UN-WARPED exact-Cov=I zca_raw:
    builds T_bank_init [B, U, 41, C_s] natively on zca_raw using per-unit local depth neighborhoods
    (exact rigid OR non-rigid interpolated trajectory at each unit's depth y_u!), with batched
    time-sequential waveform extraction + cross-state Kriging-aligned Empirical-Bayes shrinkage."""
    n_samp = len(zca_raw)
    B = len(state_centers)
    U, C_s = tmpl_chs.shape
    W = 41
    win41 = np.arange(-20, 21, dtype=np.int64)
    T_bank = np.zeros((B, U, W, C_s), dtype=np.float32)
    T_canon = np.zeros((U, W, C_s), dtype=np.float32)
    if U == 0 or B == 0:
        return T_bank, T_canon
    traj_arr = np.asarray(rigid_traj, dtype=np.float64) if rigid_traj is not None else None
    bc_arr = np.asarray(band_centers, dtype=np.float64) if band_centers is not None else None
    bt_arr = np.asarray(band_trajs, dtype=np.float64) if band_trajs is not None else None
    min_b_sp = 6 if eb_smooth else 8
    sigma_y = max(5.5, 0.30 * float(pitch))
    k_shrink = 25.0
    max_n_st = max(16, int(max_per_unit_state))

    # Phase 1: Plan all (u, b) extraction jobs across all units (zero zca_raw reads yet)
    unit_meta: dict[int, tuple[np.ndarray, list[int], np.ndarray, np.ndarray]] = {}
    extract_jobs: list[tuple[int, int, np.ndarray]] = []  # (u, b_or_-1, sub_ts)
    for u in range(U):
        ts_raw = np.asarray(unit_ts[u], dtype=np.int64)
        valid_m = (ts_raw >= 25) & (ts_raw < n_samp - 25)
        ts = ts_raw[valid_m]
        if len(ts) == 0:
            continue
        sc_arr = None
        if (
            unit_scores is not None
            and u < len(unit_scores)
            and unit_scores[u] is not None
            and len(unit_scores[u]) == len(ts_raw)
        ):
            sc_arr = np.asarray(unit_scores[u], dtype=np.float32)[valid_m]
        chs = tmpl_chs[u]
        y_u = float(coords[chs[0], 1])
        sc_u, traj_u = _unit_local_drift(y_u, state_centers, traj_arr, bc_arr, bt_arr)
        if B > 1:
            diffs_u = np.diff(np.sort(sc_u))
            nz_d = diffs_u[diffs_u > 0.25]
            med_step = float(np.median(nz_d)) if len(nz_d) else 3.0
        else:
            med_step = 3.0
        half_win = max(2.2, min(4.5, 0.75 * med_step))
        if traj_u is not None:
            bi = np.clip(
                np.searchsorted(t_edges, ts.astype(np.float64) / float(fs), side="right") - 1, 0, len(traj_u) - 1
            )
            y_sp = traj_u[bi]
        else:
            st_u = assign_spike_drift_states(ts, t_edges, bin_states, fs)
        populated: list[int] = []
        counts_b = np.zeros(B, dtype=np.int64)
        n_used_b = np.zeros(B, dtype=np.float64)
        for b in range(B):
            mask_b = (np.abs(y_sp - sc_u[b]) <= half_win) if traj_u is not None else (st_u == b)
            ts_b = ts[mask_b]
            counts_b[b] = len(ts_b)
            if len(ts_b) >= min_b_sp:
                if sc_arr is not None and cd_trim_frac > 0.0 and len(ts_b) >= 24:
                    sc_b = sc_arr[mask_b]
                    q_b = float(np.quantile(sc_b, cd_trim_frac))
                    km_b = sc_b >= q_b
                    if int(np.sum(km_b)) >= max(min_b_sp, 12):
                        ts_b = ts_b[km_b]
                n_use = min(max_n_st, len(ts_b))
                sub = ts_b[np.linspace(0, len(ts_b) - 1, n_use, dtype=int)]
                extract_jobs.append((u, b, sub))
                n_used_b[b] = float(n_use)
                populated.append(b)
        if not populated:
            ts_g = ts
            if sc_arr is not None and cd_trim_frac > 0.0 and len(ts_g) >= 24:
                q_g = float(np.quantile(sc_arr, cd_trim_frac))
                km_g = sc_arr >= q_g
                if int(np.sum(km_g)) >= 12:
                    ts_g = ts_g[km_g]
            n_use = min(max_n_st, len(ts_g))
            sub = ts_g[np.linspace(0, len(ts_g) - 1, n_use, dtype=int)]
            extract_jobs.append((u, -1, sub))
        unit_meta[u] = (sc_u, populated, counts_b, n_used_b)

    # Phase 2: Batched time-sequential extraction over zca_raw -> compact per-(u,b) raw templates
    from .buffers import CompactF16Array

    is_f16_ib = isinstance(zca_raw, CompactF16Array)
    is_mm_ib = isinstance(zca_raw, np.memmap) or (is_f16_ib and isinstance(zca_raw._data, np.memmap))
    ext_dt_ib = np.float16 if is_f16_ib else np.float32
    raw_by_u: dict[int, dict[int, np.ndarray]] = {}
    fallback_by_u: dict[int, tuple[np.ndarray, int]] = {}
    max_batch_waves = 1500000 if (is_f16_ib and is_mm_ib) else (500000 if is_f16_ib else 250000)
    if disk_source(zca_raw) is not None:
        max_batch_waves = _wave_budget(max_batch_waves, (41 * 2 + 12) * C_s + 48)
    j_pos = 0
    while j_pos < len(extract_jobs):
        b_jobs: list[tuple[int, int, int, int]] = []
        ts_parts: list[np.ndarray] = []
        ch_parts: list[np.ndarray] = []
        tot_w = 0
        while j_pos < len(extract_jobs):
            u, b, sub = extract_jobs[j_pos]
            n_j = len(sub)
            if tot_w > 0 and tot_w + n_j > max_batch_waves:
                break
            b_jobs.append((u, b, tot_w, tot_w + n_j))
            ts_parts.append(sub)
            ch_parts.append(np.broadcast_to(tmpl_chs[u][None, :], (n_j, C_s)))
            tot_w += n_j
            j_pos += 1
        flat_ts = np.concatenate(ts_parts)
        flat_chs = np.concatenate(ch_parts, axis=0)
        all_waves = extract_windows_sequential(
            zca_raw, flat_ts, flat_chs, win41, out_dtype=ext_dt_ib, io_label="init_bank"
        )
        n_w_ib = max(1, min(16, max(1, (os.cpu_count() or 4) - 2)))

        def _fit_one_ib(jb_item: tuple[int, int, int, int]) -> tuple[int, int, np.ndarray, int]:
            u_, b_, w0_, w1_ = jb_item
            waves = all_waves[w0_:w1_]
            if waves.dtype != np.float32:
                waves = waves.astype(np.float32)
            tpl_b = _robust_aligned_template(waves) if driftbank_v2 else np.median(waves, axis=0).astype(np.float32)
            return u_, b_, tpl_b, w1_ - w0_

        if n_w_ib > 1 and len(b_jobs) >= 16:
            with ThreadPoolExecutor(max_workers=min(n_w_ib, len(b_jobs))) as ib_pool:
                ib_res = list(ib_pool.map(_fit_one_ib, b_jobs))
        else:
            ib_res = [_fit_one_ib(jb_) for jb_ in b_jobs]
        for u, b, tpl_b, n_w_u in ib_res:
            if b < 0:
                fallback_by_u[u] = (tpl_b, n_w_u)
            else:
                if u not in raw_by_u:
                    raw_by_u[u] = {}
                raw_by_u[u][b] = tpl_b
        del all_waves

    # Phase 3: Parallel cross-state Kriging-aligned Empirical-Bayes fusion & channel denoising
    def _fuse_init_unit(item_u) -> None:
        u, (sc_u, populated, counts_b, n_used_b) = item_u
        chs = tmpl_chs[u]
        if not populated:
            tpl_g, n_use = fallback_by_u[u]
            if adaptive_denoise:
                tpl_g = denoise_template_channels(tpl_g, n_use, is_huber=driftbank_v2)
            else:
                ch_e = np.sum(tpl_g**2, axis=0)
                thr_e = max(2.5, 115.0 / max(float(n_use), 1.0)) if eb_smooth else 2.5
                tpl_g[:, 4:] *= (ch_e[4:] >= thr_e)[None, :]
            T_bank[:, u] = tpl_g[None, :, :]
            T_canon[u] = tpl_g
        elif eb_smooth:
            raw_b = raw_by_u[u]
            max_pool_um = max(0.95 * float(pitch), 20.0)
            k_cache_u = (
                _precompute_local_kriging_inv(chs, coords, pitch, dc_preserve=driftbank_v2) if len(chs) >= 2 else None
            )
            for b in range(B):
                acc = np.zeros((W, C_s), dtype=np.float64)
                w_sum = 0.0
                for bp in populated:
                    if bp == b:
                        continue
                    dy = float(sc_u[bp] - sc_u[b])
                    if abs(dy) <= max_pool_um:
                        wb = n_used_b[bp] * float(np.exp(-0.5 * ((dy / sigma_y) ** 2)))
                        if wb > 1e-4:
                            tw = _warp_template_local(
                                raw_b[bp], chs, coords, dy, pitch, dc_preserve=driftbank_v2, k_cache=k_cache_u
                            )
                            acc += wb * tw.astype(np.float64)
                            w_sum += wb
                if b in raw_b:
                    nb = n_used_b[b]
                    if w_sum > 1e-4:
                        prior = (acc / w_sum).astype(np.float32)
                        tn_b = float(np.linalg.norm(raw_b[b]))
                        k_eff = k_shrink * ((12.0 / max(tn_b, 12.0)) ** 2)
                        alpha = float(nb) / (float(nb) + k_eff)
                        tpl_eb = (alpha * raw_b[b] + (1.0 - alpha) * prior).astype(np.float32)
                        n_eff = float(nb) + 0.65 * (1.0 - alpha) * float(w_sum)
                    else:
                        tpl_eb = raw_b[b].copy()
                        n_eff = float(nb)
                    if adaptive_denoise:
                        tpl_eb = denoise_template_channels(tpl_eb, n_eff, is_huber=driftbank_v2)
                    else:
                        ch_e = np.sum(tpl_eb**2, axis=0)
                        thr_e = max(2.5, 115.0 / max(n_eff, 6.0))
                        tpl_eb[:, 4:] *= (ch_e[4:] >= thr_e)[None, :]
                    T_bank[b, u] = tpl_eb
                elif w_sum > 1e-4:
                    tpl_eb = (acc / w_sum).astype(np.float32)
                    n_eff = max(6.0, 0.65 * float(w_sum))
                    if adaptive_denoise:
                        tpl_eb = denoise_template_channels(tpl_eb, n_eff, is_huber=driftbank_v2)
                    else:
                        ch_e = np.sum(tpl_eb**2, axis=0)
                        thr_e = max(2.5, 115.0 / n_eff)
                        tpl_eb[:, 4:] *= (ch_e[4:] >= thr_e)[None, :]
                    T_bank[b, u] = tpl_eb
                else:
                    tw_s = _synthesize_empty_drift_state(
                        raw_b,
                        populated,
                        sc_u,
                        b,
                        chs,
                        coords,
                        pitch,
                        n_used_b,
                        adaptive_denoise=adaptive_denoise,
                        driftbank_v2=driftbank_v2,
                        eb_smooth=True,
                    )
                    if tw_s is not None:
                        T_bank[b, u] = tw_s
                    else:
                        T_bank[b, u].fill(0.0)
            best_b = int(populated[int(np.argmax(counts_b[populated]))])
            T_canon[u] = T_bank[best_b, u]
        else:
            raw_b = raw_by_u[u]
            for b in populated:
                tpl_b = raw_b[b]
                if adaptive_denoise:
                    tpl_b = denoise_template_channels(tpl_b, n_used_b[b], is_huber=driftbank_v2)
                else:
                    ch_e = np.sum(tpl_b**2, axis=0)
                    tpl_b[:, 4:] *= (ch_e[4:] >= 2.5)[None, :]
                T_bank[b, u] = tpl_b
            best_b = int(populated[int(np.argmax(counts_b[populated]))])
            T_canon[u] = T_bank[best_b, u]
            max_warp_um = max(0.60 * float(pitch), 13.0)
            for b in range(B):
                if b not in populated:
                    b_ref = min(populated, key=lambda br: abs(sc_u[br] - sc_u[b]))
                    dy = float(sc_u[b_ref] - sc_u[b])
                    if abs(dy) <= max_warp_um:
                        T_bank[b, u] = _warp_template_local(
                            T_bank[b_ref, u], chs, coords, dy, pitch, dc_preserve=driftbank_v2
                        )
                    else:
                        T_bank[b, u].fill(0.0)

    n_w_f3 = max(1, min(16, max(1, (os.cpu_count() or 4) - 2)))
    u_meta_items = list(unit_meta.items())
    if n_w_f3 > 1 and len(u_meta_items) >= 16:
        with ThreadPoolExecutor(max_workers=min(n_w_f3, len(u_meta_items))) as f3_pool:
            list(f3_pool.map(_fuse_init_unit, u_meta_items))
    else:
        for it_u in u_meta_items:
            _fuse_init_unit(it_u)
    return T_bank, T_canon


def reestimate_peeled_templates_by_drift(
    zca: np.ndarray,
    times: np.ndarray,
    units: np.ndarray,
    amps: np.ndarray,
    templates: np.ndarray,
    tmpl_chs: np.ndarray,
    spike_states: np.ndarray,
    n_states: int,
    *,
    T_bank_prev: np.ndarray | None = None,
    coords: np.ndarray | None = None,
    state_centers: np.ndarray | None = None,
    pitch: float = 20.0,
    max_per_unit_state: int = 200,
    shrink_prior_n: float = 12.0,
    eb_smooth: bool = False,
    band_centers: np.ndarray | None = None,
    update_mask: np.ndarray | None = None,
    adaptive_denoise: bool = False,
    driftbank_v2: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Build Empirical-Bayes drift-indexed template bank T_bank [B, U, W, C_s] from peeled spikes
    directly on un-warped zca_raw, peeling collisions using state-matched templates T_bank_prev[b]
    via batched time-sequential Numba extraction and synthesizing empty drift states via local Kriging."""
    U, W, C_s = templates.shape
    B_tot = int(n_states)
    if T_bank_prev is not None and T_bank_prev.shape == (B_tot, U, W, C_s):
        T_bank = T_bank_prev.copy()
    else:
        T_bank = np.repeat(templates[None, :, :, :], B_tot, axis=0).astype(np.float32)
    T_canon = templates.copy()
    if B_tot <= 1 or len(times) == 0 or U == 0:
        return T_bank, T_canon

    ord_u = np.argsort(units, kind="mergesort")
    u_s = units[ord_u]
    uniq_u, starts, counts = np.unique(u_s, return_index=True, return_counts=True)
    n_ch = zca.shape[1]
    sigma_y = max(5.5, 0.30 * float(pitch))
    k_shrink = 22.0
    use_v2_eb = bool(driftbank_v2 and eb_smooth and coords is not None and state_centers is not None)
    min_b_sp = 6 if use_v2_eb else 10

    # Phase 1: Plan all (u, b) peeled-extraction jobs
    peel_jobs: list[tuple[int, int, np.ndarray, int]] = []  # (u, b, idxs_b, n_b_total)
    counts_by_u: dict[int, np.ndarray] = {}
    for u, st, cnt in zip(uniq_u, starts, counts):
        u_i = int(u)
        if cnt < 10 or u_i >= U or (update_mask is not None and not bool(update_mask[u_i])):
            continue
        idxs_u = ord_u[st : st + cnt]
        st_u = spike_states[idxs_u]
        counts_b = np.zeros(B_tot, dtype=np.int64)
        for b in range(B_tot):
            idxs_b = idxs_u[st_u == b]
            n_b = len(idxs_b)
            counts_b[b] = n_b
            if n_b < min_b_sp:
                continue
            if n_b > max_per_unit_state:
                idxs_b = idxs_b[np.linspace(0, n_b - 1, max_per_unit_state, dtype=int)]
            peel_jobs.append((u_i, b, idxs_b.astype(np.int64), n_b))
        counts_by_u[u_i] = counts_b
    if not peel_jobs:
        return T_bank, T_canon

    # Phase 2: Batched time-sequential Numba peeling over zca
    ch_luts = np.full((U, n_ch), -1, dtype=np.int32)
    loc_arange = np.arange(C_s, dtype=np.int32)
    for u_i in range(U):
        ch_luts[u_i, tmpl_chs[u_i]] = loc_arange
    if T_bank_prev is not None and T_bank_prev.ndim == 4 and T_bank_prev.shape[1:] == (U, W, C_s):
        if T_bank_prev.shape[0] >= B_tot:
            T4_peel = np.ascontiguousarray(T_bank_prev, dtype=np.float32)
        else:
            T4_peel = np.empty((B_tot, U, W, C_s), dtype=np.float32)
            T4_peel[: T_bank_prev.shape[0]] = T_bank_prev
            T4_peel[T_bank_prev.shape[0] :] = templates[None, :, :, :]
    else:
        T4_peel = np.ascontiguousarray(templates[None, :, :, :], dtype=np.float32)

    from .buffers import CompactF16Array

    is_mm_dr = isinstance(zca, np.memmap) or (isinstance(zca, CompactF16Array) and isinstance(zca._data, np.memmap))
    raw_by_u: dict[int, dict[int, tuple[np.ndarray, int, int]]] = {}
    max_batch_waves = 700000 if is_mm_dr else 250000
    raw = _pack_reestimate_jobs(zca, times, units, tmpl_chs, [j[2] for j in peel_jobs], max_batch_waves, W)
    packed_pos = 0
    j_pos = 0
    while j_pos < len(peel_jobs):
        b_jobs: list[tuple[int, int, int, int, int]] = []
        idx_parts: list[np.ndarray] = []
        u_parts: list[np.ndarray] = []
        st_parts: list[np.ndarray] = []
        tot_w = 0
        while j_pos < len(peel_jobs):
            u_i, b, idxs_b, n_b_tot = peel_jobs[j_pos]
            n_j = len(idxs_b)
            if tot_w > 0 and tot_w + n_j > max_batch_waves:
                break
            b_jobs.append((u_i, b, tot_w, tot_w + n_j, n_b_tot))
            idx_parts.append(idxs_b)
            u_parts.append(np.full(n_j, u_i, dtype=np.int32))
            st_parts.append(np.full(n_j, b, dtype=np.int32))
            tot_w += n_j
            j_pos += 1
        ev_idxs = np.concatenate(idx_parts)
        ev_units = np.concatenate(u_parts)
        ev_states = np.concatenate(st_parts)
        all_waves = _extract_peeled_waves_sequential(
            zca,
            times,
            units,
            amps,
            T4_peel,
            tmpl_chs,
            ch_luts,
            ev_idxs,
            ev_units,
            ev_states,
            packed=None if raw is None else raw[packed_pos : packed_pos + tot_w],
        )
        packed_pos += tot_w
        n_w_dr = max(1, min(16, max(1, (os.cpu_count() or 4) - 2)))

        def _fit_one_dr(jb_item: tuple[int, int, int, int, int]) -> tuple[int, int, np.ndarray, int, int]:
            u_i_, b_, w0_, w1_, n_b_tot_ = jb_item
            waves = all_waves[w0_:w1_]
            tpl_b = _robust_aligned_template(waves) if driftbank_v2 else np.median(waves, axis=0).astype(np.float32)
            return u_i_, b_, tpl_b, w1_ - w0_, n_b_tot_

        if n_w_dr > 1 and len(b_jobs) >= 16:
            with ThreadPoolExecutor(max_workers=min(n_w_dr, len(b_jobs))) as dr_pool:
                dr_res = list(dr_pool.map(_fit_one_dr, b_jobs))
        else:
            dr_res = [_fit_one_dr(jb_) for jb_ in b_jobs]
        for u_i, b, tpl_b, n_u_w, n_b_tot in dr_res:
            if u_i not in raw_by_u:
                raw_by_u[u_i] = {}
            raw_by_u[u_i][b] = (tpl_b, n_u_w, n_b_tot)
        del all_waves
    del raw

    # Phase 3: Parallel per-unit EB / Kriging fusion & denoising
    def _fuse_dr_unit(item_u) -> None:
        u_i, b_map = item_u
        chs = tmpl_chs[u_i]
        counts_b = counts_by_u[u_i]
        populated: list[int] = []
        raw_b: dict[int, np.ndarray] = {}
        n_used_b = np.zeros(B_tot, dtype=np.float64)
        for b in range(B_tot):
            if b not in b_map:
                continue
            tpl_b, n_used, n_b_tot = b_map[b]
            n_used_b[b] = float(n_used)
            if use_v2_eb:
                if float(np.linalg.norm(tpl_b)) > 1.0:
                    raw_b[b] = tpl_b
                    populated.append(b)
                continue
            if adaptive_denoise:
                tpl_b = denoise_template_channels(tpl_b, n_used, is_huber=driftbank_v2)
            else:
                ch_e = np.sum(tpl_b**2, axis=0)
                thr_re = max(2.5, 115.0 / max(float(n_used), 1.0)) if eb_smooth else 2.5
                tpl_b[:, 4:] *= (ch_e[4:] >= thr_re)[None, :]
            if float(np.linalg.norm(tpl_b)) > 1.0:
                prior_t = T_bank[b, u_i]
                if float(np.linalg.norm(prior_t)) > 1.0:
                    w = float(n_b_tot) / (float(n_b_tot) + float(shrink_prior_n))
                    T_bank[b, u_i] = (w * tpl_b + (1.0 - w) * prior_t).astype(np.float32)
                else:
                    T_bank[b, u_i] = tpl_b
                populated.append(b)
        if populated:
            if use_v2_eb:
                sc_u, _ = _unit_local_drift(float(coords[chs[0], 1]), state_centers, None, band_centers, None)
                max_pool_um = max(0.95 * float(pitch), 20.0)
                k_cache_u = (
                    _precompute_local_kriging_inv(chs, coords, pitch, dc_preserve=True) if len(chs) >= 2 else None
                )
                for b in range(B_tot):
                    acc = np.zeros((W, C_s), dtype=np.float64)
                    w_sum = 0.0
                    for bp in populated:
                        if bp == b:
                            continue
                        dy = float(sc_u[bp] - sc_u[b])
                        if abs(dy) <= max_pool_um:
                            wb = n_used_b[bp] * float(np.exp(-0.5 * ((dy / sigma_y) ** 2)))
                            if wb > 1e-4:
                                tw = _warp_template_local(
                                    raw_b[bp], chs, coords, dy, pitch, dc_preserve=True, k_cache=k_cache_u
                                )
                                acc += wb * tw.astype(np.float64)
                                w_sum += wb
                    if b in raw_b:
                        nb = n_used_b[b]
                        if w_sum > 1e-4:
                            prior = (acc / w_sum).astype(np.float32)
                            tn_b = float(np.linalg.norm(raw_b[b]))
                            k_eff = k_shrink * ((12.0 / max(tn_b, 12.0)) ** 2)
                            alpha = float(nb) / (float(nb) + k_eff)
                            tpl_eb = (alpha * raw_b[b] + (1.0 - alpha) * prior).astype(np.float32)
                            n_eff = float(nb) + 0.65 * (1.0 - alpha) * float(w_sum)
                        else:
                            tpl_eb = raw_b[b].copy()
                            n_eff = float(nb)
                        if adaptive_denoise:
                            tpl_eb = denoise_template_channels(tpl_eb, n_eff, is_huber=True)
                        else:
                            ch_e = np.sum(tpl_eb**2, axis=0)
                            thr_e = max(2.5, 115.0 / max(n_eff, 6.0))
                            tpl_eb[:, 4:] *= (ch_e[4:] >= thr_e)[None, :]
                        T_bank[b, u_i] = tpl_eb
                    elif w_sum > 1e-4:
                        tpl_eb = (acc / w_sum).astype(np.float32)
                        n_eff = max(6.0, 0.65 * float(w_sum))
                        if adaptive_denoise:
                            tpl_eb = denoise_template_channels(tpl_eb, n_eff, is_huber=True)
                        else:
                            ch_e = np.sum(tpl_eb**2, axis=0)
                            thr_e = max(2.5, 115.0 / n_eff)
                            tpl_eb[:, 4:] *= (ch_e[4:] >= thr_e)[None, :]
                        T_bank[b, u_i] = tpl_eb
                    else:
                        tw_s = _synthesize_empty_drift_state(
                            raw_b,
                            populated,
                            sc_u,
                            b,
                            chs,
                            coords,
                            pitch,
                            n_used_b,
                            adaptive_denoise=adaptive_denoise,
                            driftbank_v2=True,
                            eb_smooth=True,
                        )
                        if tw_s is not None:
                            T_bank[b, u_i] = tw_s
                        else:
                            T_bank[b, u_i].fill(0.0)
                best_b = int(populated[int(np.argmax(counts_b[populated]))])
                T_canon[u_i] = T_bank[best_b, u_i]
            else:
                best_b = int(populated[int(np.argmax(counts_b[populated]))])
                T_canon[u_i] = T_bank[best_b, u_i]
                if coords is not None and state_centers is not None:
                    sc_u, _ = _unit_local_drift(float(coords[chs[0], 1]), state_centers, None, band_centers, None)
                    max_warp_um = max(0.60 * float(pitch), 13.0)
                    for b in range(B_tot):
                        if b not in populated:
                            b_ref = min(populated, key=lambda br: abs(sc_u[br] - sc_u[b]))
                            dy = float(sc_u[b_ref] - sc_u[b])
                            if abs(dy) <= max_warp_um:
                                T_bank[b, u_i] = _warp_template_local(
                                    T_bank[b_ref, u_i], chs, coords, dy, pitch, dc_preserve=driftbank_v2
                                )
                            else:
                                T_bank[b, u_i].fill(0.0)

    n_w_dr3 = max(1, min(16, max(1, (os.cpu_count() or 4) - 2)))
    dr_items = list(raw_by_u.items())
    if n_w_dr3 > 1 and len(dr_items) >= 16:
        with ThreadPoolExecutor(max_workers=min(n_w_dr3, len(dr_items))) as dr3_pool:
            list(dr3_pool.map(_fuse_dr_unit, dr_items))
    else:
        for it_u in dr_items:
            _fuse_dr_unit(it_u)
    return T_bank, T_canon
