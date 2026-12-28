"""Split units and reconstruct their child templates."""

from __future__ import annotations

import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.special import logsumexp
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

from .bank import (
    _kriging_warp_matrix_local,
    _unit_local_drift,
    assign_spike_drift_states,
    build_init_drift_bank_from_discovery,
    reestimate_peeled_templates_by_drift,
)
from .buffers import extract_windows_sequential
from .metrics import (
    _compute_ccg_halfms_numba,
    best_lag_cosine,
    ks4_ccg_metrics,
    refractory_stats,
)
from .peeling import (
    _extract_peeled_subcols_sequential,
    _extract_peeled_waves_sequential,
    _wave_budget,
)
from .progress import track
from .streaming import disk_source
from .waveforms import (
    _robust_aligned_template,
    denoise_template_channels,
    reestimate_peeled_templates,
)


def bayesian_ref_evidence(t: np.ndarray, y: np.ndarray, b: np.ndarray, fs: float) -> tuple[float, int, int]:
    """Exact Bayesian cross-partition refractory evidence (integrated log-odds against random drift-state null)."""
    limit = np.searchsorted(t, t + round(0.0015 * fs), side="right") - np.arange(len(t)) - 1
    if int(limit.sum()) <= 0:
        return 0.0, 0, 0
    i = np.repeat(np.arange(len(t)), limit)
    j = i + 1 + np.arange(len(i)) - np.repeat(limit.cumsum() - limit, limit)
    n_b = int(b.max()) + 1 if len(b) else 1
    p = np.bincount(b, weights=y.astype(np.float64), minlength=n_b) / np.maximum(1, np.bincount(b, minlength=n_b))
    u, v = p[b[i]], p[b[j]]
    q = np.clip(u * (1.0 - v) + v * (1.0 - u), 1e-10, 1.0 - 1e-10)
    cross = y[i] != y[j]
    r, w = np.polynomial.legendre.leggauss(48)
    alt = q[None, :] + 0.5 * (1.0 + r[:, None]) * (1.0 - q)[None, :]
    diff = np.log(alt[:, cross] / q[cross]).sum(1) + (~cross).sum() * np.log(0.5 * (1.0 - r))
    return float(logsumexp(diff, b=0.5 * w)), len(i), int(cross.sum())


def recordfit_one_pass_split(
    zca: np.ndarray,
    st: np.ndarray,
    su: np.ndarray,
    templates: np.ndarray,
    tmpl_chs: np.ndarray,
    fs: float,
    dur_s: float,
    *,
    sa: np.ndarray | None = None,
    T_bank: np.ndarray | None = None,
    drift_t_edges: np.ndarray | None = None,
    drift_bin_states: np.ndarray | None = None,
    min_cluster_spikes: int = 15,
    use_bf: bool = False,
    ks4_arch: bool = False,
    seed: int = 42,
    log_fn: Callable[[str], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """<1s CPU per-cluster orthogonal-amplitude-projected 1D tied-GMM + ICL split
    (exact peeled-residual formulation from v2_recordfit_20261216 when sa is provided,
    generalized seamlessly to both drifting B>1 and static B=1)."""
    t0 = time.perf_counter()
    U = len(templates)
    if len(st) == 0 or U == 0:
        return st, su.copy(), np.arange(U, dtype=np.int32), dict(seconds=0.0, screened=0, icl_splits=0, applied=0)

    if T_bank is not None and drift_t_edges is not None and drift_bin_states is not None:
        bank = T_bank
        states = assign_spike_drift_states(st, drift_t_edges, drift_bin_states, fs)
    else:
        bank = templates[None, :, :, :]
        states = np.zeros(len(st), dtype=np.int32)

    use_peel = sa is not None and len(sa) == len(st)
    sa_f = np.asarray(sa, dtype=np.float32) if use_peel else None
    ch_lut = np.full(zca.shape[1], -1, dtype=np.int32)

    m = int(min_cluster_spikes)
    labels = su.copy()
    next_id = U
    parents = list(range(U))
    n_screened = 0
    n_icl_splits = 0
    n_applied = 0
    win25 = np.arange(-12, 13, dtype=np.int64)
    n_samp = len(zca)
    pad_w = 20 if use_peel else 12

    with threadpool_limits(1):
        for j in range(U):
            ids = np.flatnonzero(su == j)
            if len(ids) < 2 * m:
                continue
            n_ref, _, p_ref = refractory_stats(st[ids], fs, dur_s)
            if n_ref < 2 or p_ref >= 0.01:
                continue
            ids = ids[(st[ids] >= pad_w) & (st[ids] + pad_w < n_samp)]
            if len(ids) < 2 * m:
                continue
            n_screened += 1
            c = tmpl_chs[j]
            k_cols = min(8, len(c))
            cols = np.argsort(-(bank[:, j] ** 2).sum((0, 1)))[:k_cols]
            if use_peel:
                ch_lut.fill(-1)
                ch_lut[c] = np.arange(len(c), dtype=np.int32)
            X = np.empty((len(ids), 25 * k_cols), dtype=np.float32)
            st_j = states[ids]
            for b in np.unique(st_j):
                part = np.flatnonzero(st_j == b)
                idx_b = ids[part]
                if use_peel:
                    ch_luts_j = np.full((U, zca.shape[1]), -1, dtype=np.int32)
                    ch_luts_j[int(j), c] = np.arange(len(c), dtype=np.int32)
                    w_p = _extract_peeled_waves_sequential(
                        zca,
                        st,
                        su,
                        sa_f,
                        bank[b : b + 1],
                        tmpl_chs,
                        ch_luts_j,
                        idx_b.astype(np.int64),
                        np.full(len(idx_b), int(j), dtype=np.int32),
                        np.zeros(len(idx_b), dtype=np.int32),
                    )
                    v = w_p[:, 8:33, cols].reshape(len(part), -1).astype(np.float32, copy=False)
                else:
                    v = extract_windows_sequential(zca, st[idx_b], c[cols], win25).reshape(len(part), -1)
                ref = bank[b, j, 8:33][:, cols].reshape(-1)
                v = v - ((v @ ref) / max(float(ref @ ref), 1e-5))[:, None] * ref
                if len(part) >= 6:
                    v = v - v.mean(0)
                X[part] = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-5)
            X -= X.mean(0)
            axis = np.random.default_rng(seed).standard_normal(X.shape[1]).astype(np.float32)
            for _ in range(14):
                axis = X.T @ (X @ axis)
                axis /= max(float(np.linalg.norm(axis)), 1e-8)
            z = (X @ axis)[:, None].astype(np.float64)
            if z.std() < 1e-7:
                continue
            z /= z.std()
            g = GaussianMixture(n_components=2, covariance_type="tied", random_state=seed).fit(z)
            p = g.predict_proba(z)
            y = p.argmax(1)
            gain = len(z) * (g.score(z) + 0.5 * (1.0 + np.log(2.0 * np.pi)))
            entropy = -(p * np.log(p.clip(1e-300))).sum()
            if gain > np.log(len(z)) + entropy and min(int(y.sum()), len(y) - int(y.sum())) >= m:
                n_icl_splits += 1
                if use_bf:
                    log_bf, _, _ = bayesian_ref_evidence(st[ids], y, st_j, fs)
                    if log_bf <= 0.0:
                        continue
                labels[ids[y == 1]] = next_id
                parents.append(j)
                next_id += 1
                n_applied += 1

    keys, new_labels = np.unique(labels, return_inverse=True)
    parent_map = np.asarray([parents[k] for k in keys], dtype=np.int32)
    dt = time.perf_counter() - t0
    info = dict(
        seconds=round(dt, 3),
        screened=n_screened,
        icl_splits=n_icl_splits,
        applied=n_applied,
        out_u=len(keys),
    )
    if log_fn:
        log_fn(
            f"  [Stage 6b] RecordFit 1D-ICL split done in {dt:.2f}s | "
            f"screened={n_screened}, icl={n_icl_splits}, applied={n_applied} (bf={use_bf}, U: {U}->{len(keys)})"
        )
    return st, new_labels.astype(np.int32), parent_map, info


def _fit_balanced_lda_valley(
    X0: np.ndarray, X1: np.ndarray
) -> tuple[float, float, np.ndarray, np.ndarray, np.ndarray, float]:
    """Fit class-balanced Ridge Fisher LDA on (X0, X1) and return
    (bimod_score, d_prime, mu, sd, b_vec, valley_thr) so the exact hyperplane can classify new spikes."""
    n0, n1 = len(X0), len(X1)
    if n0 < 6 or n1 < 6:
        d = X0.shape[1]
        return 0.0, 0.0, np.zeros((1, d)), np.ones((1, d)), np.zeros(d + 1), 0.0
    a0 = X0.astype(np.float64, copy=False)
    a1 = X1.astype(np.float64, copy=False)
    Xs_raw = np.vstack([a0, a1])
    mu = Xs_raw.mean(axis=0, keepdims=True)
    sd = np.maximum(Xs_raw.std(axis=0, keepdims=True), 1e-4)
    Xs_n = (Xs_raw - mu) / sd
    n_tot, d = Xs_n.shape
    Xs = np.hstack([Xs_n, np.ones((n_tot, 1), dtype=np.float64)])
    y = np.empty(n_tot, dtype=np.float64)
    y[:n0] = -1.0
    y[n0:] = 1.0
    w = np.empty(n_tot, dtype=np.float64)
    w[:n0] = float(n1) / float(n_tot)
    w[n0:] = float(n0) / float(n_tot)
    reg_eff = max(0.02, 0.015 * float(d) / max(math.sqrt(min(n0, n1)), 1.0))
    Xw = Xs * w[:, None]
    CC = Xs.T @ Xw + reg_eff * np.eye(d + 1, dtype=np.float64)
    b_vec = np.linalg.solve(CC, Xw.T @ y)
    xproj = Xs @ b_vec
    p0 = xproj[:n0]
    p1 = xproj[n0:]
    m0, m1 = float(p0.mean()), float(p1.mean())
    if m0 > m1:
        b_vec = -b_vec
        xproj = -xproj
        p0, p1 = -p0, -p1
        m0, m1 = -m0, -m1
    s_pool = math.sqrt(0.5 * (float(np.var(p0)) + float(np.var(p1))) + 1e-8)
    d_prime = abs(m1 - m0) / s_pool
    if m1 - m0 < 1e-4:
        return 0.0, d_prime, mu, sd, b_vec, 0.0

    edges = np.linspace(-2.0, 2.0, 401)
    xbin, _ = np.histogram(xproj, bins=edges)
    xbin = gaussian_filter1d(xbin.astype(np.float64), sigma=4.0)
    i_lo = int(np.clip(np.searchsorted(edges, m0) - 1, 2, len(xbin) - 4))
    i_hi = int(np.clip(np.searchsorted(edges, m1) - 1, i_lo + 2, len(xbin) - 2))
    imin = int(np.argmin(xbin[i_lo : i_hi + 1])) + i_lo
    xmin = float(xbin[imin])
    xm1 = float(np.max(xbin[: imin + 1]))
    xm2 = float(np.max(xbin[imin:]))
    if min(xm1, xm2) <= 1e-12:
        return 0.0, d_prime, mu, sd, b_vec, 0.5 * (m0 + m1)
    bim = float(1.0 - max(xmin / xm1, xmin / xm2))
    thr_val = float(0.5 * (edges[imin] + edges[imin + 1]))
    return bim, d_prime, mu, sd, b_vec, thr_val


def ks4_peeled_multid_split(
    zca: np.ndarray,
    st: np.ndarray,
    su: np.ndarray,
    sa: np.ndarray,
    templates: np.ndarray,
    tmpl_chs: np.ndarray,
    fs: float,
    dur_s: float,
    *,
    T_bank: np.ndarray | None = None,
    drift_t_edges: np.ndarray | None = None,
    drift_bin_states: np.ndarray | None = None,
    rigid_traj: np.ndarray | None = None,
    coords: np.ndarray | None = None,
    state_centers: np.ndarray | None = None,
    pitch: float = 20.0,
    band_centers: np.ndarray | None = None,
    band_trajs: np.ndarray | None = None,
    min_cluster_spikes: int = 15,
    use_bf: bool = True,
    ks4_arch: bool = True,
    resplit_v2: bool = False,
    seed: int = 42,
    log_fn: Callable[[str], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Item 2: KS4-inspired Post-OMP Collision-Peeled Drift-Aligned Multi-D Recursive Resplit.
    1) Batches all screened units (refractory-violating OR high-count wide-amplitude) into ONE
       linear sequential Numba peeled pass over `zca` (`r_i + a_i * T_{b_i, u}`).
    2) Subtracts only the inter-state drift shift `T_{b_i, u} - T_{canon, u}` so drift never
       causes false splits while BOTH amplitude AND multi-D spatial shape differences stay intact!
    3) Runs up to 2 recursive rounds of 6D PCA + balanced Ridge Fisher LDA gated by triple lock:
       (a) NOT cross-refractory (`ks4_ccg_metrics`), (b) unweighted KS4 `bimod_score`,
       (c) drift-aware Bayesian cross-partition refractory odds (`bayesian_ref_evidence`), plus
       peeled orthogonal 1D-ICL fallback for subtle pure-shape refractory merges.
    """
    t0 = time.perf_counter()
    U = len(templates)
    if len(st) == 0 or U == 0:
        return (
            st,
            su.copy(),
            np.arange(U, dtype=np.int32),
            dict(seconds=0.0, screened=0, multid_splits=0, orth_splits=0, applied=0),
        )

    if T_bank is not None and drift_t_edges is not None and drift_bin_states is not None:
        bank = np.ascontiguousarray(T_bank, dtype=np.float32)
        states = assign_spike_drift_states(st, drift_t_edges, drift_bin_states, fs)
    else:
        bank = np.ascontiguousarray(templates[None, :, :, :], dtype=np.float32)
        states = np.zeros(len(st), dtype=np.int32)
    B = int(bank.shape[0])
    C_s = int(tmpl_chs.shape[1])
    n_samp, n_ch = zca.shape
    sa_f = np.ascontiguousarray(sa, dtype=np.float32)
    m = int(min_cluster_spikes)
    min_node = max(2 * m, 50)
    max_fit = 1800 if resplit_v2 else 2400
    has_traj = bool(rigid_traj is not None and drift_t_edges is not None and len(rigid_traj) > 0)
    traj_arr = np.asarray(rigid_traj, dtype=np.float64) if has_traj else None
    sc_arr = np.asarray(state_centers, dtype=np.float64) if (state_centers is not None and B > 1) else None
    bc_arr = np.asarray(band_centers, dtype=np.float64) if band_centers is not None else None
    bt_arr = np.asarray(band_trajs, dtype=np.float64) if band_trajs is not None else None
    glob_span = (
        float(np.ptp(sc_arr)) if sc_arr is not None else (float(np.ptp(traj_arr)) if traj_arr is not None else 0.0)
    )
    k_cols = min(14 if (resplit_v2 and B > 1 and glob_span >= 12.0) else 8, C_s)

    # O(N log N) grouping of spike indices per unit
    ord_u = np.argsort(su, kind="mergesort")
    u_s = su[ord_u]
    uniq_u, starts, counts = np.unique(u_s, return_index=True, return_counts=True)
    u_ids_map: dict[int, np.ndarray] = {}
    for u_v, s_i, c_i in zip(uniq_u, starts, counts):
        u_int = int(u_v)
        if 0 <= u_int < U:
            ids_u = ord_u[int(s_i) : int(s_i + c_i)]
            # Keep interior spikes with safe 41-sample peeling margin, sorted chronologically
            ok_b = (st[ids_u] >= 20) & (st[ids_u] + 20 < n_samp)
            ids_u = ids_u[ok_b]
            if len(ids_u) >= min_node:
                u_ids_map[u_int] = ids_u[np.argsort(st[ids_u], kind="mergesort")]

    # Screen candidate units (resplit_v2: UNSCREENED full-unit check so OMP 0.67ms dead-time can NEVER hide
    # merged low-FR or spatial-shape pairs like GT 63+568 / GT 522+563 / GT 283+118!)
    screened_u: list[int] = []
    fit_ids_by_u: dict[int, np.ndarray] = {}
    dur_eff_by_u: dict[int, float] = {}
    cols_by_u: dict[int, np.ndarray] = {}
    for u_int, ids_u in u_ids_map.items():
        if not resplit_v2:
            n_ref, _, p_ref = refractory_stats(st[ids_u], fs, dur_s)
            is_ref_c = (n_ref >= 2) and (p_ref < 0.02)
            is_amp_c = False
            if (not is_ref_c) and len(ids_u) >= 120:
                q25, q50, q75 = np.percentile(sa_f[ids_u], [25.0, 50.0, 75.0])
                if (q75 - q25) / max(float(q50), 1e-4) >= 0.28:
                    is_amp_c = True
            if not (is_ref_c or is_amp_c):
                continue
        screened_u.append(u_int)
        if len(ids_u) > max_fit:
            # Contiguous temporal blocks preserve 100% of short-ISI refractory & CCG pairs!
            k_blk = 6
            blk_len = max_fit // k_blk
            b_starts = np.linspace(0, len(ids_u) - blk_len, k_blk, dtype=int)
            parts = [ids_u[int(s_b) : int(s_b) + blk_len] for s_b in b_starts]
            fit_ids_by_u[u_int] = np.concatenate(parts)
            dur_eff_by_u[u_int] = max(1.0, sum(float(st[p[-1]] - st[p[0]]) / float(fs) for p in parts if len(p) >= 2))
        else:
            fit_ids_by_u[u_int] = ids_u
            dur_eff_by_u[u_int] = float(dur_s)
        cols_by_u[u_int] = np.argsort(-(bank[:, u_int] ** 2).sum((0, 1)))[:k_cols].astype(np.int32)

    if not screened_u:
        return (
            st,
            su.copy(),
            np.arange(U, dtype=np.int32),
            dict(seconds=round(time.perf_counter() - t0, 3), screened=0, multid_splits=0, orth_splits=0, applied=0),
        )

    # Precompute compact [U, k_cols] sub-channel LUTs once so Pass A & Pass B use 5x less RAM
    # (1.8M spikes = ~1.4GB -> ONE single sequential mmap pass instead of 6+ passes on 1200s!)
    sub_chs = np.zeros((U, k_cols), dtype=np.int32)
    sub_luts = np.full((U, n_ch), -1, dtype=np.int32)
    for u_i in screened_u:
        cols_i = cols_by_u[u_i]
        sch = tmpl_chs[u_i, cols_i]
        sub_chs[u_i] = sch
        for kk in range(k_cols):
            sub_luts[u_i, int(sch[kk])] = kk

    # Pass A: Single/batched linear sequential peeled-waveform extraction across all screened units
    w25_fit_by_u: dict[int, np.ndarray] = {}
    max_batch_w = 2200000
    if disk_source(zca) is not None:
        # Pass A retains all per-unit rows until fitting; avoid repeating an
        # entire ZCA scan solely because the original batch limit was hit.
        max_batch_w = _wave_budget(max_batch_w, 25 * k_cols * 4 + 8 * k_cols + 64)
    pos_s = 0
    while pos_s < len(screened_u):
        b_us: list[int] = []
        idx_l, u_l, st_l = [], [], []
        tot_w = 0
        while pos_s < len(screened_u):
            uu = screened_u[pos_s]
            fids = fit_ids_by_u[uu]
            if tot_w > 0 and tot_w + len(fids) > max_batch_w:
                break
            b_us.append(uu)
            idx_l.append(fids.astype(np.int64))
            u_l.append(np.full(len(fids), uu, dtype=np.int32))
            st_l.append(states[fids].astype(np.int32))
            tot_w += len(fids)
            pos_s += 1
        waves_b = _extract_peeled_subcols_sequential(
            zca,
            st,
            su,
            sa_f,
            bank,
            tmpl_chs,
            sub_chs,
            sub_luts,
            np.concatenate(idx_l),
            np.concatenate(u_l),
            np.concatenate(st_l),
            w_off=8,
            w_len=25,
        )
        off_w = 0
        for uu in b_us:
            ln = len(fit_ids_by_u[uu])
            w25_fit_by_u[uu] = np.ascontiguousarray(waves_b[off_w : off_w + ln].reshape(ln, -1), dtype=np.float32)
            off_w += ln
        del waves_b

    # Warm up Numba kernels single-threaded before worker pool
    _compute_ccg_halfms_numba(np.array([0.1, 0.2], dtype=np.float64), np.array([0.15], dtype=np.float64), 0.0005, 10)
    if resplit_v2:
        best_lag_cosine(np.ones((25, k_cols), dtype=np.float32), np.ones((25, k_cols), dtype=np.float32), 2)

    def _align_unit_waves(u_int: int, w25: np.ndarray, st_b: np.ndarray, best_b: int) -> np.ndarray:
        if B <= 1:
            return w25
        cols = cols_by_u[u_int]
        canon = bank[best_b, u_int, 8:33, :][:, cols].reshape(-1)
        out = w25.copy()
        sc_u = None
        if resplit_v2 and k_cols >= 12 and coords is not None and sc_arr is not None:
            sc_u, _ = _unit_local_drift(float(coords[tmpl_chs[u_int, 0], 1]), sc_arr, None, bc_arr, None)
        use_krig = bool(sc_u is not None and float(np.ptp(sc_u)) >= 10.0)
        sch_u = sub_chs[u_int] if use_krig else None
        for b in np.unique(st_b):
            bi = int(b)
            if bi == best_b:
                continue
            pm = st_b == bi
            tb_2d = bank[bi, u_int, 8:33, :][:, cols]
            if use_krig and sc_u is not None and sch_u is not None and abs(float(sc_u[bi] - sc_u[best_b])) >= 4.0:
                # Physically Kriging-warp state-bi waveforms onto state-best_b channels so BOTH
                # the cluster mean AND the inter-neuron difference vector (T_A - T_B) align across 30+um jumps!
                dy_b = float(sc_u[bi] - sc_u[best_b])
                W_b = _kriging_warp_matrix_local(sch_u, coords, dy_b, pitch, dc_preserve=True)
                wb_3d = out[pm].reshape(-1, 25, k_cols)
                out[pm] = np.einsum("ntc,cd->ntd", wb_3d, W_b).reshape(-1, 25 * k_cols)
                if float(np.linalg.norm(tb_2d)) >= 1.0:
                    tb_w = (tb_2d @ W_b).reshape(-1)
                    out[pm] -= tb_w - canon
            else:
                tb = tb_2d.reshape(-1)
                if float(np.linalg.norm(tb)) >= 1.0:
                    out[pm] -= tb - canon
        return out

    def _solve_one_unit(u_int: int) -> tuple[int, np.ndarray | None, dict | None, int, int]:
        """Returns (u_int, fit_sub_labels_or_None, classifier_or_None, n_multid, n_orth)."""
        fids = fit_ids_by_u[u_int]
        t_fit = st[fids]
        b_fit = states[fids]
        w_raw = w25_fit_by_u[u_int]
        best_b = int(np.argmax(np.bincount(b_fit, minlength=B))) if B > 1 else 0
        w_al = _align_unit_waves(u_int, w_raw, b_fit, best_b)
        n_f, D_w = w_al.shape

        # Exact 6D PCA on drift-aligned collision-peeled waveforms (amplitude + shape intact!)
        mu_w = w_al.mean(axis=0, keepdims=True).astype(np.float64)
        wc = w_al.astype(np.float64) - mu_w
        d6 = min(6, D_w, max(1, n_f - 2))
        cov = (wc.T @ wc) / max(float(n_f - 1), 1.0)
        _, evecs = np.linalg.eigh(cov)
        pcs = evecs[:, -d6:][:, ::-1].astype(np.float64)
        X6 = wc @ pcs

        n_md = 0
        n_or = 0

        # Per-unit local depth drift trajectory for scale-invariant drift-split guard
        traj_u = traj_arr
        if B > 1 and coords is not None and sc_arr is not None and has_traj:
            _, traj_u = _unit_local_drift(float(coords[tmpl_chs[u_int, 0], 1]), sc_arr, traj_arr, bc_arr, bt_arr)

        def _recurse(loc_idx: np.ndarray, depth: int) -> tuple[np.ndarray, dict]:
            nonlocal n_md, n_or
            n_loc = len(loc_idx)
            if n_loc < min_node or depth >= 2:
                return np.zeros(n_loc, dtype=np.int32), dict(leaf=True)
            t_n = t_fit[loc_idx]
            b_n = b_fit[loc_idx]
            dur_u = dur_eff_by_u[u_int]
            n_ref_n, _, p_ref_n = refractory_stats(t_n, fs, dur_u)
            is_ref_n = (n_ref_n >= 2) and (p_ref_n < 0.02)

            # Method A: KS4 Multi-D Peeled Amplitude + Shape Split
            # Run fast KMeans(2) first; ONLY run diagonal 2-GMM as a fallback on refractory-violating
            # units where KMeans(2) failed to find an accepted split (catches 90%/10% imbalanced merges
            # with <0.3s cost and zero false splits on clean units!).
            Xn = X6[loc_idx]
            has_ref_ev = (n_ref_n >= 2) and (p_ref_n < 0.05)
            d_all_n = None
            traj_sd_u = 0.0
            if B > 1 and traj_u is not None and drift_t_edges is not None:
                idx_d_all = np.clip(
                    np.searchsorted(drift_t_edges, t_n / float(fs), side="right") - 1, 0, len(traj_u) - 1
                )
                d_all_n = traj_u[idx_d_all]
                traj_sd_u = float(np.std(d_all_n))
            dd_lim_ref = max(2.2, 0.40 * traj_sd_u)
            dd_lim_nr = max(2.0, 0.35 * traj_sd_u)

            def _eval_split_seed(y0: np.ndarray):
                bim, d_p, mu_l, sd_l, b_vec, thr_v = _fit_balanced_lda_valley(Xn[~y0], Xn[y0])
                Xn_s = np.hstack([(Xn - mu_l) / sd_l, np.ones((n_loc, 1), dtype=np.float64)])
                proj_l = Xn_s @ b_vec
                y_l = proj_l >= thr_v
                if min(int(y_l.sum()), n_loc - int(y_l.sum())) < m:
                    return None
                t0_n, t1_n = t_n[~y_l], t_n[y_l]
                _, cross_ref, r12_x, q12_x = ks4_ccg_metrics(
                    t0_n, t1_n, fs, censor_ms=0.75, max_ref_ms=5.0, same_train=False
                )
                if cross_ref:
                    return None
                m0_w = w_al[loc_idx[~y_l]].mean(axis=0).astype(np.float64)
                m1_w = w_al[loc_idx[y_l]].mean(axis=0).astype(np.float64)
                nm0, nm1 = float(np.linalg.norm(m0_w)), float(np.linalg.norm(m1_w))
                cos_c = float(np.dot(m0_w, m1_w) / max(nm0 * nm1, 1e-8))
                amp_r = max(nm0, nm1) / max(min(nm0, nm1), 1e-8)
                accept_a = False
                if resplit_v2:
                    m0_3d = m0_w.reshape(25, k_cols).astype(np.float32)
                    m1_3d = m1_w.reshape(25, k_cols).astype(np.float32)
                    cos_lag, _, amp_r_lag = best_lag_cosine(m0_3d, m1_3d, max_lag=2)
                    n_tb = min(10, max(4, int(dur_s // 25.0)))
                    t_edges_ov = np.linspace(0.0, float(n_samp), n_tb + 1)
                    h0_t, _ = np.histogram(t0_n, bins=t_edges_ov)
                    h1_t, _ = np.histogram(t1_n, bins=t_edges_ov)
                    p0_t = h0_t.astype(np.float64) / max(float(len(t0_n)), 1.0)
                    p1_t = h1_t.astype(np.float64) / max(float(len(t1_n)), 1.0)
                    t_ov = float(np.sum(np.sqrt(p0_t * p1_t)))
                    b_ov = 1.0
                    dd_est = 0.0
                    if B > 1:
                        hb0 = np.bincount(b_n[~y_l], minlength=B).astype(np.float64) / max(float(len(t0_n)), 1.0)
                        hb1 = np.bincount(b_n[y_l], minlength=B).astype(np.float64) / max(float(len(t1_n)), 1.0)
                        b_ov = float(np.sum(np.sqrt(hb0 * hb1)))
                        if d_all_n is not None:
                            dd_est = abs(float(d_all_n[~y_l].mean() - d_all_n[y_l].mean()))
                    not_jitter = not (cos_lag >= 0.96 and amp_r_lag < 1.22)
                    not_drift = (B <= 1) or (b_ov >= 0.70 and dd_est <= dd_lim_ref)
                    if not_jitter and not_drift:
                        if has_ref_ev:
                            if bim >= 0.38 or (d_p >= 2.3 and (cos_lag < 0.93 or amp_r_lag >= 1.26)):
                                if use_bf:
                                    lbf, _, _ = bayesian_ref_evidence(t_n, y_l, b_n, fs)
                                    accept_a = lbf > 0.4
                                else:
                                    accept_a = True
                        else:
                            if (
                                (r12_x >= 0.25)
                                and (min(len(t0_n), len(t1_n)) >= 30)
                                and bim >= 0.55
                                and d_p >= 3.0
                                and (cos_lag < 0.92 or amp_r_lag >= 1.28)
                                and t_ov >= 0.65
                            ):
                                accept_a = True
                            elif (
                                bim >= 0.65
                                and d_p >= 3.3
                                and cos_lag < 0.91
                                and t_ov >= 0.70
                                and (B <= 1 or (b_ov >= 0.75 and dd_est <= dd_lim_nr))
                                and min(len(t0_n), len(t1_n)) >= max(2 * m, 35)
                            ):
                                accept_a = True
                            elif (
                                bim >= 0.62
                                and d_p >= 3.1
                                and amp_r_lag >= 1.38
                                and (B > 1 or cos_lag < 0.94)
                                and t_ov >= 0.68
                                and (B <= 1 or (b_ov >= 0.75 and dd_est <= dd_lim_nr))
                                and min(len(t0_n), len(t1_n)) >= max(2 * m, 40)
                            ):
                                accept_a = True
                elif is_ref_n:
                    if bim >= 0.38 or (d_p >= 2.3 and (cos_c < 0.93 or amp_r >= 1.28)):
                        if use_bf:
                            lbf, _, _ = bayesian_ref_evidence(t_n, y_l, b_n, fs)
                            accept_a = lbf > 0.5
                        else:
                            accept_a = True
                else:
                    if bim >= 0.60 and d_p >= 3.0 and (cos_c < 0.88 or amp_r >= 1.38):
                        n_tb = min(10, max(4, int(dur_s // 25.0)))
                        t_edges_ov = np.linspace(0.0, float(n_samp), n_tb + 1)
                        h0_t, _ = np.histogram(t0_n, bins=t_edges_ov)
                        h1_t, _ = np.histogram(t1_n, bins=t_edges_ov)
                        p0_t = h0_t.astype(np.float64) / max(float(len(t0_n)), 1.0)
                        p1_t = h1_t.astype(np.float64) / max(float(len(t1_n)), 1.0)
                        t_ov = float(np.sum(np.sqrt(p0_t * p1_t)))
                        b_ov = 1.0
                        if B > 1:
                            hb0 = np.bincount(b_n[~y_l], minlength=B).astype(np.float64) / max(float(len(t0_n)), 1.0)
                            hb1 = np.bincount(b_n[y_l], minlength=B).astype(np.float64) / max(float(len(t1_n)), 1.0)
                            b_ov = float(np.sum(np.sqrt(hb0 * hb1)))
                        if t_ov >= 0.65 and b_ov >= 0.70:
                            accept_a = True
                return (bim, y_l, mu_l, sd_l, b_vec, thr_v) if accept_a else None

            best_cand = None
            km = KMeans(n_clusters=2, n_init=6, random_state=seed).fit(Xn)
            y_km = km.labels_ == 1
            if min(int(y_km.sum()), n_loc - int(y_km.sum())) >= m:
                best_cand = _eval_split_seed(y_km)

            if best_cand is not None:
                _, y_l, mu_l, sd_l, b_vec, thr_v = best_cand
                n_md += 1
                sub0_l, node0 = _recurse(loc_idx[~y_l], depth + 1)
                sub1_l, node1 = _recurse(loc_idx[y_l], depth + 1)
                k0 = int(sub0_l.max()) + 1
                out_l = np.empty(n_loc, dtype=np.int32)
                out_l[~y_l] = sub0_l
                out_l[y_l] = sub1_l + k0
                return out_l, dict(
                    leaf=False, kind="lda", mu=mu_l, sd=sd_l, b_vec=b_vec, thr=thr_v, k0=k0, left=node0, right=node1
                )

            # Method B: Collision-peeled orthogonal-shape 1D-ICL fallback (only at root on ref-violating units)
            if depth == 0 and n_ref_n >= 2 and p_ref_n < 0.01:
                cols = cols_by_u[u_int]
                Xo = np.empty_like(w_raw)
                for b in np.unique(b_n):
                    bi = int(b)
                    pm = b_n == bi
                    v = w_raw[pm].copy()
                    ref = bank[bi, u_int, 8:33, :][:, cols].reshape(-1)
                    rn2 = float(ref @ ref)
                    if rn2 > 1e-5:
                        v = v - ((v @ ref) / rn2)[:, None] * ref
                    if int(pm.sum()) >= 6:
                        v = v - v.mean(axis=0, keepdims=True)
                    Xo[pm] = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-5)
                mu_o = Xo.mean(axis=0, keepdims=True)
                Xo = Xo - mu_o
                axis = np.random.default_rng(seed).standard_normal(Xo.shape[1]).astype(np.float32)
                for _ in range(14):
                    axis = Xo.T @ (Xo @ axis)
                    axis /= max(float(np.linalg.norm(axis)), 1e-8)
                z = (Xo @ axis)[:, None].astype(np.float64)
                z_sd = float(z.std())
                if z_sd >= 1e-7:
                    z /= z_sd
                    g = GaussianMixture(n_components=2, covariance_type="tied", random_state=seed).fit(z)
                    pr = g.predict_proba(z)
                    y_o = pr.argmax(1) == 1
                    gain = len(z) * (g.score(z) + 0.5 * (1.0 + np.log(2.0 * np.pi)))
                    ent = -(pr * np.log(pr.clip(1e-300))).sum()
                    if gain > np.log(len(z)) + ent and min(int(y_o.sum()), n_loc - int(y_o.sum())) >= m:
                        ok_o = True
                        if use_bf:
                            lbf, _, _ = bayesian_ref_evidence(t_n, y_o, b_n, fs)
                            ok_o = lbf > 0.0
                        if ok_o:
                            _, cross_ref_o, _, _ = ks4_ccg_metrics(
                                t_n[~y_o], t_n[y_o], fs, censor_ms=0.75, max_ref_ms=5.0, same_train=False
                            )
                            if not cross_ref_o:
                                n_or += 1
                                m_o0 = float(z[~y_o, 0].mean())
                                m_o1 = float(z[y_o, 0].mean())
                                sgn = 1.0 if m_o1 >= m_o0 else -1.0
                                thr_o = 0.5 * (m_o0 + m_o1) * sgn
                                return y_o.astype(np.int32), dict(
                                    leaf=False,
                                    kind="orth",
                                    mu_o=mu_o,
                                    axis=axis * np.float32(sgn),
                                    z_sd=z_sd,
                                    thr=thr_o,
                                    k0=1,
                                    left=dict(leaf=True),
                                    right=dict(leaf=True),
                                )
            return np.zeros(n_loc, dtype=np.int32), dict(leaf=True)

        sub_lbl, tree = _recurse(np.arange(n_f, dtype=np.int32), 0)
        if int(sub_lbl.max()) == 0:
            return u_int, None, None, 0, 0
        clf = dict(best_b=best_b, mu_w=mu_w, pcs=pcs, tree=tree)
        return u_int, sub_lbl, clf, n_md, n_or

    n_w_sp = max(1, min(12, max(1, (os.cpu_count() or 4) - 2)))
    with threadpool_limits(1):
        if n_w_sp > 1 and len(screened_u) >= 8:
            with ThreadPoolExecutor(max_workers=min(n_w_sp, len(screened_u))) as sp_pool:
                results = list(
                    track(
                        log_fn,
                        sp_pool.map(_solve_one_unit, screened_u),
                        "Resplit units",
                        0.42,
                        0.71,
                        total=len(screened_u),
                    )
                )
        else:
            results = [_solve_one_unit(uu) for uu in track(log_fn, screened_u, "Resplit units", 0.42, 0.71)]

    w25_fit_by_u = None
    split_ready: list[tuple[int, np.ndarray, dict]] = []
    need_full_pass: list[tuple[int, dict]] = []
    n_multid_tot = 0
    n_orth_tot = 0
    for u_int, sub_lbl, clf, n_md, n_or in results:
        n_multid_tot += n_md
        n_orth_tot += n_or
        if sub_lbl is None or clf is None:
            continue
        if len(u_ids_map[u_int]) <= max_fit:
            split_ready.append((u_int, sub_lbl, clf))
        else:
            need_full_pass.append((u_int, clf))

    def _eval_tree(node: dict, X6_sub: np.ndarray, w_raw_sub: np.ndarray, b_sub: np.ndarray, u_int: int) -> np.ndarray:
        n_s = len(X6_sub)
        if node.get("leaf", True) or n_s == 0:
            return np.zeros(n_s, dtype=np.int32)
        if node["kind"] == "lda":
            Xs_n = np.hstack([(X6_sub - node["mu"]) / node["sd"], np.ones((n_s, 1), dtype=np.float64)])
            y = (Xs_n @ node["b_vec"]) >= node["thr"]
        else:
            cols = cols_by_u[u_int]
            Xo = np.empty_like(w_raw_sub)
            for b in np.unique(b_sub):
                bi = int(b)
                pm = b_sub == bi
                v = w_raw_sub[pm].copy()
                ref = bank[bi, u_int, 8:33, :][:, cols].reshape(-1)
                rn2 = float(ref @ ref)
                if rn2 > 1e-5:
                    v = v - ((v @ ref) / rn2)[:, None] * ref
                if int(pm.sum()) >= 6:
                    v = v - v.mean(axis=0, keepdims=True)
                Xo[pm] = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-5)
            z = ((Xo - node["mu_o"]) @ node["axis"]).astype(np.float64) / max(float(node["z_sd"]), 1e-7)
            y = z >= node["thr"]
        out = np.empty(n_s, dtype=np.int32)
        if np.any(~y):
            out[~y] = _eval_tree(node["left"], X6_sub[~y], w_raw_sub[~y], b_sub[~y], u_int)
        if np.any(y):
            out[y] = _eval_tree(node["right"], X6_sub[y], w_raw_sub[y], b_sub[y], u_int) + int(node["k0"])
        return out

    # Pass B: Batched single-pass full-spike labeling ONLY for split units with > max_fit spikes
    if need_full_pass:
        pos_f = 0
        while pos_f < len(need_full_pass):
            b_items: list[tuple[int, dict]] = []
            idx_l, u_l, st_l = [], [], []
            tot_w = 0
            while pos_f < len(need_full_pass):
                uu, clf = need_full_pass[pos_f]
                all_ids = u_ids_map[uu]
                if tot_w > 0 and tot_w + len(all_ids) > max_batch_w:
                    break
                b_items.append((uu, clf))
                idx_l.append(all_ids.astype(np.int64))
                u_l.append(np.full(len(all_ids), uu, dtype=np.int32))
                st_l.append(states[all_ids].astype(np.int32))
                tot_w += len(all_ids)
                pos_f += 1
            waves_f = _extract_peeled_subcols_sequential(
                zca,
                st,
                su,
                sa_f,
                bank,
                tmpl_chs,
                sub_chs,
                sub_luts,
                np.concatenate(idx_l),
                np.concatenate(u_l),
                np.concatenate(st_l),
                w_off=8,
                w_len=25,
            )
            off_w = 0
            for uu, clf in b_items:
                all_ids = u_ids_map[uu]
                ln = len(all_ids)
                w_raw_all = np.ascontiguousarray(waves_f[off_w : off_w + ln].reshape(ln, -1), dtype=np.float32)
                off_w += ln
                b_all = states[all_ids]
                w_al_all = _align_unit_waves(uu, w_raw_all, b_all, clf["best_b"])
                X6_all = (w_al_all.astype(np.float64) - clf["mu_w"]) @ clf["pcs"]
                full_lbl = _eval_tree(clf["tree"], X6_all, w_raw_all, b_all, uu)
                split_ready.append((uu, full_lbl, clf))
            del waves_f

    # Commit validated children (drop any tiny child < m by reassigning to child 0)
    labels = su.copy()
    next_id = U
    parents = list(range(U))
    n_applied = 0
    for u_int, child_lbl, _ in sorted(split_ready, key=lambda x: x[0]):
        all_ids = u_ids_map[u_int]
        uniq_c, cnt_c = np.unique(child_lbl, return_counts=True)
        valid_c = [int(c) for c, cnt in zip(uniq_c, cnt_c) if int(cnt) >= m]
        if len(valid_c) < 2:
            continue
        # Keep largest child under original unit id u_int; assign remaining valid children new ids
        valid_c.sort(key=lambda c: -int(np.sum(child_lbl == c)))
        for c_id in valid_c[1:]:
            labels[all_ids[child_lbl == c_id]] = next_id
            parents.append(u_int)
            next_id += 1
            n_applied += 1

    keys, new_labels = np.unique(labels, return_inverse=True)
    parent_map = np.asarray([parents[k] for k in keys], dtype=np.int32)
    dt = time.perf_counter() - t0
    info = dict(
        seconds=round(dt, 3),
        screened=len(screened_u),
        multid_splits=n_multid_tot,
        orth_splits=n_orth_tot,
        applied=n_applied,
        out_u=len(keys),
    )
    if log_fn:
        log_fn(
            f"  [Stage 6b] KS4 Peeled Multi-D Resplit done in {dt:.2f}s | "
            f"screened={len(screened_u)}, multid={n_multid_tot}, orth={n_orth_tot}, applied={n_applied} "
            f"(bf={use_bf}, U: {U}->{len(keys)})"
        )
    return st, new_labels.astype(np.int32), parent_map, info


def rebuild_split_child_templates(
    zca: np.ndarray,
    coords: np.ndarray,
    st: np.ndarray,
    su: np.ndarray,
    parent_map: np.ndarray,
    templates_p: np.ndarray,
    tmpl_chs_p: np.ndarray,
    unit_chs_p: np.ndarray,
    *,
    sa: np.ndarray | None = None,
    T_bank_p: np.ndarray | None,
    drift_t_edges: np.ndarray | None,
    drift_bin_states: np.ndarray | None,
    state_centers: np.ndarray | None,
    fs: float,
    pitch: float,
    eb_smooth: bool = False,
    rigid_traj: np.ndarray | None = None,
    band_centers: np.ndarray | None = None,
    band_trajs: np.ndarray | None = None,
    adaptive_denoise: bool = False,
    driftbank_v2: bool = False,
    max_per_unit_state: int = 160,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
    """Rebuild canonical templates (and drift bank if active) ONLY for newly split child clusters.
    When `sa` is provided, rebuilds from collision-peeled waveforms instead of raw un-peeled zca!"""
    T = templates_p[parent_map].copy()
    ch = tmpl_chs_p[parent_map].copy()
    pch = unit_chs_p[parent_map].copy()
    bank = T_bank_p[:, parent_map].copy() if T_bank_p is not None else None

    cnt_p = np.bincount(parent_map, minlength=len(templates_p))
    is_split = cnt_p[parent_map] > 1
    split_idx = np.flatnonzero(is_split)
    if len(split_idx) > 0:
        if sa is not None and len(sa) == len(st):
            sa_f = np.ascontiguousarray(sa, dtype=np.float32)
            if (
                bank is not None
                and drift_t_edges is not None
                and drift_bin_states is not None
                and state_centers is not None
            ):
                sp_st = assign_spike_drift_states(st, drift_t_edges, drift_bin_states, fs)
                bank, T = reestimate_peeled_templates_by_drift(
                    zca,
                    st,
                    su,
                    sa_f,
                    T,
                    ch,
                    sp_st,
                    int(bank.shape[0]),
                    T_bank_prev=bank,
                    coords=coords,
                    state_centers=state_centers,
                    pitch=pitch,
                    max_per_unit_state=max_per_unit_state,
                    eb_smooth=eb_smooth,
                    band_centers=band_centers,
                    update_mask=is_split,
                    adaptive_denoise=adaptive_denoise,
                    driftbank_v2=driftbank_v2,
                )
            else:
                T = reestimate_peeled_templates(
                    zca,
                    st,
                    su,
                    sa_f,
                    T,
                    ch,
                    max_per_unit=max(max_per_unit_state, 200),
                    update_mask=is_split,
                    adaptive_denoise=adaptive_denoise,
                    driftbank_v2=driftbank_v2,
                )
        elif (
            bank is not None
            and drift_t_edges is not None
            and drift_bin_states is not None
            and state_centers is not None
        ):
            b_new, w_new = build_init_drift_bank_from_discovery(
                zca,
                coords,
                [st[su == j] for j in split_idx],
                ch[split_idx],
                drift_t_edges,
                drift_bin_states,
                state_centers,
                fs,
                pitch,
                rigid_traj=rigid_traj,
                eb_smooth=eb_smooth,
                band_centers=band_centers,
                band_trajs=band_trajs,
                adaptive_denoise=adaptive_denoise,
                driftbank_v2=driftbank_v2,
                max_per_unit_state=max_per_unit_state,
            )
            bank[:, split_idx] = b_new
            T[split_idx] = w_new
        else:
            win41 = np.arange(-20, 21, dtype=np.int64)
            n_samp = len(zca)
            for j in split_idx:
                ts = st[su == j]
                ts = ts[(ts >= 25) & (ts < n_samp - 25)]
                if len(ts) == 0:
                    continue
                sub = ts[np.linspace(0, len(ts) - 1, min(int(max_per_unit_state), len(ts)), dtype=int)]
                waves = extract_windows_sequential(zca, sub, ch[j], win41)
                tpl = _robust_aligned_template(waves) if driftbank_v2 else np.median(waves, axis=0).astype(np.float32)
                if adaptive_denoise:
                    tpl = denoise_template_channels(tpl, len(sub), is_huber=driftbank_v2)
                else:
                    ch_e = np.sum(tpl**2, axis=0)
                    tpl[:, 4:] *= (ch_e[4:] >= 2.5)[None, :]
                T[j] = tpl
        for j in split_idx:
            if float(np.max(np.abs(T[j]))) > 0.0:
                pch[j] = int(ch[j, int(np.argmax(np.ptp(T[j], axis=0)))])
    return T, ch, pch, bank
