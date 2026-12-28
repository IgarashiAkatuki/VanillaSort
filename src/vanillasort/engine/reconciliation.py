"""Reassign spikes from overlapping secondary templates."""

from __future__ import annotations

import math
import time
from bisect import bisect_left, insort
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import numpy as np
from numba import njit
from scipy.spatial.distance import cdist

from .bank import assign_spike_drift_states
from .metrics import best_lag_cosine_ch, ks4_ccg_metrics, refractory_stats
from .streaming import disk_source, zca_blocks
from .subtraction import compute_peeled_residual_chunk


@njit(cache=True)
def _eval_dissolved_spike_numba(
    res: np.ndarray,
    T_core: np.ndarray,
    n2_core: np.ndarray,
    ch_nz: np.ndarray,
    tmpl_chs: np.ndarray,
    cand_v: np.ndarray,
    cand_lag0: np.ndarray,
    n_cand: int,
    t_rel: int,
    b_st: int,
    hw_c: int,
    lag_rad: int,
    lam_amp: float,
    amp_min: float,
    amp_max: float,
    min_cos: float,
    min_z: float,
    min_z_frac: float,
):
    """Evaluate all surviving candidate hosts around their template-aligned lag +-lag_rad.
    Returns (best_v, best_dlag, best_a_raw, best_score)."""
    L_r = res.shape[0]
    W_c = T_core.shape[2]
    C_s = T_core.shape[3]
    best_v = -1
    best_dlag = 0
    best_a = 1.0
    best_sc = 0.0

    for ci in range(n_cand):
        v = int(cand_v[ci])
        n2 = float(n2_core[b_st, v])
        if n2 < 4.0:
            continue
        norm_v = math.sqrt(n2)
        req_z = max(min_z, min_z_frac * norm_v)
        l0 = int(cand_lag0[ci])
        for dlag in range(l0 - lag_rad, l0 + lag_rad + 1):
            t_c = t_rel + dlag
            t0 = t_c - hw_c
            if t0 < 0 or t0 + W_c > L_r:
                continue
            dot = 0.0
            e_win = 0.0
            for c in range(C_s):
                if ch_nz[b_st, v, c] == 0:
                    continue
                ch = int(tmpl_chs[v, c])
                for w in range(W_c):
                    rv = float(res[t0 + w, ch])
                    tv = float(T_core[b_st, v, w, c])
                    dot += rv * tv
                    e_win += rv * rv
            if dot <= 0.0 or e_win <= 1e-8:
                continue
            z_m = dot / norm_v
            if z_m < req_z:
                continue
            a_raw = dot / n2
            if a_raw < amp_min or a_raw > amp_max:
                continue
            cos_w = dot / math.sqrt(e_win * n2)
            if cos_w < min_cos:
                continue
            a_hat = (dot + lam_amp) / (n2 + lam_amp)
            sc = 2.0 * a_hat * dot - a_hat * a_hat * n2 - lam_amp * (a_hat - 1.0) * (a_hat - 1.0)
            if sc > best_sc:
                best_sc = sc
                best_v = v
                best_dlag = dlag
                best_a = a_raw
    return best_v, best_dlag, best_a, best_sc


@njit(cache=True)
def _subtract_one_spike_numba(
    res: np.ndarray,
    bank: np.ndarray,
    tmpl_chs: np.ndarray,
    t_rel: int,
    v: int,
    a: float,
    b_st: int,
) -> None:
    """In-place exact full-rank subtraction after accepting a dissolved spike."""
    L_r = res.shape[0]
    W_t = bank.shape[2]
    C_s = bank.shape[3]
    hw = W_t // 2
    t0 = t_rel - hw
    w0 = 0 if t0 >= 0 else -t0
    w1 = W_t if t0 + W_t <= L_r else L_r - t0
    if w1 <= w0:
        return
    a32 = np.float32(a)
    for c in range(C_s):
        ch = int(tmpl_chs[v, c])
        for w in range(w0, w1):
            res[t0 + w, ch] -= a32 * bank[b_st, v, w, c]


def dissolve_parasitic_clones_and_reassign(
    zca,
    coords: np.ndarray,
    fs: float,
    st: np.ndarray,
    su: np.ndarray,
    sa: np.ndarray,
    templates: np.ndarray,
    tmpl_chs: np.ndarray,
    unit_chs: np.ndarray,
    norms: np.ndarray,
    *,
    T_bank: np.ndarray | None = None,
    drift_t_edges: np.ndarray | None = None,
    drift_bin_states: np.ndarray | None = None,
    motion_active: bool = False,
    drift_span_um: float = 0.0,
    chunk_samples: int = 131072,
    log_fn: Callable[[str], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, dict]:
    """Identify parasitic dirty/lag-shifted clone units, remove them from the template pool,
    and competitively reassign ONLY their high-confidence clean spikes onto surviving hosts."""
    t0_wall = time.perf_counter()
    U = len(templates)
    N = len(st)
    n_samp = int(zca.shape[0])
    dur_s = float(n_samp) / max(float(fs), 1.0)
    if U < 2 or N == 0 or n_samp < 256:
        return (
            st,
            su,
            sa,
            templates,
            tmpl_chs,
            unit_chs,
            norms,
            T_bank,
            dict(seconds=0.0, n_dissolved=0, n_rescued=0, n_dropped=0),
        )

    # 1) Per-unit spike trains & refractory stats
    ord_u = np.argsort(su, kind="mergesort")
    us = su[ord_u]
    uu, si_u, ci_u = np.unique(us, return_index=True, return_counts=True)
    trains = [np.empty(0, dtype=np.int64) for _ in range(U)]
    cnts = np.zeros(U, dtype=np.int64)
    c_self = np.zeros(U, dtype=np.float32)
    nref_self = np.zeros(U, dtype=np.int32)
    for u_val, s_i, c_i in zip(uu, si_u, ci_u):
        u_i = int(u_val)
        tu = np.sort(st[ord_u[int(s_i) : int(s_i + c_i)]])
        trains[u_i] = tu
        cnts[u_i] = int(c_i)
        if c_i >= 2:
            nr_u, ct_u, _ = refractory_stats(tu, fs, dur_s, ref_ms=1.5)
            c_self[u_i] = float(ct_u)
            nref_self[u_i] = int(nr_u)

    # 2) Strict identification of parasitic clones (ascending count order; hosts are protected!)
    u_pchs = np.asarray(unit_chs, dtype=np.int32)
    dmat_u = cdist(coords[u_pchs], coords[u_pchs])
    radius_um = max(70.0, min(100.0, float(drift_span_um) + 25.0)) if motion_active else 70.0

    dissolve = np.zeros(U, dtype=bool)
    is_host = np.zeros(U, dtype=bool)
    # Cache pairwise (bcos, blag) for candidate hosts so Phase 2 centers lag search cleanly
    order_asc = np.argsort(cnts, kind="mergesort")
    for u_i in order_asc:
        u = int(u_i)
        if cnts[u] < 20 or is_host[u]:
            continue
        nbrs = np.flatnonzero((dmat_u[u] <= radius_um) & (np.arange(U) != u) & (~dissolve) & (cnts >= cnts[u]))
        if len(nbrs) == 0:
            continue
        best_h = -1
        best_cos = 0.0
        for h_i in nbrs:
            h = int(h_i)
            bcos, blag, ampr = best_lag_cosine_ch(templates[h], tmpl_chs[h], templates[u], tmpl_chs[u], 15)
            if not ((bcos >= 0.82 and ampr <= 1.85) or (bcos >= 0.90 and ampr <= 2.20)):
                continue
            tu_al = np.sort(trains[u] - int(blag))
            _, _, r12_x, q12_x = ks4_ccg_metrics(trains[h], tu_al, fs, censor_ms=0.75, max_ref_ms=5.0, same_train=False)
            # Must statistically prove spike theft / cross-refractoriness (immune to independent neurons!)
            if not (q12_x < 0.005 and r12_x < 0.48):
                continue
            is_larger_or_cleaner = (cnts[h] >= 1.5 * cnts[u]) or (c_self[h] + 0.08 < c_self[u])
            # Rule 1: Lag-shifted clone (|lag|>=2) — primary source of stolen Recall!
            is_lag_clone = (
                abs(int(blag)) >= 2
                and bcos >= 0.84
                and r12_x < 0.45
                and (is_larger_or_cleaner or c_self[u] >= 0.14 or r12_x < 0.20)
            )
            # Rule 2: Zero-lag same-amplitude twin (strict ampr<=1.22 + post-OMP-deadtime 1.25ms check!)
            is_clean_twin = False
            if abs(int(blag)) <= 1 and bcos >= 0.86 and ampr <= 1.22 and r12_x < 0.22:
                if c_self[u] >= 0.14:
                    is_clean_twin = True
                else:
                    _, _, r12_125, q12_125 = ks4_ccg_metrics(
                        trains[h], tu_al, fs, censor_ms=1.25, max_ref_ms=5.0, same_train=False
                    )
                    is_clean_twin = (r12_125 < 0.28 and q12_125 < 0.01) or (bcos >= 0.95 and r12_x < 0.12)
            # Rule 3: Zero-lag dirty parasite stealing from a much larger, cleaner host
            is_dirty_parasite = (
                abs(int(blag)) <= 1
                and c_self[u] >= 0.18
                and nref_self[u] >= 5
                and cnts[h] >= 1.5 * cnts[u]
                and (c_self[h] + 0.08 < c_self[u])
                and bcos >= 0.82
                and ampr <= 1.45
                and r12_x < 0.45
            )
            if (is_lag_clone or is_clean_twin or is_dirty_parasite) and bcos > best_cos:
                best_cos = float(bcos)
                best_h = h
        if best_h >= 0:
            dissolve[u] = True
            is_host[best_h] = True

    n_cand_diss = int(dissolve.sum())
    if n_cand_diss == 0:
        return (
            st,
            su,
            sa,
            templates,
            tmpl_chs,
            unit_chs,
            norms,
            T_bank,
            dict(seconds=time.perf_counter() - t0_wall, n_dissolved=0, n_rescued=0, n_dropped=0),
        )

    # 3) Build surviving local host table for each dissolved unit (strict bcos>=0.78 prevents cross-leak!)
    max_hosts = 4
    cand_v_tbl = np.full((U, max_hosts), -1, dtype=np.int32)
    cand_lag0_tbl = np.zeros((U, max_hosts), dtype=np.int32)
    cand_cnt_tbl = np.zeros(U, dtype=np.int32)
    surv_ids = np.flatnonzero(~dissolve)
    for u in np.flatnonzero(dissolve):
        u_i = int(u)
        nbrs_s = surv_ids[dmat_u[u_i, surv_ids] <= radius_um]
        scored_h = []
        for v_i in nbrs_s:
            v = int(v_i)
            bcos, blag, ampr = best_lag_cosine_ch(templates[v], tmpl_chs[v], templates[u_i], tmpl_chs[u_i], 15)
            if bcos >= 0.78 and ampr <= 2.30:
                scored_h.append((bcos, v, -int(blag)))
        scored_h.sort(key=lambda x: -x[0])
        for k_h, (_, v, l0) in enumerate(scored_h[:max_hosts]):
            cand_v_tbl[u_i, k_h] = v
            cand_lag0_tbl[u_i, k_h] = l0
        cand_cnt_tbl[u_i] = min(len(scored_h), max_hosts)

    # 4) Exact full-rank peeled competitive reassignment of dissolved units' spikes
    use_drift = (
        T_bank is not None
        and T_bank.ndim == 4
        and T_bank.shape[0] > 1
        and T_bank.shape[1] == U
        and drift_t_edges is not None
        and drift_bin_states is not None
    )
    bank = np.ascontiguousarray(T_bank if use_drift else templates[None, :, :, :], dtype=np.float32)
    B, _, W_t, C_s = bank.shape
    sp_states = (
        assign_spike_drift_states(st, drift_t_edges, drift_bin_states, fs) if use_drift else np.zeros(N, dtype=np.int32)
    )
    w_off = max(0, (W_t - 25) // 2)
    W_c = min(25, W_t)
    hw_c = W_c // 2
    T_core = np.ascontiguousarray(bank[:, :, w_off : w_off + W_c, :], dtype=np.float32)
    n2_core = np.sum(T_core.astype(np.float64) ** 2, axis=(2, 3)).astype(np.float32)
    ch_en = np.sum(T_core.astype(np.float64) ** 2, axis=2)
    ch_nz = np.ascontiguousarray((ch_en > 1e-4).astype(np.uint8))
    tmpl_chs_c = np.ascontiguousarray(tmpl_chs, dtype=np.int32)

    # Peel ONLY surviving (non-dissolved) spikes so dissolved spikes sit intact in residual!
    m_surv_sp = ~dissolve[su]
    st_peel = st[m_surv_sp]
    su_peel = su[m_surv_sp]
    sa_peel = sa[m_surv_sp]
    sp_peel = sp_states[m_surv_sp] if use_drift else None
    peel_tmpls = bank if use_drift else np.ascontiguousarray(templates, dtype=np.float32)
    d_zeros = np.zeros_like(peel_tmpls, dtype=np.float32)
    dn2_zeros = np.zeros((B, U) if use_drift else (U,), dtype=np.float32)

    pad = 45
    chunks = []
    for s in range(0, n_samp, int(chunk_samples)):
        e = min(n_samp, s + int(chunk_samples))
        lo_k = int(np.searchsorted(st, s, side="left"))
        hi_k = int(np.searchsorted(st, e, side="left"))
        if hi_k > lo_k and np.any(dissolve[su[lo_k:hi_k]]):
            chunks.append((max(0, s - pad), min(n_samp, e + pad), lo_k, hi_k))

    st_new_arr = st.copy()
    su_new_arr = su.copy()
    sa_new_arr = sa.copy()
    rescued_by_src = np.zeros(U, dtype=np.int64)
    added_by_dst: list[list[int]] = [[] for _ in range(U)]
    ref_dest_s = int(round(1.0e-3 * fs))  # 1.0ms guard preserves fast-spiking neurons' 1.1-1.5ms spikes!

    def _fetch_res(s0_: int, e0_: int, raw_f16=None) -> np.ndarray:
        return compute_peeled_residual_chunk(
            zca,
            s0_,
            e0_,
            st_peel,
            su_peel,
            sa_peel,
            peel_tmpls,
            tmpl_chs_c,
            d_zeros,
            dn2_zeros,
            spike_states=sp_peel,
            raw_f16=raw_f16,
        )

    stream_res = disk_source(zca) is not None
    res_ranges = (c[:2] for c in chunks) if stream_res else ()
    with zca_blocks(zca, res_ranges, "dissolve_p0") as raw_blocks, ThreadPoolExecutor(max_workers=1) as pf_pool:
        fut = (
            pf_pool.submit(_fetch_res, chunks[0][0], chunks[0][1], next(raw_blocks) if stream_res else None)
            if chunks
            else None
        )
        for ci, (s0, e0, lo_k, hi_k) in enumerate(chunks):
            res = fut.result()
            if ci + 1 < len(chunks):
                fut = pf_pool.submit(
                    _fetch_res, chunks[ci + 1][0], chunks[ci + 1][1], next(raw_blocks) if stream_res else None
                )
            diss_loc = np.flatnonzero(dissolve[su[lo_k:hi_k]])
            if len(diss_loc) == 0:
                continue
            # Process stronger dissolved spikes first within each chunk
            diss_glob = lo_k + diss_loc
            diss_glob = diss_glob[np.argsort(-sa[diss_glob])]
            for k_i in diss_glob:
                k = int(k_i)
                u = int(su[k])
                nc = int(cand_cnt_tbl[u])
                if nc == 0:
                    su_new_arr[k] = -1
                    continue
                t_rel = int(st[k]) - s0
                b_st = int(sp_states[k])
                min_c_u = 0.54 if c_self[u] >= 0.30 else 0.48
                bv, bl, ba, bsc = _eval_dissolved_spike_numba(
                    res,
                    T_core,
                    n2_core,
                    ch_nz,
                    tmpl_chs_c,
                    cand_v_tbl[u],
                    cand_lag0_tbl[u],
                    nc,
                    t_rel,
                    b_st,
                    hw_c,
                    4,
                    20.0,
                    0.68,
                    1.48,
                    min_c_u,
                    4.8,
                    0.60,
                )
                if bv < 0:
                    su_new_arr[k] = -1
                    continue
                t_cand = int(min(max(int(st[k]) + int(bl), 40), n_samp - 41))
                # Destination refractory guard (existing + already added)
                tr_v = trains[bv]
                if len(tr_v) > 0:
                    pos = int(np.searchsorted(tr_v, t_cand))
                    if (pos < len(tr_v) and int(tr_v[pos]) - t_cand <= ref_dest_s) or (
                        pos > 0 and t_cand - int(tr_v[pos - 1]) <= ref_dest_s
                    ):
                        su_new_arr[k] = -1
                        continue
                lst_add = added_by_dst[bv]
                if lst_add:
                    pa = bisect_left(lst_add, t_cand)
                    if (pa < len(lst_add) and lst_add[pa] - t_cand <= ref_dest_s) or (
                        pa > 0 and t_cand - lst_add[pa - 1] <= ref_dest_s
                    ):
                        su_new_arr[k] = -1
                        continue
                st_new_arr[k] = t_cand
                su_new_arr[k] = bv
                sa_new_arr[k] = float(ba)
                insort(lst_add, t_cand)
                rescued_by_src[u] += 1
                _subtract_one_spike_numba(res, bank, tmpl_chs_c, t_cand - s0, bv, float(ba), b_st)

    # 5) Self-verifying rollback: if < 15% of a dissolved unit's spikes fit any host, abort its dissolution!
    n_rolled_back = 0
    for u in np.flatnonzero(dissolve):
        u_i = int(u)
        if cnts[u_i] > 0 and (float(rescued_by_src[u_i]) / float(cnts[u_i])) < 0.15:
            dissolve[u_i] = False
            m_u = su == u_i
            st_new_arr[m_u] = st[m_u]
            su_new_arr[m_u] = su[m_u]
            sa_new_arr[m_u] = sa[m_u]
            n_rolled_back += 1

    n_final_diss = int(dissolve.sum())
    if n_final_diss == 0:
        return (
            st,
            su,
            sa,
            templates,
            tmpl_chs,
            unit_chs,
            norms,
            T_bank,
            dict(
                seconds=time.perf_counter() - t0_wall,
                n_dissolved=0,
                n_rescued=0,
                n_dropped=0,
                n_rolled_back=n_rolled_back,
            ),
        )

    # 6) Compact surviving units & sort output spikes
    m_keep_sp = su_new_arr >= 0
    n_diss_sp = int(np.sum(dissolve[su]))
    n_dropped = int(np.sum(~m_keep_sp))
    n_rescued = n_diss_sp - n_dropped

    keep_u = np.flatnonzero(~dissolve)
    o2n = np.full(U, -1, dtype=np.int32)
    o2n[keep_u] = np.arange(len(keep_u), dtype=np.int32)

    st_out = st_new_arr[m_keep_sp]
    su_out = o2n[su_new_arr[m_keep_sp]]
    sa_out = sa_new_arr[m_keep_sp]
    ord_out = np.argsort(st_out, kind="mergesort")
    st_out, su_out, sa_out = st_out[ord_out], su_out[ord_out], sa_out[ord_out]

    tmpls_out = templates[keep_u]
    tchs_out = tmpl_chs[keep_u]
    uchs_out = unit_chs[keep_u]
    norms_out = norms[keep_u]
    bank_out = T_bank[:, keep_u] if T_bank is not None else None

    dt_wall = time.perf_counter() - t0_wall
    info = dict(
        seconds=round(dt_wall, 3),
        n_dissolved=n_final_diss,
        n_rolled_back=n_rolled_back,
        n_diss_spikes=n_diss_sp,
        n_rescued=n_rescued,
        n_dropped=n_dropped,
    )
    if log_fn:
        log_fn(
            f"  [Stage 6e-P0] Parasite Dissolve & Full-Rank Reassign done in {dt_wall:.2f}s | "
            f"dissolved={n_final_diss}/{n_cand_diss} units (rb={n_rolled_back}, U: {U}->{len(keep_u)}) | "
            f"spikes: rescued={n_rescued:,}, dropped_noise={n_dropped:,} ({100.0 * n_rescued / max(n_diss_sp, 1):.1f}% clean)"
        )
    return st_out, su_out, sa_out, tmpls_out, tchs_out, uchs_out, norms_out, bank_out, info
