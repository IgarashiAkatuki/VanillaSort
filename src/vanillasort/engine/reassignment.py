"""Reassign events to competing units after waveform subtraction."""

from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import numpy as np
from numba import njit

from .bank import assign_spike_drift_states
from .progress import track
from .streaming import disk_source, zca_blocks
from .subtraction import compute_peeled_residual_chunk


@njit(cache=True, nogil=True)
def _build_reassign_gram_numba(
    T_bank: np.ndarray,
    T_core: np.ndarray,
    tmpl_chs: np.ndarray,
    ch_to_loc: np.ndarray,
    nbr_ids: np.ndarray,
    nbr_cnt: np.ndarray,
    w_off: int,
    max_lag: int,
) -> np.ndarray:
    """Precompute exact full-probe cross inner products G[b, u, m, lag+max_lag] =
    <T_bank[b, u, w_off+lag : w_off+lag+W_c], T_core[b, v]> across all drift states and lags."""
    B, U, W_c, C_s = T_core.shape
    K = nbr_ids.shape[1]
    n_lags = 2 * max_lag + 1
    G = np.zeros((B, U, K, n_lags), dtype=np.float32)
    for b in range(B):
        for u in range(U):
            cnt = nbr_cnt[u]
            for m in range(cnt):
                v = nbr_ids[u, m]
                for li in range(n_lags):
                    lag = li - max_lag
                    base_u = w_off + lag
                    acc = np.float32(0.0)
                    for j in range(C_s):
                        lu = ch_to_loc[u, tmpl_chs[v, j]]
                        if lu >= 0:
                            for tau in range(W_c):
                                acc += T_bank[b, u, base_u + tau, lu] * T_core[b, v, tau, j]
                    G[b, u, m, li] = acc
    return G


@njit(cache=True, nogil=True)
def _eval_reassign_chunk_numba(
    res: np.ndarray,
    T_core: np.ndarray,
    n2_core: np.ndarray,
    ch_nz: np.ndarray,
    tmpl_chs: np.ndarray,
    nbr_ids: np.ndarray,
    nbr_cnt: np.ndarray,
    G: np.ndarray,
    tk: np.ndarray,
    uk: np.ndarray,
    ak: np.ndarray,
    bk: np.ndarray,
    gk: np.ndarray,
    start_i: int,
    end_i: int,
    hw_c: int,
    max_lag: int,
    lam_amp: float,
    amp_min: float,
    amp_max: float,
    min_gain: float,
    out_best_v: np.ndarray,
    out_best_lag: np.ndarray,
    out_best_a: np.ndarray,
    out_gain: np.ndarray,
    out_ju: np.ndarray,
) -> None:
    """Exact full-rank MAP local competitive reassignment kernel (GIL-free for multi-threading)."""
    W_c = T_core.shape[2]
    C_s = T_core.shape[3]
    n_lags = 2 * max_lag + 1
    lam = np.float32(lam_amp)
    a_lo_v = np.float32(amp_min)
    a_hi_v = np.float32(amp_max)
    a_lo_u = np.float32(0.40)
    a_hi_u = np.float32(2.10)
    g_min = np.float32(min_gain)

    for idx in range(start_i, end_i):
        t0 = tk[idx]
        u = uk[idx]
        a0 = ak[idx]
        b = bk[idx]
        cnt = nbr_cnt[u]
        if cnt <= 1:
            continue
        n2_u = n2_core[b, u]
        if n2_u < 16.0:
            continue

        # 1) Evaluate own template u (slot 0) across micro-lags so +/-1 sample jitter never causes false switches
        best_ju = np.float32(-1e20)
        for li in range(n_lags):
            lag = li - max_lag
            t_start = t0 + lag - hw_c
            rd = np.float32(0.0)
            for j in range(C_s):
                if ch_nz[b, u, j] == 0:
                    continue
                ch = tmpl_chs[u, j]
                for tau in range(W_c):
                    rd += res[t_start + tau, ch] * T_core[b, u, tau, j]
            dot_u = rd + a0 * G[b, u, 0, li]
            au = (dot_u + lam) / (n2_u + lam)
            if au < a_lo_u:
                au = a_lo_u
            elif au > a_hi_u:
                au = a_hi_u
            du_m1 = au - np.float32(1.0)
            ju = np.float32(2.0) * au * dot_u - (au * au) * n2_u - lam * (du_m1 * du_m1)
            if ju > best_ju:
                best_ju = ju

        # 2) Evaluate every spatial neighbor v != u across micro-lags
        best_jv = best_ju
        best_v = -1
        best_lag = 0
        best_av = np.float32(1.0)
        for m in range(1, cnt):
            v = nbr_ids[u, m]
            n2_v = n2_core[b, v]
            if n2_v < 16.0:
                continue
            for li in range(n_lags):
                lag = li - max_lag
                t_start = t0 + lag - hw_c
                rd = np.float32(0.0)
                for j in range(C_s):
                    if ch_nz[b, v, j] == 0:
                        continue
                    ch = tmpl_chs[v, j]
                    for tau in range(W_c):
                        rd += res[t_start + tau, ch] * T_core[b, v, tau, j]
                dot_v = rd + a0 * G[b, u, m, li]
                if dot_v <= 0.0:
                    continue
                av = (dot_v + lam) / (n2_v + lam)
                if av < a_lo_v or av > a_hi_v:
                    continue
                dv_m1 = av - np.float32(1.0)
                jv = np.float32(2.0) * av * dot_v - (av * av) * n2_v - lam * (dv_m1 * dv_m1)
                if jv > best_jv:
                    best_jv = jv
                    best_v = v
                    best_lag = lag
                    best_av = av

        gain = best_jv - best_ju
        if best_v >= 0 and gain >= g_min:
            gi = gk[idx]
            out_best_v[gi] = best_v
            out_best_lag[gi] = best_lag
            out_best_a[gi] = best_av
            out_gain[gi] = gain
            out_ju[gi] = best_ju


@njit(cache=True, nogil=True)
def _patch_res_switches_numba(
    res: np.ndarray,
    bank: np.ndarray,
    tmpl_chs: np.ndarray,
    sw_t_old: np.ndarray,
    sw_u_old: np.ndarray,
    sw_a_old: np.ndarray,
    sw_t_new: np.ndarray,
    sw_v_new: np.ndarray,
    sw_a_new: np.ndarray,
    sw_b: np.ndarray,
) -> None:
    """In-place exact residual patch for Sweep-1 switched spikes before Sweep-2 collision resolution."""
    L = res.shape[0]
    W = bank.shape[2]
    C_s = bank.shape[3]
    hw = W // 2
    for i in range(len(sw_t_old)):
        b = sw_b[i]
        t_o = sw_t_old[i]
        u_o = sw_u_old[i]
        a_o = sw_a_old[i]
        t0 = 0 if t_o - hw < 0 else t_o - hw
        t1 = L if t_o + hw + 1 > L else t_o + hw + 1
        w0 = t0 - (t_o - hw)
        for dt in range(t1 - t0):
            ti = t0 + dt
            wi = w0 + dt
            for j in range(C_s):
                res[ti, tmpl_chs[u_o, j]] += a_o * bank[b, u_o, wi, j]
        t_n = sw_t_new[i]
        v_n = sw_v_new[i]
        a_n = sw_a_new[i]
        t0 = 0 if t_n - hw < 0 else t_n - hw
        t1 = L if t_n + hw + 1 > L else t_n + hw + 1
        w0 = t0 - (t_n - hw)
        for dt in range(t1 - t0):
            ti = t0 + dt
            wi = w0 + dt
            for j in range(C_s):
                res[ti, tmpl_chs[v_n, j]] -= a_n * bank[b, v_n, wi, j]


def peeled_map_reassign_spikes(
    zca,
    coords: np.ndarray,
    fs: float,
    st: np.ndarray,
    su: np.ndarray,
    sa: np.ndarray,
    templates: np.ndarray,
    tmpl_chs: np.ndarray,
    unit_chs: np.ndarray,
    *,
    T_bank: np.ndarray | None = None,
    drift_t_edges: np.ndarray | None = None,
    drift_bin_states: np.ndarray | None = None,
    radius_um: float = 50.0,
    max_nbrs: int = 12,
    lam_amp: float = 20.0,
    amp_min: float = 0.55,
    amp_max: float = 1.65,
    margin_base: float = 3.5,
    margin_rel: float = 0.04,
    margin_ref: float = 1.5,
    max_lag: int = 2,
    chunk_samples: int = 131072,
    log_fn: Callable[[str], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Backend B4: Exact Full-Rank Collision-Peeled Local Competitive MAP Reassignment.

    Reclaims spikes misassigned during 6D-compressed unregularized greedy OMP (especially between
    same-channel neurons with similar waveforms but different amplitudes, where unregularized OMP
    ties while KS4-style Gaussian amplitude prior lam=20 separates them cleanly).
    Uses exact collision-peeled residuals (no dh/dt artifact), full-rank [25, C_s] drift-indexed
    templates, micro-lag alignment {-2..+2}, collision-conflict resolution, and destination
    refractory guards.
    """
    from bisect import bisect_left, insort

    from scipy.spatial.distance import cdist

    from .metrics import refractory_stats

    t0_wall = time.perf_counter()
    N = len(st)
    U = len(templates)
    n_samp, n_ch = int(zca.shape[0]), int(zca.shape[1])
    if N == 0 or U < 2 or n_samp < 256:
        return st, su, sa, dict(seconds=0.0, n_reassigned=0, n_cand=0)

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
    peel_tmpls = bank if use_drift else np.ascontiguousarray(templates, dtype=np.float32)
    peel_states = sp_states if use_drift else None
    d_zeros = np.zeros_like(peel_tmpls, dtype=np.float32)
    dn2_zeros = np.zeros((B, U) if use_drift else (U,), dtype=np.float32)

    w_off = max(max_lag, (W_t - 25) // 2)
    W_c = min(25, W_t - 2 * max_lag)
    hw_c = W_c // 2
    T_core = np.ascontiguousarray(bank[:, :, w_off : w_off + W_c, :], dtype=np.float32)
    n2_core = np.sum(T_core.astype(np.float64) ** 2, axis=(2, 3)).astype(np.float32)
    ch_en = np.sum(T_core.astype(np.float64) ** 2, axis=2)
    ch_nz = np.ascontiguousarray((ch_en > 1e-4).astype(np.uint8))

    # Build spatial neighbor table (slot 0 = self, slots 1..K-1 = rivals within radius_um sharing >=1 ch)
    ch_to_loc = np.full((U, n_ch), -1, dtype=np.int16)
    for u in range(U):
        ch_to_loc[u, tmpl_chs[u]] = np.arange(C_s, dtype=np.int16)
    u_pchs = np.asarray(unit_chs, dtype=np.int32)
    dmat_u = cdist(coords[u_pchs], coords[u_pchs])
    K = 1 + int(max_nbrs)
    nbr_ids = np.full((U, K), -1, dtype=np.int32)
    nbr_cnt = np.ones(U, dtype=np.int32)
    for u in range(U):
        nbr_ids[u, 0] = u
        vs = np.flatnonzero((dmat_u[u] <= float(radius_um)) & (np.arange(U) != u))
        if len(vs) > 0:
            vs = vs[np.argsort(dmat_u[u, vs])]
            c_u = tmpl_chs[u]
            cnt_u = 1
            for v in vs:
                if np.any(ch_to_loc[int(v), c_u] >= 0):
                    nbr_ids[u, cnt_u] = int(v)
                    cnt_u += 1
                    if cnt_u >= K:
                        break
            nbr_cnt[u] = cnt_u

    if int(np.max(nbr_cnt)) <= 1:
        return st, su, sa, dict(seconds=time.perf_counter() - t0_wall, n_reassigned=0, n_cand=0)

    # Precompute exact full-probe cross inner products G[B, U, K, 2*max_lag+1]
    G = _build_reassign_gram_numba(
        bank,
        T_core,
        np.ascontiguousarray(tmpl_chs, dtype=np.int32),
        ch_to_loc,
        nbr_ids,
        nbr_cnt,
        int(w_off),
        int(max_lag),
    )

    # Baseline per-unit trains, refractory contamination, and own-unit refractory violations
    dur_s = float(n_samp) / float(fs)
    ref_viol_s = int(round(1.5e-3 * fs))
    ref_dest_s = int(round(1.2e-3 * fs))
    ord_u = np.argsort(su, kind="mergesort")
    us = su[ord_u]
    uu, si_u, ci_u = np.unique(us, return_index=True, return_counts=True)
    trains = [np.empty(0, dtype=np.int64) for _ in range(U)]
    c0 = np.zeros(U, dtype=np.float32)
    rf0 = np.zeros(U, dtype=np.float32)
    is_ref_viol = np.zeros(N, dtype=bool)
    for u_val, s_i, c_i in zip(uu, si_u, ci_u):
        u_i = int(u_val)
        sl = ord_u[int(s_i) : int(s_i + c_i)]
        sl = sl[np.argsort(st[sl], kind="mergesort")]
        tu = st[sl]
        trains[u_i] = tu
        if c_i >= 2:
            nr_u, ct_u, _ = refractory_stats(tu, fs, dur_s)
            c0[u_i] = float(ct_u)
            rf0[u_i] = float(nr_u) / float(c_i)
            dt_u = np.diff(tu)
            bad = (dt_u > 5) & (dt_u <= ref_viol_s)
            if np.any(bad):
                is_ref_viol[sl[:-1]] |= bad
                is_ref_viol[sl[1:]] |= bad

    # Chunked exact residual + parallel GIL-free Numba MAP evaluation
    out_best_v = np.full(N, -1, dtype=np.int32)
    out_best_lag = np.zeros(N, dtype=np.int32)
    out_best_a = np.ones(N, dtype=np.float32)
    out_gain = np.zeros(N, dtype=np.float32)
    out_ju = np.zeros(N, dtype=np.float32)
    has_nbr = nbr_cnt > 1
    tmpl_chs_c = np.ascontiguousarray(tmpl_chs, dtype=np.int32)
    n_w = max(1, min(12, max(1, (os.cpu_count() or 4) - 2)))
    min_guard = hw_c + max_lag + 2
    pad = 40

    chunks = []
    for s in range(0, n_samp, int(chunk_samples)):
        e = min(n_samp, s + int(chunk_samples))
        lo_k = int(np.searchsorted(st, s, side="left"))
        hi_k = int(np.searchsorted(st, e, side="left"))
        if hi_k > lo_k and np.any(has_nbr[su[lo_k:hi_k]]):
            chunks.append((max(0, s - pad), min(n_samp, e + pad), lo_k, hi_k))

    def _fetch_res(s0_: int, e0_: int) -> np.ndarray:
        return compute_peeled_residual_chunk(
            zca,
            s0_,
            e0_,
            st,
            su,
            sa,
            peel_tmpls,
            tmpl_chs_c,
            d_zeros,
            dn2_zeros,
            spike_states=peel_states,
            raw_f16=next(raw_blocks) if stream_res else None,
        )

    st_out = st.copy()
    su_out = su.copy()
    sa_out = sa.copy()
    added_by_u: list[list[int]] = [[] for _ in range(U)]
    touched_by_u: list[list[int]] = [[] for _ in range(U)]
    n_re = 0
    n_re_s2 = 0
    n_cand_tot = 0

    def _accept_chunk_candidates(cand_idxs: np.ndarray, is_s2: bool) -> tuple[list[int], list[int]]:
        """Greedy descending-gain acceptance within a chunk; returns (accepted_k, collision_blocked_k)."""
        nonlocal n_re, n_re_s2
        if len(cand_idxs) == 0:
            return [], []
        u_c = su[cand_idxs]
        v_c = out_best_v[cand_idxs]
        g_c = out_gain[cand_idxs]
        ju_c = np.maximum(out_ju[cand_idxs], 0.0)
        req_c = np.where(
            is_ref_viol[cand_idxs], float(margin_ref), np.maximum(float(margin_base), float(margin_rel) * ju_c)
        )
        dirty_dst = (c0[v_c] > 0.35) & (rf0[v_c] > 0.025) & (c0[u_c] < 0.12)
        if np.any(dirty_dst):
            req_c = np.where(dirty_dst, np.maximum(req_c, np.maximum(8.0, 0.08 * ju_c)), req_c)
        cand = cand_idxs[g_c >= req_c]
        if len(cand) == 0:
            return [], []
        cand = cand[np.argsort(-out_gain[cand])]
        acc_k: list[int] = []
        blk_k: list[int] = []
        s2_touched: list[list[int]] | None = [[] for _ in range(U)] if is_s2 else None
        for k_i in cand:
            k = int(k_i)
            u = int(su[k])
            v = int(out_best_v[k])
            t_old = int(st[k])
            t_new = int(min(max(t_old + int(out_best_lag[k]), 40), n_samp - 41))

            # Destination refractory guard against existing AND newly reassigned spikes of v
            tr_v = trains[v]
            if len(tr_v) > 0:
                pos = int(np.searchsorted(tr_v, t_new))
                if (pos < len(tr_v) and int(tr_v[pos]) - t_new <= ref_dest_s) or (
                    pos > 0 and t_new - int(tr_v[pos - 1]) <= ref_dest_s
                ):
                    continue
            lst_add = added_by_u[v]
            if lst_add:
                p_ad = bisect_left(lst_add, t_new)
                if (p_ad < len(lst_add) and lst_add[p_ad] - t_new <= ref_dest_s) or (
                    p_ad > 0 and t_new - lst_add[p_ad - 1] <= ref_dest_s
                ):
                    continue

            # Collision lock within the current sweep
            chk_tbl = s2_touched if is_s2 else touched_by_u
            conflict = False
            for m_nb in range(int(nbr_cnt[u])):
                lst_sw = chk_tbl[int(nbr_ids[u, m_nb])]
                if lst_sw:
                    p_sw = bisect_left(lst_sw, t_old)
                    if (p_sw < len(lst_sw) and lst_sw[p_sw] - t_old <= 25) or (
                        p_sw > 0 and t_old - lst_sw[p_sw - 1] <= 25
                    ):
                        conflict = True
                        break
            if conflict:
                if not is_s2:
                    blk_k.append(k)
                continue

            st_out[k] = t_new
            su_out[k] = v
            sa_out[k] = float(out_best_a[k])
            insort(lst_add, t_new)
            insort(chk_tbl[u], t_old)
            insort(chk_tbl[v], t_new)
            if is_s2:
                insort(touched_by_u[u], t_old)
                insort(touched_by_u[v], t_new)
                n_re_s2 += 1
            n_re += 1
            acc_k.append(k)
        return acc_k, blk_k

    stream_res = disk_source(zca) is not None
    res_ranges = (c[:2] for c in chunks) if stream_res else ()
    with zca_blocks(zca, res_ranges, "map_reassign") as raw_blocks, ThreadPoolExecutor(max_workers=1) as pf_pool:
        fut = pf_pool.submit(_fetch_res, chunks[0][0], chunks[0][1]) if chunks else None
        for ci, (s0, e0, lo_k, hi_k) in enumerate(track(log_fn, chunks, "MAP blocks", 0.12)):
            res = fut.result()
            if ci + 1 < len(chunks):
                fut = pf_pool.submit(_fetch_res, chunks[ci + 1][0], chunks[ci + 1][1])
            tk = (st[lo_k:hi_k] - s0).astype(np.int64)
            uk = su[lo_k:hi_k]
            ok = has_nbr[uk] & (tk >= min_guard) & (tk < len(res) - min_guard)
            idx_ok = np.flatnonzero(ok)
            n_ok = len(idx_ok)
            if n_ok == 0:
                continue
            tv = np.ascontiguousarray(tk[idx_ok], dtype=np.int64)
            uv = np.ascontiguousarray(uk[idx_ok], dtype=np.int32)
            av = np.ascontiguousarray(sa[lo_k:hi_k][idx_ok], dtype=np.float32)
            bv = np.ascontiguousarray(sp_states[lo_k:hi_k][idx_ok], dtype=np.int32)
            gv = np.ascontiguousarray(lo_k + idx_ok, dtype=np.int64)

            if n_w > 1 and n_ok >= 1024:
                bounds = np.linspace(0, n_ok, min(n_w, n_ok // 256) + 1, dtype=np.int64)

                def _run_slice(ab: tuple[int, int]) -> None:
                    a_, b_ = ab
                    _eval_reassign_chunk_numba(
                        res,
                        T_core,
                        n2_core,
                        ch_nz,
                        tmpl_chs_c,
                        nbr_ids,
                        nbr_cnt,
                        G,
                        tv,
                        uv,
                        av,
                        bv,
                        gv,
                        a_,
                        b_,
                        hw_c,
                        int(max_lag),
                        float(lam_amp),
                        float(amp_min),
                        float(amp_max),
                        float(margin_ref),
                        out_best_v,
                        out_best_lag,
                        out_best_a,
                        out_gain,
                        out_ju,
                    )

                _run_slice((int(bounds[0]), int(bounds[1])))
                rem = [
                    (int(bounds[j]), int(bounds[j + 1])) for j in range(1, len(bounds) - 1) if bounds[j + 1] > bounds[j]
                ]
                if rem:
                    with ThreadPoolExecutor(max_workers=min(n_w, len(rem))) as w_pool:
                        list(w_pool.map(_run_slice, rem))
            else:
                _eval_reassign_chunk_numba(
                    res,
                    T_core,
                    n2_core,
                    ch_nz,
                    tmpl_chs_c,
                    nbr_ids,
                    nbr_cnt,
                    G,
                    tv,
                    uv,
                    av,
                    bv,
                    gv,
                    0,
                    n_ok,
                    hw_c,
                    int(max_lag),
                    float(lam_amp),
                    float(amp_min),
                    float(amp_max),
                    float(margin_ref),
                    out_best_v,
                    out_best_lag,
                    out_best_a,
                    out_gain,
                    out_ju,
                )

            cand_ch = lo_k + np.flatnonzero(out_best_v[lo_k:hi_k] >= 0)
            n_cand_tot += len(cand_ch)
            acc_ch, blk_ch = _accept_chunk_candidates(cand_ch, is_s2=False)

            # In-chunk Sweep 2: patch res in-place for Sweep-1 switches and resolve collision-blocked spikes (~0.05ms!)
            if acc_ch and blk_ch:
                acc_arr = np.asarray(acc_ch, dtype=np.int64)
                _patch_res_switches_numba(
                    res,
                    bank,
                    tmpl_chs_c,
                    np.ascontiguousarray(st[acc_arr] - s0, dtype=np.int64),
                    np.ascontiguousarray(su[acc_arr], dtype=np.int32),
                    np.ascontiguousarray(sa[acc_arr], dtype=np.float32),
                    np.ascontiguousarray(st_out[acc_arr] - s0, dtype=np.int64),
                    np.ascontiguousarray(su_out[acc_arr], dtype=np.int32),
                    np.ascontiguousarray(sa_out[acc_arr], dtype=np.float32),
                    np.ascontiguousarray(sp_states[acc_arr], dtype=np.int32),
                )
                blk_arr = np.asarray(blk_ch, dtype=np.int64)
                out_best_v[blk_arr] = -1
                _eval_reassign_chunk_numba(
                    res,
                    T_core,
                    n2_core,
                    ch_nz,
                    tmpl_chs_c,
                    nbr_ids,
                    nbr_cnt,
                    G,
                    np.ascontiguousarray(st[blk_arr] - s0, dtype=np.int64),
                    np.ascontiguousarray(su[blk_arr], dtype=np.int32),
                    np.ascontiguousarray(sa[blk_arr], dtype=np.float32),
                    np.ascontiguousarray(sp_states[blk_arr], dtype=np.int32),
                    blk_arr,
                    0,
                    len(blk_arr),
                    hw_c,
                    int(max_lag),
                    float(lam_amp),
                    float(amp_min),
                    float(amp_max),
                    float(margin_ref),
                    out_best_v,
                    out_best_lag,
                    out_best_a,
                    out_gain,
                    out_ju,
                )
                cand_s2 = blk_arr[out_best_v[blk_arr] >= 0]
                if len(cand_s2) > 0:
                    _accept_chunk_candidates(cand_s2, is_s2=True)

    if n_re > 0:
        ord_out = np.argsort(st_out, kind="mergesort")
        st_out, su_out, sa_out = st_out[ord_out], su_out[ord_out], sa_out[ord_out]

    dt_wall = time.perf_counter() - t0_wall
    info = dict(seconds=dt_wall, n_reassigned=n_re, n_reassigned_s2=n_re_s2, n_cand=int(n_cand_tot))
    if log_fn:
        log_fn(
            f"  [Stage 6e] KS4 Peeled Full-Rank MAP Reassign (lam={lam_amp:.0f}) done in {dt_wall:.2f}s | "
            f"reassigned={n_re:,}/{N:,} (+{n_re_s2:,} s2, {100.0 * n_re / max(N, 1):.2f}%, cand={n_cand_tot:,})"
        )
    return st_out, su_out, sa_out, info
