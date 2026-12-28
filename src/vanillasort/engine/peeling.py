"""Extract collision-corrected snippets for template estimation."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit

from .buffers import extract_windows_sequential
from .streaming import disk_source
from .subtraction import _PEEL_POOL_W, _get_peel_pool


@njit(cache=True, nogil=True)
def _peel_chunk_batch_numba(
    chunk_f32: np.ndarray | None,
    s0: int,
    times: np.ndarray,
    units: np.ndarray,
    amps: np.ndarray,
    T4: np.ndarray,
    tmpl_chs: np.ndarray,
    ch_luts: np.ndarray,
    ov_mat: np.ndarray,
    use_ov: bool,
    ev_idxs: np.ndarray,
    ev_units: np.ndarray,
    ev_states: np.ndarray,
    ev_out_idx: np.ndarray,
    out_waves: np.ndarray,
) -> None:
    """Time-chunked GIL-free Numba peeled-waveform extractor (CompactF16-safe & zero random page faults)."""
    n_ev = len(ev_idxs)
    B_peel = T4.shape[0]
    W = T4.shape[2]
    C_s = T4.shape[3]
    hw = W // 2
    n_tot = len(times)
    chunk_len = chunk_f32.shape[0] if chunk_f32 is not None else 0
    ov_u = ov_mat.shape[0]
    ov_v = ov_mat.shape[1]
    for k in range(n_ev):
        idx = ev_idxs[k]
        u_target = ev_units[k]
        b_st = ev_states[k]
        if b_st < 0 or b_st >= B_peel:
            b_st = 0
        out_m = ev_out_idx[k]
        t0 = times[idx]
        rel_base = t0 - hw - s0
        chs = tmpl_chs[u_target]
        if chunk_f32 is not None:
            for dt in range(W):
                ti = rel_base + dt
                if 0 <= ti < chunk_len:
                    for j in range(C_s):
                        out_waves[out_m, dt, j] = chunk_f32[ti, chs[j]]
                else:
                    for j in range(C_s):
                        out_waves[out_m, dt, j] = 0.0
        # Binary search for colliding neighbors in [t0 - 2*hw, t0 + 2*hw]
        t_lo = t0 - 2 * hw
        t_hi = t0 + 2 * hw
        lo = 0
        hi = n_tot
        while lo < hi:
            mid = (lo + hi) >> 1
            if times[mid] < t_lo:
                lo = mid + 1
            else:
                hi = mid
        j = lo
        while j < n_tot and times[j] <= t_hi:
            if j != idx:
                uj = units[j]
                if use_ov and u_target < ov_u and uj < ov_v and ov_mat[u_target, uj] == 0:
                    j += 1
                    continue
                tj = times[j]
                aj = amps[j]
                delta = tj - t0
                dst0 = 0 if delta < 0 else delta
                dst1 = W if W + delta > W else W + delta
                src0 = -delta if delta < 0 else 0
                if dst1 > dst0:
                    for c_k in range(C_s):
                        ch_v = tmpl_chs[uj, c_k]
                        loc_c = ch_luts[u_target, ch_v]
                        if loc_c >= 0:
                            for d_i in range(dst1 - dst0):
                                out_waves[out_m, dst0 + d_i, loc_c] -= aj * T4[b_st, uj, src0 + d_i, c_k]
            j += 1


def _build_channel_overlap_u8(dst_luts: np.ndarray, tmpl_chs: np.ndarray) -> tuple[np.ndarray, bool]:
    """Fast O(U^2 C) BLAS channel-overlap table so colliding spikes on distant channels skip in O(1)."""
    U_d, n_ch = int(dst_luts.shape[0]), int(dst_luts.shape[1])
    U_s = int(tmpl_chs.shape[0])
    if U_d == 0 or U_s == 0 or U_d > 4096 or U_s > 4096:
        return np.ones((1, 1), dtype=np.uint8), False
    dst_m = np.ascontiguousarray(dst_luts >= 0, dtype=np.float32)
    src_m = np.zeros((U_s, n_ch), dtype=np.float32)
    src_m[np.arange(U_s, dtype=np.int32)[:, None], tmpl_chs] = 1.0
    ov = np.ascontiguousarray((dst_m @ src_m.T) > 0.5, dtype=np.uint8)
    return ov, True


def _wave_budget(default, bytes_per_wave, *, reserve=0):
    """Bound temporary storage even if the operating system reports a large page cache."""
    try:
        import psutil

        free = int(psutil.virtual_memory().available)
    except (ImportError, OSError, AttributeError):
        return default
    budget = min(8 << 30, max(0, free - reserve) * 2 // 5)
    return max(default, budget // bytes_per_wave)


def _pack_reestimate_jobs(zca, times, units, channels, jobs, batch_size, width):
    """Gather before splitting the CPU fits into separate batches.

    Retain only the original FP16 samples. Never round a peeled residual to
    FP16. Indices remain in job order, including simultaneous spike times.
    """
    if disk_source(zca) is None:
        return None
    n = sum(len(x) for x in jobs)
    if n <= batch_size:
        return None
    per_wave = width * channels.shape[1] * 2
    # Reserve room for one FP32 fit batch and gather indices. Fall back to the
    # normal batches if holding all the raw windows would exceed the budget.
    if n > _wave_budget(batch_size, per_wave + 8 * channels.shape[1] + 48, reserve=2 * batch_size * per_wave):
        return None
    idx = np.concatenate(jobs)
    ts = times[idx]
    hw = width // 2
    if ts.min() < hw or ts.max() + hw >= len(zca):
        return None
    return extract_windows_sequential(
        zca,
        ts,
        channels.astype(np.int64, copy=False)[units[idx]],
        np.arange(width) - hw,
        out_dtype=np.float16,
        io_label="packed_reestimate",
    )


def _peel_local_windows(
    zca,
    times,
    units,
    amps,
    bank,
    channels,
    luts,
    idx,
    ev_units,
    states,
    *,
    chunk_samples,
    sub_chs=None,
    offset=0,
    width=41,
    packed=None,
):
    """Read only the local samples and run the original FP32 collision loops."""
    ts = times[idx]
    hw = bank.shape[2] // 2
    if len(ts) == 0 or ts.min() < hw or ts.max() + hw >= len(zca):
        # The dense kernel implements zero padding at the recording boundaries.
        return None
    if packed is None:
        table = channels if sub_chs is None else sub_chs
        out = extract_windows_sequential(
            zca,
            ts,
            table.astype(np.int64, copy=False)[ev_units],
            np.arange(width) + offset - hw,
            chunk_samples=chunk_samples,
            out_dtype=np.float32,
            io_label="reestimate" if sub_chs is None else "resplit",
        )
    else:
        out = packed.astype(np.float32)
    ov_mat, use_ov = _build_channel_overlap_u8(luts, channels)
    pool = _get_peel_pool()
    n = len(idx)
    order = np.arange(n, dtype=np.int64)

    def subtract(pair):
        lo, hi = pair
        args = (idx[lo:hi], ev_units[lo:hi], states[lo:hi], order[lo:hi], out)
        if sub_chs is None:
            _peel_chunk_batch_numba(None, 0, times, units, amps, bank, channels, luts, ov_mat, use_ov, *args)
        else:
            _peel_chunk_subcols_numba(
                None, 0, times, units, amps, bank, channels, sub_chs, luts, ov_mat, use_ov, offset, *args
            )

    if pool is not None and n > 4096:
        # Distinct output rows, identical neighbor order within each row.
        step = max(2048, n // (_PEEL_POOL_W * 4))
        list(pool.map(subtract, ((i, min(n, i + step)) for i in range(0, n, step))))
    else:
        subtract((0, n))
    return out


def _extract_peeled_waves_sequential(
    zca,
    times: np.ndarray,
    units: np.ndarray,
    amps: np.ndarray,
    T4: np.ndarray,
    tmpl_chs: np.ndarray,
    ch_luts: np.ndarray,
    ev_idxs: np.ndarray,
    ev_units: np.ndarray,
    ev_states: np.ndarray,
    *,
    chunk_samples: int = 131072,
    packed: np.ndarray | None = None,
) -> np.ndarray:
    """Single linear time-sequential pass extracting peeled waveforms for an arbitrary batch of spikes."""
    from .buffers import CompactF16Array

    M = len(ev_idxs)
    W = int(T4.shape[2])
    C_s = int(T4.shape[3])
    if disk_source(zca) is not None:
        local = _peel_local_windows(
            zca,
            times,
            units,
            amps,
            T4,
            tmpl_chs,
            ch_luts,
            ev_idxs,
            ev_units,
            ev_states,
            chunk_samples=chunk_samples,
            width=W,
            packed=packed,
        )
        if local is not None:
            return local
    out = np.empty((M, W, C_s), dtype=np.float32)
    if M == 0:
        return out
    hw = W // 2
    n_samp, n_ch = int(zca.shape[0]), int(zca.shape[1])
    ev_t = times[ev_idxs]
    ord_t = np.argsort(ev_t, kind="mergesort")
    t_s = ev_t[ord_t]
    idx_s = np.ascontiguousarray(ev_idxs[ord_t], dtype=np.int64)
    u_s = np.ascontiguousarray(ev_units[ord_t], dtype=np.int32)
    st_s = np.ascontiguousarray(ev_states[ord_t], dtype=np.int32)
    out_s = np.ascontiguousarray(ord_t, dtype=np.int64)
    ov_mat, use_ov = _build_channel_overlap_u8(ch_luts, tmpl_chs)

    chunks_spec: list[tuple[int, int, int, int]] = []
    pos = 0
    max_L = 0
    while pos < M:
        blk_s = int(t_s[pos])
        blk_e = min(n_samp, blk_s + int(chunk_samples))
        end = int(np.searchsorted(t_s, blk_e, side="left"))
        if end <= pos:
            end = pos + 1
        s0 = max(0, int(t_s[pos]) - hw)
        e0 = min(n_samp, int(t_s[end - 1]) + hw + 1)
        chunks_spec.append((s0, e0, pos, end))
        if e0 - s0 > max_L:
            max_L = e0 - s0
        pos = end

    pool = _get_peel_pool()
    is_f16_z = isinstance(zca, CompactF16Array)
    chunk_buf = np.empty((max_L, n_ch), dtype=np.float32)

    def _read_raw(s0_: int, e0_: int) -> np.ndarray:
        if is_f16_z:
            return np.ascontiguousarray(zca._data[s0_:e0_])
        return np.ascontiguousarray(zca[s0_:e0_], dtype=np.float32)

    jit_warm = False
    pf_pool = ThreadPoolExecutor(max_workers=1) if len(chunks_spec) > 1 else None
    try:
        fut = pf_pool.submit(_read_raw, chunks_spec[0][0], chunks_spec[0][1]) if pf_pool is not None else None
        for ci, (s0, e0, p0, p1) in enumerate(chunks_spec):
            raw_sl = fut.result() if pf_pool is not None else _read_raw(s0, e0)
            if pf_pool is not None and ci + 1 < len(chunks_spec):
                fut = pf_pool.submit(_read_raw, chunks_spec[ci + 1][0], chunks_spec[ci + 1][1])
            L_c = e0 - s0
            if raw_sl.dtype == np.float32:
                chunk_f32 = raw_sl
            elif pool is not None and L_c >= 16384:
                chunk_f32 = chunk_buf[:L_c]
                c_ed = np.linspace(0, L_c, _PEEL_POOL_W + 1, dtype=np.int64)

                def _conv_sl(ab: tuple[int, int]) -> None:
                    a_, b_ = ab
                    chunk_f32[a_:b_] = raw_sl[a_:b_]

                list(pool.map(_conv_sl, [(int(c_ed[k]), int(c_ed[k + 1])) for k in range(_PEEL_POOL_W)]))
            else:
                chunk_f32 = chunk_buf[:L_c]
                chunk_f32[:] = raw_sl
            raw_sl = None

            n_blk = p1 - p0
            if pool is not None and n_blk >= 1024:
                bounds = np.linspace(p0, p1, min(_PEEL_POOL_W * 2, max(2, n_blk // 256)) + 1, dtype=np.int64)

                def _peel_sub(se_pair: tuple[int, int]) -> None:
                    a_, b_ = se_pair
                    _peel_chunk_batch_numba(
                        chunk_f32,
                        s0,
                        times,
                        units,
                        amps,
                        T4,
                        tmpl_chs,
                        ch_luts,
                        ov_mat,
                        use_ov,
                        idx_s[a_:b_],
                        u_s[a_:b_],
                        st_s[a_:b_],
                        out_s[a_:b_],
                        out,
                    )

                pairs = [
                    (int(bounds[k]), int(bounds[k + 1])) for k in range(len(bounds) - 1) if bounds[k + 1] > bounds[k]
                ]
                if not jit_warm and pairs:
                    _peel_sub(pairs[0])
                    jit_warm = True
                    pairs = pairs[1:]
                if pairs:
                    list(pool.map(_peel_sub, pairs))
            else:
                _peel_chunk_batch_numba(
                    chunk_f32,
                    s0,
                    times,
                    units,
                    amps,
                    T4,
                    tmpl_chs,
                    ch_luts,
                    ov_mat,
                    use_ov,
                    idx_s[p0:p1],
                    u_s[p0:p1],
                    st_s[p0:p1],
                    out_s[p0:p1],
                    out,
                )
                jit_warm = True
    finally:
        if pf_pool is not None:
            pf_pool.shutdown(wait=True)
    return out


@njit(cache=True, nogil=True)
def _peel_chunk_subcols_numba(
    chunk_f32: np.ndarray | None,
    s0: int,
    times: np.ndarray,
    units: np.ndarray,
    amps: np.ndarray,
    T4: np.ndarray,
    tmpl_chs: np.ndarray,
    sub_chs: np.ndarray,
    sub_luts: np.ndarray,
    ov_mat: np.ndarray,
    use_ov: bool,
    w_off: int,
    ev_idxs: np.ndarray,
    ev_units: np.ndarray,
    ev_states: np.ndarray,
    ev_out_idx: np.ndarray,
    out_waves: np.ndarray,
) -> None:
    """Bit-exact time-chunked Numba peeled extractor restricted to [w_off : w_off + W_sub] x K_sub channels.
    Uses 5x less RAM than full [41, 24] extraction so 1.8M spikes fit in a single sequential mmap pass!"""
    n_ev = len(ev_idxs)
    B_peel = T4.shape[0]
    W = T4.shape[2]
    C_s = T4.shape[3]
    hw = W // 2
    W_sub = out_waves.shape[1]
    K_sub = out_waves.shape[2]
    w_end = w_off + W_sub
    n_tot = len(times)
    chunk_len = chunk_f32.shape[0] if chunk_f32 is not None else 0
    ov_u = ov_mat.shape[0]
    ov_v = ov_mat.shape[1]
    for k in range(n_ev):
        idx = ev_idxs[k]
        u_target = ev_units[k]
        b_st = ev_states[k]
        if b_st < 0 or b_st >= B_peel:
            b_st = 0
        out_m = ev_out_idx[k]
        t0 = times[idx]
        rel_base = t0 - hw - s0
        schs = sub_chs[u_target]
        if chunk_f32 is not None:
            for dt_o in range(W_sub):
                ti = rel_base + w_off + dt_o
                if 0 <= ti < chunk_len:
                    for j in range(K_sub):
                        out_waves[out_m, dt_o, j] = chunk_f32[ti, schs[j]]
                else:
                    for j in range(K_sub):
                        out_waves[out_m, dt_o, j] = 0.0
        t_lo = t0 - 2 * hw
        t_hi = t0 + 2 * hw
        lo = 0
        hi = n_tot
        while lo < hi:
            mid = (lo + hi) >> 1
            if times[mid] < t_lo:
                lo = mid + 1
            else:
                hi = mid
        j = lo
        while j < n_tot and times[j] <= t_hi:
            if j != idx:
                uj = units[j]
                if use_ov and u_target < ov_u and uj < ov_v and ov_mat[u_target, uj] == 0:
                    j += 1
                    continue
                tj = times[j]
                aj = amps[j]
                delta = tj - t0
                dst0 = 0 if delta < 0 else delta
                dst1 = W if W + delta > W else W + delta
                # Restrict to [w_off, w_end)
                a0 = w_off if w_off > dst0 else dst0
                a1 = w_end if w_end < dst1 else dst1
                if a1 > a0:
                    for c_k in range(C_s):
                        ch_v = tmpl_chs[uj, c_k]
                        loc_c = sub_luts[u_target, ch_v]
                        if loc_c >= 0:
                            for dt_f in range(a0, a1):
                                out_waves[out_m, dt_f - w_off, loc_c] -= aj * T4[b_st, uj, dt_f - delta, c_k]
            j += 1


def _extract_peeled_subcols_sequential(
    zca,
    times: np.ndarray,
    units: np.ndarray,
    amps: np.ndarray,
    T4: np.ndarray,
    tmpl_chs: np.ndarray,
    sub_chs: np.ndarray,
    sub_luts: np.ndarray,
    ev_idxs: np.ndarray,
    ev_units: np.ndarray,
    ev_states: np.ndarray,
    *,
    w_off: int = 8,
    w_len: int = 25,
    chunk_samples: int = 131072,
) -> np.ndarray:
    """Single linear sequential pass extracting bit-exact peeled [M, w_len, K_sub] waveforms."""
    from .buffers import CompactF16Array

    M = len(ev_idxs)
    K_sub = int(sub_chs.shape[1])
    if disk_source(zca) is not None:
        local = _peel_local_windows(
            zca,
            times,
            units,
            amps,
            T4,
            tmpl_chs,
            sub_luts,
            ev_idxs,
            ev_units,
            ev_states,
            chunk_samples=chunk_samples,
            sub_chs=sub_chs,
            offset=w_off,
            width=w_len,
        )
        if local is not None:
            return local
    out = np.empty((M, int(w_len), K_sub), dtype=np.float32)
    if M == 0:
        return out
    W = int(T4.shape[2])
    hw = W // 2
    n_samp, n_ch = int(zca.shape[0]), int(zca.shape[1])
    ev_t = times[ev_idxs]
    ord_t = np.argsort(ev_t, kind="mergesort")
    t_s = ev_t[ord_t]
    idx_s = np.ascontiguousarray(ev_idxs[ord_t], dtype=np.int64)
    u_s = np.ascontiguousarray(ev_units[ord_t], dtype=np.int32)
    st_s = np.ascontiguousarray(ev_states[ord_t], dtype=np.int32)
    out_s = np.ascontiguousarray(ord_t, dtype=np.int64)
    ov_mat, use_ov = _build_channel_overlap_u8(sub_luts, tmpl_chs)

    chunks_spec: list[tuple[int, int, int, int]] = []
    pos = 0
    max_L = 0
    while pos < M:
        blk_s = int(t_s[pos])
        blk_e = min(n_samp, blk_s + int(chunk_samples))
        end = int(np.searchsorted(t_s, blk_e, side="left"))
        if end <= pos:
            end = pos + 1
        s0 = max(0, int(t_s[pos]) - hw)
        e0 = min(n_samp, int(t_s[end - 1]) + hw + 1)
        chunks_spec.append((s0, e0, pos, end))
        if e0 - s0 > max_L:
            max_L = e0 - s0
        pos = end

    pool = _get_peel_pool()
    is_f16_z = isinstance(zca, CompactF16Array)
    chunk_buf = np.empty((max_L, n_ch), dtype=np.float32)

    def _read_raw(s0_: int, e0_: int) -> np.ndarray:
        if is_f16_z:
            return np.ascontiguousarray(zca._data[s0_:e0_])
        return np.ascontiguousarray(zca[s0_:e0_], dtype=np.float32)

    jit_warm = False
    pf_pool = ThreadPoolExecutor(max_workers=1) if len(chunks_spec) > 1 else None
    try:
        fut = pf_pool.submit(_read_raw, chunks_spec[0][0], chunks_spec[0][1]) if pf_pool is not None else None
        for ci, (s0, e0, p0, p1) in enumerate(chunks_spec):
            raw_sl = fut.result() if pf_pool is not None else _read_raw(s0, e0)
            if pf_pool is not None and ci + 1 < len(chunks_spec):
                fut = pf_pool.submit(_read_raw, chunks_spec[ci + 1][0], chunks_spec[ci + 1][1])
            L_c = e0 - s0
            if raw_sl.dtype == np.float32:
                chunk_f32 = raw_sl
            elif pool is not None and L_c >= 16384:
                chunk_f32 = chunk_buf[:L_c]
                c_ed = np.linspace(0, L_c, _PEEL_POOL_W + 1, dtype=np.int64)

                def _conv_sl(ab: tuple[int, int]) -> None:
                    a_, b_ = ab
                    chunk_f32[a_:b_] = raw_sl[a_:b_]

                list(pool.map(_conv_sl, [(int(c_ed[k]), int(c_ed[k + 1])) for k in range(_PEEL_POOL_W)]))
            else:
                chunk_f32 = chunk_buf[:L_c]
                chunk_f32[:] = raw_sl
            raw_sl = None

            n_blk = p1 - p0
            if pool is not None and n_blk >= 1024:
                bounds = np.linspace(p0, p1, min(_PEEL_POOL_W * 2, max(2, n_blk // 256)) + 1, dtype=np.int64)

                def _peel_sub(se_pair: tuple[int, int]) -> None:
                    a_, b_ = se_pair
                    _peel_chunk_subcols_numba(
                        chunk_f32,
                        s0,
                        times,
                        units,
                        amps,
                        T4,
                        tmpl_chs,
                        sub_chs,
                        sub_luts,
                        ov_mat,
                        use_ov,
                        int(w_off),
                        idx_s[a_:b_],
                        u_s[a_:b_],
                        st_s[a_:b_],
                        out_s[a_:b_],
                        out,
                    )

                pairs = [
                    (int(bounds[k]), int(bounds[k + 1])) for k in range(len(bounds) - 1) if bounds[k + 1] > bounds[k]
                ]
                if not jit_warm and pairs:
                    _peel_sub(pairs[0])
                    jit_warm = True
                    pairs = pairs[1:]
                if pairs:
                    list(pool.map(_peel_sub, pairs))
            else:
                _peel_chunk_subcols_numba(
                    chunk_f32,
                    s0,
                    times,
                    units,
                    amps,
                    T4,
                    tmpl_chs,
                    sub_chs,
                    sub_luts,
                    ov_mat,
                    use_ov,
                    int(w_off),
                    idx_s[p0:p1],
                    u_s[p0:p1],
                    st_s[p0:p1],
                    out_s[p0:p1],
                    out,
                )
                jit_warm = True
    finally:
        if pf_pool is not None:
            pf_pool.shutdown(wait=True)
    return out
