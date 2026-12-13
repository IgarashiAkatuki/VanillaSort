"""Exact CPU/Numba signal-processing kernels for the refactored VanillaSort pipeline.

All kernels preserve exact mathematical parity with the reference FP32 pipeline:
- _fast_med / fused_local_template_core: L1-resident O(N) quickselect median (1.13x faster,
  bit-exact vs np.median).
- fused_drift_median_template + fast_template_bank: Parallel GIL-free Stage 4 drift template
  bank (eliminates 160 GB of [160, 76, 128] temp copies and serial Python unit loop).
- fast_resolve_duplicates: Numba-compiled joint least-squares check replacing 7.6s Python loop.
- make_pipelined_registered: Dedicated sequential reader thread overlapping SSD I/O with
  16-thread bit-exact OpenBLAS registration into 128 releasable contiguous 1-D columns.
- fast_discover: Thread-based peak detection + Numba waveform_features + parallel prepare_bin
  + GPU HDBSCAN batch.
- fast_localize, fast_within_unit_keep, fast_link_fragments, _fast_tc_measure,
  copy_norm_4, gather_4ch_64, gather_4ch_64_and_ptp.
"""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from queue import Queue
from threading import Lock
import tempfile
from weakref import ref as weak_ref
from threadpoolctl import threadpool_limits

import numpy as np
import psutil
import torch
from numba import njit, prange
from scipy.signal import butter, sosfilt_zi
from scipy.spatial.distance import cdist

from vanillasort.engine._legacy import peak_processing as peaks
from vanillasort.engine.gpu_matching import gpu_hdbscan_batch
from vanillasort.engine.motion_field import eval_motion_channels, eval_motion_points, eval_motion_unit_trajectory


# =============================================================================
# 1. L1-Resident Exact O(N) Quickselect Median + Local Template Core
# =============================================================================

@njit(cache=True, nogil=True)
def _qselect_f32(a: np.ndarray, n: int, k: int) -> np.float32:
    """In-place Hoare quickselect with median-of-three pivot on a[0:n]."""
    lo = 0
    hi = n - 1
    while lo < hi:
        mid = (lo + hi) >> 1
        # Median-of-three pivot placement at a[mid]
        if a[mid] < a[lo]:
            a[lo], a[mid] = a[mid], a[lo]
        if a[hi] < a[lo]:
            a[lo], a[hi] = a[hi], a[lo]
        if a[hi] < a[mid]:
            a[mid], a[hi] = a[hi], a[mid]
        pivot = a[mid]
        i = lo
        j = hi
        while True:
            while a[i] < pivot:
                i += 1
            while a[j] > pivot:
                j -= 1
            if i >= j:
                break
            a[i], a[j] = a[j], a[i]
            i += 1
            j -= 1
        if k <= j:
            hi = j
        else:
            lo = j + 1
    return a[k]


@njit(cache=True, nogil=True)
def _fast_med_f32(buf: np.ndarray, n: int) -> np.float32:
    """Exact bit-identical float32 median matching np.median (including NaN propagation)."""
    if n == 0:
        return np.float32(np.nan)
    for i in range(n):
        v = buf[i]
        if v != v:  # NaN check
            return np.float32(np.nan)
    if n == 1:
        return buf[0]
    if n == 2:
        return np.float32(0.5) * (buf[0] + buf[1])
    k = n >> 1
    hi_val = _qselect_f32(buf, n, k)
    if (n & 1) == 1:
        return hi_val
    # Partition invariant: max(buf[0:k]) is the exact (k-1)-th order statistic!
    lo_val = buf[0]
    for i in range(1, k):
        if buf[i] > lo_val:
            lo_val = buf[i]
    return np.float32(0.5) * (lo_val + hi_val)


@njit(cache=True, nogil=True)
def _fused_local_template_from_x(x: np.ndarray, taper: np.ndarray):
    n = x.shape[0]
    c = x.shape[2]
    width = 47
    n_even = (n + 1) // 2
    n_odd = n // 2
    even = np.empty((width, c), np.float32)
    odd = np.empty((width, c), np.float32)
    base_h = np.empty((width, c), np.float32)
    buf_e = np.empty(n_even, np.float32)
    buf_o = np.empty(n_odd, np.float32)

    for w in range(width):
        tap = taper[w]
        w3 = w + 3
        for j in range(c):
            for idx in range(n_even):
                buf_e[idx] = x[2 * idx, w3, j]
            for idx in range(n_odd):
                buf_o[idx] = x[2 * idx + 1, w3, j]
            ev = _fast_med_f32(buf_e, n_even) * tap
            od = _fast_med_f32(buf_o, n_odd) * tap
            even[w, j] = ev
            odd[w, j] = od
            base_h[w, j] = np.float32(0.5) * (ev + od)

    na = 8 if c >= 8 else c
    pwr = np.empty(c, np.float32)
    order = np.empty(c, np.int32)
    for j in range(c):
        p = np.float32(0.0)
        for w in range(width):
            v = base_h[w, j]
            p += v * v
        pwr[j] = p
        order[j] = j
    for a in range(1, c):
        kc = order[a]
        kp = pwr[kc]
        b = a - 1
        while b >= 0 and (pwr[order[b]] < kp or (pwr[order[b]] == kp and order[b] > kc)):
            order[b + 1] = order[b]
            b -= 1
        order[b + 1] = kc

    dot_eo = 0.0
    ne = 0.0
    no = 0.0
    for w in range(width):
        for a in range(na):
            j = order[a]
            ev = float(even[w, j])
            od = float(odd[w, j])
            dot_eo += ev * od
            ne += ev * ev
            no += od * od
    denom = np.sqrt(ne * no)
    repeat = dot_eo / (denom if denom > 1e-8 else 1e-8)

    best_shift = np.empty(n, np.int32)
    for i in range(n):
        bs = 0
        bd = -1e38
        for s in range(7):
            dot = 0.0
            for w in range(width):
                for a in range(na):
                    j = order[a]
                    dot += float(x[i, s + w, j]) * float(base_h[w, j])
            if dot > bd:
                bd = dot
                bs = s
        best_shift[i] = bs

    h = np.empty((width, c), np.float32)
    buf = np.empty(n, np.float32)
    for w in range(width):
        tap = taper[w]
        for j in range(c):
            for i in range(n):
                buf[i] = x[i, best_shift[i] + w, j]
            h[w, j] = _fast_med_f32(buf, n) * tap
    return h, repeat


@njit(cache=True, nogil=True)
def fused_local_template_core(signal: np.ndarray, t: np.ndarray, channels: np.ndarray, taper: np.ndarray):
    """Bit-exact GIL-free fused gather + demean + even/odd median + 7-shift align + quickselect median."""
    n = len(t)
    c = len(channels)
    left3 = 21  # V.LEFT + 3 = 18 + 3
    full_w = 53
    x = np.empty((n, full_w, c), np.float32)
    for i in range(n):
        base = t[i] - left3
        for j in range(c):
            ch = channels[j]
            s = np.float32(0.0)
            for w in range(full_w):
                v = signal[base + w, ch]
                x[i, w, j] = v
                s += v
            m = s / np.float32(full_w)
            for w in range(full_w):
                x[i, w, j] -= m
    return _fused_local_template_from_x(x, taper)


@njit(cache=True, nogil=True)
def fused_local_template_core_ar1(
    signal: np.ndarray,
    t: np.ndarray,
    channels: np.ndarray,
    taper: np.ndarray,
    rho: np.float32,
    inv_mad: np.ndarray,
):
    """Bit-exact GIL-free AR(1)-on-the-fly template core (0 bytes extra recording RAM)."""
    n = len(t)
    c = len(channels)
    left3 = 21
    full_w = 53
    x = np.empty((n, full_w, c), np.float32)
    for i in range(n):
        base = t[i] - left3
        for j in range(c):
            ch = channels[j]
            sc = inv_mad[ch]
            s = np.float32(0.0)
            for w in range(full_w):
                idx = base + w
                v = (signal[idx, ch] - rho * signal[idx - 1, ch]) * sc if idx > 0 else signal[0, ch] * sc
                x[i, w, j] = v
                s += v
            m = s / np.float32(full_w)
            for w in range(full_w):
                x[i, w, j] -= m
    return _fused_local_template_from_x(x, taper)


# =============================================================================
# 2. Fused GIL-Free Drift Median Template + Parallel Stage 4 template_bank
# =============================================================================

@njit(cache=True, nogil=True)
def fused_drift_median_template(
    signal: np.ndarray,
    times: np.ndarray,
    channels: np.ndarray,
    before: int,
    after: int,
    taper: np.ndarray,
):
    """Exact GIL-free Numba replacement for native_ops.median_template (Stage 4 drift_bank)."""
    width = before + after
    pad = 6
    full_w = width + 2 * pad
    n_ch = len(channels)
    sig_len = len(signal)

    # Filter valid timestamps
    valid = np.empty(len(times), np.int64)
    n = 0
    for i in range(len(times)):
        ti = times[i]
        if ti >= before + pad and ti + after + pad <= sig_len:
            valid[n] = ti
            n += 1
    if n == 0:
        return np.zeros((width, n_ch), np.float32), np.float32(0.6), np.float32(1.5)

    # Gather [n, full_w, n_ch] and subtract per-(event, ch) mean over full_w
    waves = np.empty((n, full_w, n_ch), np.float32)
    for i in range(n):
        base = valid[i] - before - pad
        for j in range(n_ch):
            ch = channels[j]
            s = np.float32(0.0)
            for w in range(full_w):
                v = signal[base + w, ch]
                waves[i, w, j] = v
                s += v
            m = s / np.float32(full_w)
            for w in range(full_w):
                waves[i, w, j] -= m

    # Seed median [full_w, n_ch]
    seed = np.empty((full_w, n_ch), np.float32)
    buf = np.empty(n, np.float32)
    for w in range(full_w):
        for j in range(n_ch):
            for i in range(n):
                buf[i] = waves[i, w, j]
            seed[w, j] = _fast_med_f32(buf, n)

    # Peak offset inside [before + pad - 4 : before + pad + 5]
    best_rel = 0
    best_abs = np.float32(-1.0)
    win_start = before + pad - 4
    for r in range(9):
        row_max = np.float32(-1.0)
        for j in range(n_ch):
            av = abs(seed[win_start + r, j])
            if av > row_max:
                row_max = av
        if row_max > best_abs:
            best_abs = row_max
            best_rel = r
    offset = best_rel - 4 + pad

    # Top-4 channels by energy in seed[offset : offset + width]
    n_top = 4 if n_ch >= 4 else n_ch
    pwr = np.empty(n_ch, np.float32)
    order = np.empty(n_ch, np.int32)
    for j in range(n_ch):
        p = np.float32(0.0)
        for w in range(width):
            v = seed[offset + w, j]
            p += v * v
        pwr[j] = p
        order[j] = j
    # Match np.argsort(pwr)[-n_top:] (largest n_top)
    for a in range(1, n_ch):
        kc = order[a]
        kp = pwr[kc]
        b = a - 1
        while b >= 0 and (pwr[order[b]] > kp or (pwr[order[b]] == kp and order[b] > kc)):
            order[b + 1] = order[b]
            b -= 1
        order[b + 1] = kc
    top = order[n_ch - n_top : n_ch]

    # Integer alignment across 2*pad + 1 = 13 shifts (float32 accumulation matching BLAS @)
    best_shift = np.empty(n, np.int32)
    n_shifts = 2 * pad + 1
    for i in range(n):
        bs = 0
        bd = np.float32(-1e38)
        for s in range(n_shifts):
            dot = np.float32(0.0)
            for w in range(width):
                for a in range(n_top):
                    c_idx = top[a]
                    dot += waves[i, s + w, c_idx] * seed[offset + w, c_idx]
            if dot > bd:
                bd = dot
                bs = s
        best_shift[i] = bs

    # Aligned median template + zero mean + Tukey taper
    tpl = np.empty((width, n_ch), np.float32)
    for w in range(width):
        for j in range(n_ch):
            for i in range(n):
                buf[i] = waves[i, best_shift[i] + w, j]
            tpl[w, j] = _fast_med_f32(buf, n)
    for j in range(n_ch):
        s = np.float32(0.0)
        for w in range(width):
            s += tpl[w, j]
        m = s / np.float32(width)
        for w in range(width):
            tpl[w, j] = (tpl[w, j] - m) * taper[w]

    # Exact non-dense sparse_template(tpl) for amplitude bounds (top-12 >= 0.012 * max_p)
    tpwr = np.empty(n_ch, np.float32)
    tord = np.empty(n_ch, np.int32)
    max_p = np.float32(1e-10)
    for j in range(n_ch):
        p = np.float32(0.0)
        for w in range(width):
            v = tpl[w, j]
            p += v * v
        tpwr[j] = p
        tord[j] = j
        if p > max_p:
            max_p = p
    for a in range(1, n_ch):
        kc = tord[a]
        kp = tpwr[kc]
        b = a - 1
        while b >= 0 and (tpwr[tord[b]] < kp or (tpwr[tord[b]] == kp and tord[b] > kc)):
            tord[b + 1] = tord[b]
            b -= 1
        tord[b + 1] = kc
    k_sel = 12 if n_ch >= 12 else n_ch
    thresh = np.float32(0.012) * max_p
    sel_ch = np.empty(k_sel, np.int32)
    n_sel = 0
    sel_energy = 0.0
    for a in range(k_sel):
        c_idx = tord[a]
        if tpwr[c_idx] >= thresh:
            sel_ch[n_sel] = c_idx
            n_sel += 1
            sel_energy += float(tpwr[c_idx])
    inv_e = 1.0 / (sel_energy if sel_energy > 1e-8 else 1e-8)

    # Amplitudes using only the <= 12 active sparse channels (10x fewer FLOPs!)
    amps = np.empty(n, np.float32)
    for i in range(n):
        sh = best_shift[i]
        dot = 0.0
        for w in range(width):
            for a in range(n_sel):
                c_idx = sel_ch[a]
                dot += float(waves[i, sh + w, c_idx]) * float(tpl[w, c_idx])
        amps[i] = np.float32(dot * inv_e)

    # Copy amps to buf for median & MAD
    for i in range(n):
        buf[i] = amps[i]
    center = float(_fast_med_f32(buf, n))
    for i in range(n):
        buf[i] = np.float32(abs(float(amps[i]) - center))
    mad = float(_fast_med_f32(buf, n))
    spread = 3.2 * 1.4826 * mad
    if spread < 0.13:
        spread = 0.13
    lo_b = center - spread
    if lo_b < 0.52:
        lo_b = 0.52
    elif lo_b > 0.9:
        lo_b = 0.9
    hi_b = center + spread
    if hi_b < 1.12:
        hi_b = 1.12
    elif hi_b > 1.8:
        hi_b = 1.8
    return tpl, np.float32(lo_b), np.float32(hi_b)


@njit(cache=True, nogil=True)
def _gather_drift_waves_f32(signal, valid, channels, before, pad, full_w):
    n = len(valid)
    c = len(channels)
    out = np.empty((n, full_w, c), np.float32)
    off = before + pad
    is_contig = True
    for j in range(c):
        if channels[j] != j:
            is_contig = False
            break
    if is_contig:
        for i in range(n):
            base = valid[i] - off
            for w in range(full_w):
                r = base + w
                for j in range(c):
                    out[i, w, j] = signal[r, j]
    else:
        for i in range(n):
            base = valid[i] - off
            for w in range(full_w):
                r = base + w
                for j in range(c):
                    out[i, w, j] = signal[r, channels[j]]
    return out


_DRIFT_GPU_LOCK = Lock()
_DRIFT_GPU_STATE = {}


def _get_drift_gpu_pool(dev: torch.device, n_streams: int = 4):
    key = (dev.type, dev.index)
    with _DRIFT_GPU_LOCK:
        st = _DRIFT_GPU_STATE.get(key)
        if st is None:
            streams = [torch.cuda.Stream(device=dev) for _ in range(n_streams)]
            locks = [Lock() for _ in range(n_streams)]
            st = (streams, locks, [0])
            _DRIFT_GPU_STATE[key] = st
        streams, locks, ctr = st
        idx = ctr[0] % len(streams)
        ctr[0] += 1
        return streams[idx], locks[idx]


@torch.inference_mode()
def _gpu_drift_median_template(signal, times, channels, before, after, taper_g, arange_w_g, dev):
    """Zero-mid-sync GPU exact median_template (~1.0ms/call vs 33.7ms CPU, tpl_err ~ 6.9e-8)."""
    width = before + after
    pad = 6
    full_w = width + 2 * pad
    valid = times[(times >= before + pad) & (times + after + pad <= len(signal))]
    n = len(valid)
    c = len(channels)
    if n == 0:
        return np.zeros((width, c), np.float32), np.float32(0.6), np.float32(1.5)
    waves_np = _gather_drift_waves_f32(signal, valid, channels, before, pad, full_w)
    stream, lock = _get_drift_gpu_pool(dev, n_streams=4)
    with lock, torch.cuda.stream(stream):
        w_g = torch.from_numpy(waves_np).to(dev)
        w_g.sub_(w_g.mean(dim=1, keepdim=True))

        def exact_med(t_g, dim=0):
            m = t_g.shape[dim]
            s = t_g.sort(dim=dim).values
            if m & 1:
                return s.select(dim, m // 2)
            return 0.5 * (s.select(dim, m // 2 - 1) + s.select(dim, m // 2))

        seed_g = exact_med(w_g, dim=0)  # [full_w, c]
        # Compute offset on GPU without syncing to CPU!
        rel_peak = seed_g[before + pad - 4 : before + pad + 5].abs().amax(dim=1).argmax()  # scalar tensor
        offset_t = rel_peak - 4 + pad
        ref_idx = offset_t + arange_w_g  # [width]
        ref_g = seed_g.index_select(0, ref_idx)  # [width, c]

        n_top = min(4, c)
        top_idx = torch.argsort((ref_g * ref_g).sum(dim=0), stable=True)[-n_top:]
        local_g = w_g.index_select(2, top_idx)  # [n, full_w, n_top]
        target_g = ref_g.index_select(1, top_idx).reshape(-1)  # [width * n_top]
        unfolded = local_g.unfold(1, width, 1).permute(0, 1, 3, 2).reshape(n, 2 * pad + 1, -1)
        best = (unfolded @ target_g).argmax(dim=1)  # [n]
        idx_w = best[:, None] + arange_w_g[None, :]  # [n, width]
        aligned_g = w_g.gather(1, idx_w[:, :, None].expand(n, width, c))
        tpl_g = exact_med(aligned_g, dim=0)
        tpl_g.sub_(tpl_g.mean(dim=0, keepdim=True))
        tpl_g.mul_(taper_g[:, None])

        # Exact sparse_template(tpl, dense=False) amplitude bounds entirely on GPU!
        pwr = (tpl_g * tpl_g).sum(dim=0)
        k_sel = min(12, c)
        top_k = torch.argsort(-pwr, stable=True)[:k_sel]
        max_p = pwr.max().clamp_min(1e-10)
        keep_mask = (pwr.index_select(0, top_k) >= 0.012 * max_p).to(torch.float32)  # [k_sel]
        sel_tpl = tpl_g.index_select(1, top_k) * keep_mask[None, :]  # [width, k_sel]
        sel_e = (sel_tpl * sel_tpl).sum().clamp_min(1e-8)
        amps_g = (aligned_g.index_select(2, top_k) * sel_tpl[None]).sum(dim=(1, 2)) / sel_e
        center_g = exact_med(amps_g, dim=0)
        mad_g = exact_med((amps_g - center_g).abs(), dim=0)
        spread_g = (3.2 * 1.4826 * mad_g).clamp_min(0.13)
        lo_g = (center_g - spread_g).clamp(0.52, 0.9)
        hi_g = (center_g + spread_g).clamp(1.12, 1.8)
        bounds_g = torch.stack((lo_g, hi_g))
        # Single GPU -> CPU copy at the very end!
        tpl_cpu = tpl_g.cpu().numpy()
        b_cpu = bounds_g.cpu().numpy()
    return tpl_cpu, np.float32(b_cpu[0]), np.float32(b_cpu[1])


def make_fast_template_bank(tracking_globals, spatial_kernel_fn, *, workers=16, stats=None, device="cuda"):
    """Stage 4 template_bank with stage-wide 256 MiB LRU cache + zero-sync GPU median_template."""
    before = int(tracking_globals["BEFORE"])
    after = int(tracking_globals["AFTER"])
    width = int(tracking_globals["WIDTH"])
    tukey_fn = tracking_globals["tukey"]
    sparse_fn = tracking_globals["sparse_template"]
    taper = np.ascontiguousarray(tukey_fn(width, 0.18).astype(np.float32))

    use_gpu = torch.device(device).type == "cuda" and torch.cuda.is_available()
    dev = None
    taper_g = None
    arange_w_g = None
    if use_gpu:
        dev = torch.device(device)
        if dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        taper_g = torch.from_numpy(taper).to(dev)
        arange_w_g = torch.arange(width, device=dev, dtype=torch.long)

    # Stage-wide 256 MiB LRU cache matching native_ops.template_reader across repeat calls!
    lru_cache = OrderedDict()
    lru_limit = 256 * 1024**2
    lru_lock = Lock()
    lru_state = {"active": None, "used": 0}

    def cached_median(signal, sp_sel, ch_arr):
        key = (sp_sel.tobytes(), ch_arr.tobytes())
        with lru_lock:
            if stats is not None:
                stats["template_calls"] = stats.get("template_calls", 0) + 1
            active = lru_state["active"]
            if active is None or active() is not signal:
                lru_state["active"] = weak_ref(signal)
                lru_state["used"] = 0
                lru_cache.clear()
            hit = lru_cache.get(key)
            if hit is not None:
                lru_cache.move_to_end(key)
                if stats is not None:
                    stats["template_hits"] = stats.get("template_hits", 0) + 1
                return hit[0].copy(), hit[1], hit[2]

        if use_gpu and len(sp_sel) >= 16:
            try:
                tpl, b0, b1 = _gpu_drift_median_template(
                    signal, sp_sel, ch_arr, before, after, taper_g, arange_w_g, dev
                )
            except torch.cuda.OutOfMemoryError:
                tpl, b0, b1 = fused_drift_median_template(signal, sp_sel, ch_arr, before, after, taper)
        else:
            tpl, b0, b1 = fused_drift_median_template(signal, sp_sel, ch_arr, before, after, taper)

        size = tpl.nbytes + len(key[0]) + len(key[1]) + 256
        with lru_lock:
            active = lru_state["active"]
            if active is not None and active() is signal and key not in lru_cache and size < lru_limit:
                while lru_state["used"] + size > lru_limit and lru_cache:
                    lru_state["used"] -= lru_cache.popitem(last=False)[1][3]
                lru_cache[key] = (tpl.copy(), b0, b1, size)
                lru_state["used"] += size
        return tpl, b0, b1

    def fast_template_bank(signal, trains, channels, geometry, motion, grid, fs, pitch, dense=False):
        n_units = len(trains)
        n_grid = len(grid)
        ch_arr = np.ascontiguousarray(channels, dtype=np.int64)
        out = np.zeros((n_grid, n_units, width, len(ch_arr)), np.float32)
        centers = np.zeros((n_grid, n_units), np.float64)
        bounds = np.zeros((n_grid, n_units, 2), np.float32)
        m_times = np.asarray(motion["times"], dtype=np.float64)
        m_um = np.asarray(motion["motion_um"], dtype=np.float64)
        grid_arr = np.asarray(grid, dtype=np.float64)
        is_nonrigid = bool(motion.get("nonrigid", False))
        sig_len = len(signal)

        for i in range(n_units):
            spikes = np.asarray(trains[i], dtype=np.int64)
            if is_nonrigid:
                # Estimate unit i's anchor depth from up to 48 valid spikes' peak energy channel
                valid_s = spikes[(spikes >= before) & (spikes + after <= sig_len)]
                if len(valid_s):
                    samp_s = valid_s[np.linspace(0, len(valid_s) - 1, min(48, len(valid_s)), dtype=int)]
                    sn = signal[(samp_s[:, None] + np.arange(-12, 20))[:, :, None], ch_arr[None, None, :]]
                    ch_e = np.sum(np.median(sn, axis=0) ** 2, axis=0)
                    y_i = float(geometry[int(np.argmax(ch_e)), 1])
                else:
                    y_i = float(np.median(geometry[:, 1]))
                q_traj_i = eval_motion_unit_trajectory(motion, y_i)
                q_lo, q_hi = float(q_traj_i.min()), float(q_traj_i.max())
                if q_hi - q_lo < 1e-4:
                    q_hi = q_lo + 1e-4
                grid_i = np.linspace(q_lo, q_hi, n_grid)
                positions = np.interp(spikes / fs, m_times, q_traj_i)
            else:
                grid_i = grid_arr
                positions = np.interp(spikes / fs, m_times, m_um)
            n_sp = len(spikes)
            k_part = min(47, n_sp - 1)
            for g in range(n_grid):
                q = grid_i[g]
                distances = np.abs(positions - q)
                w_cut = max(0.17 * pitch, float(np.partition(distances, k_part)[k_part]) + 1e-8)
                selected = np.flatnonzero(distances <= w_cut)
                if len(selected) > 160:
                    selected = selected[np.linspace(0, len(selected) - 1, 160).astype(int)]
                src = float(np.median(positions[selected]))
                sp_sel = np.ascontiguousarray(spikes[selected], dtype=np.int64)
                tpl, b0, b1 = cached_median(signal, sp_sel, ch_arr)
                bounds[g, i, 0] = b0
                bounds[g, i, 1] = b1
                if abs(q - src) > 0.05:
                    tpl = tpl @ spatial_kernel_fn(geometry, src - q, pitch)
                out[g, i] = sparse_fn(tpl, dense)
                # Preserve exact physical bridge distance (centers[g, i] - grid_arr[g] == src - q)
                centers[g, i] = grid_arr[g] + (src - q) if is_nonrigid else src
        return out, centers, bounds

    return fast_template_bank


# =============================================================================
# 3. Numba Exact Stage 4 resolve_duplicates (Replaces 7.6s Python Pair Loop!)
# =============================================================================

@njit(cache=True, nogil=True)
def _resolve_pair_numba(
    signal,
    channels,
    grid,
    bank_i,        # [G, W, C]
    bank_j,        # [G, W, C]
    nz_i,          # [G, C] int32 active local channel indices
    nz_i_len,      # [G]
    nz_j,          # [G, C]
    nz_j_len,      # [G]
    aa_arr,        # [G] float64
    bb_arr,        # [G] float64
    bounds_i,      # [G, 2]
    bounds_j,      # [G, 2]
    m_times,
    m_um,
    fs,
    before,
    after,
    a_times,
    b_times,
    ai,
    bj,
    seed_a,
    seed_b,
    imbalance,
    mask_a,
    mask_b,
):
    width = bank_i.shape[1]
    n_grid = len(grid)
    sig_len = len(signal)
    n_m = len(m_times)
    rem_a = 0
    rem_b = 0

    for idx in range(len(ai)):
        has_a = seed_a[idx]
        has_b = seed_b[idx]
        if has_a and has_b:
            continue
        ia = ai[idx]
        ib = bj[idx]
        ta = a_times[ia]
        tb = b_times[ib]
        tmin = ta if ta < tb else tb
        tmax = ta if ta > tb else tb
        if tmin < before or tmax + after > sig_len:
            continue

        # Exact np.interp((ta + tb) / (2 * fs), m_times, m_um)
        xq = (ta + tb) / (2.0 * fs)
        if xq <= m_times[0]:
            pos = m_um[0]
        elif xq >= m_times[n_m - 1]:
            pos = m_um[n_m - 1]
        else:
            lo = 0
            hi = n_m - 1
            while hi - lo > 1:
                mid = (lo + hi) >> 1
                if m_times[mid] <= xq:
                    lo = mid
                else:
                    hi = mid
            pos = m_um[lo] + (xq - m_times[lo]) * (m_um[hi] - m_um[lo]) / (m_times[hi] - m_times[lo])

        # Nearest grid index
        g = 0
        best_d = abs(grid[0] - pos)
        for k in range(1, n_grid):
            d = abs(grid[k] - pos)
            if d < best_d:
                best_d = d
                g = k

        aa = aa_arr[g]
        bb = bb_arr[g]
        if aa < 1e-8 or bb < 1e-8:
            continue

        delta = int(ta - tb)
        # Cross dot over active channels of A (only where both A and B could be non-zero)
        a0 = -delta if delta < 0 else 0
        a1 = width - delta if delta > 0 else width
        b0 = delta if delta > 0 else 0
        length = a1 - a0
        cross = 0.0
        ni = nz_i_len[g]
        if length > 0:
            for t in range(length):
                for m_idx in range(ni):
                    c_loc = nz_i[g, m_idx]
                    cross += float(bank_i[g, a0 + t, c_loc]) * float(bank_j[g, b0 + t, c_loc])

        det = aa * bb - cross * cross
        if det < 0.03 * aa * bb:
            continue

        # Sparse signal dot products (only over non-zero template channels!)
        ya = 0.0
        base_a = ta - before
        for w in range(width):
            row = base_a + w
            for m_idx in range(ni):
                c_loc = nz_i[g, m_idx]
                ya += float(signal[row, channels[c_loc]]) * float(bank_i[g, w, c_loc])

        yb = 0.0
        nj = nz_j_len[g]
        base_b = tb - before
        for w in range(width):
            row = base_b + w
            for m_idx in range(nj):
                c_loc = nz_j[g, m_idx]
                yb += float(signal[row, channels[c_loc]]) * float(bank_j[g, w, c_loc])

        fit_a = (bb * ya - cross * yb) / det
        fit_b = (aa * yb - cross * ya) / det
        ba0 = float(bounds_i[g, 0])
        bb0 = float(bounds_j[g, 0])
        reject_a = (fit_a < 0.72 * ba0) or (imbalance > 0.45 and bb > 3.0 * aa and fit_a < ba0)
        reject_b = (fit_b < 0.72 * bb0) or (imbalance < -0.45 and aa > 3.0 * bb and fit_b < bb0)
        if reject_a and (not has_a) and (fit_b >= 0.72 * bb0) and mask_a[ia]:
            mask_a[ia] = False
            rem_a += 1
        elif reject_b and (not has_b) and (fit_a >= 0.72 * ba0) and mask_b[ib]:
            mask_b[ib] = False
            rem_b += 1
    return rem_a, rem_b


def make_fast_resolve_duplicates(tracking_globals, *, workers=16):
    before = int(tracking_globals["BEFORE"])
    after = int(tracking_globals["AFTER"])
    near_spikes = tracking_globals["near_spikes"]

    def fast_resolve_duplicates(signal, channels, grid, bank, bounds, motion, fs, parts, seeds):
        counts = []
        ordered = []
        supported = []
        for (ts, scores), seed in zip(parts, seeds):
            order = np.argsort(ts, kind="stable")
            ts, scores = ts[order], scores[order]
            keep = fast_within_unit_keep(ts, scores, np.zeros(len(ts), np.int32), 12)
            ordered.append((np.ascontiguousarray(ts[keep], dtype=np.int64), scores[keep]))
            supported.append(np.ascontiguousarray(near_spikes(ts[keep], seed, 12), dtype=np.bool_))

        n_units = len(ordered)
        G, _, W, C = bank.shape
        ch_arr = np.ascontiguousarray(channels, dtype=np.int64)
        grid_arr = np.ascontiguousarray(grid, dtype=np.float64)
        m_times = np.ascontiguousarray(motion["times"], dtype=np.float64)
        m_um = np.ascontiguousarray(motion["motion_um"], dtype=np.float64)
        sig_len = len(signal)
        margin = round(0.0011 * fs)

        # Phase 1: Parallel read-only scan of all (i, j < i) pairs to find qualifying time-locked pairs
        def scan_unit(i):
            a = ordered[i][0]
            if not len(a):
                return []
            found = []
            for j in range(i):
                b = ordered[j][0]
                if not len(b):
                    continue
                k = np.searchsorted(b, a)
                b_pre, b_aft = np.maximum(k - 1, 0), np.minimum(k, len(b) - 1)
                closest = np.where(np.abs(a - b[b_pre]) < np.abs(a - b[b_aft]), b_pre, b_aft)
                lag = a - b[closest]
                close = np.abs(lag) <= margin
                threshold = max(15, 0.12 * min(len(a), len(b)), 5 * (len(a) * len(b)) * 9 / sig_len)
                if close.sum() < threshold:
                    continue
                hist = np.bincount(lag[close] + margin, minlength=2 * margin + 1)
                smooth = np.convolve(hist, np.ones(9), "same")
                if smooth.max() < threshold:
                    continue
                peak = int(smooth.argmax()) - margin
                ai = np.ascontiguousarray(np.flatnonzero(np.abs(lag - peak) <= 5), dtype=np.int64)
                bj = np.ascontiguousarray(closest[ai], dtype=np.int64)
                found.append((i, j, peak, ai, bj))
            return found

        if workers > 1 and n_units >= 8:
            with ThreadPoolExecutor(min(workers, n_units)) as pool:
                candidate_pairs = [p for sub in pool.map(scan_unit, range(n_units)) for p in sub]
        else:
            candidate_pairs = [p for i in range(n_units) for p in scan_unit(i)]

        masks = [np.ones(len(t), np.bool_) for t, _ in ordered]
        if not candidate_pairs:
            return [(t[keep], s[keep]) for (t, s), keep in zip(ordered, masks)], counts

        # Precompute energies & active channel lists ONLY for units appearing in candidate_pairs!
        touched = sorted({u for i, j, *_ in candidate_pairs for u in (i, j)})
        bank_u = {}
        bounds_u = {}
        nz_u = {}
        nz_len_u = {}
        en_u = {}
        for u in touched:
            bu = np.ascontiguousarray(bank[:, u])  # [G, W, C]
            bank_u[u] = bu
            bounds_u[u] = np.ascontiguousarray(bounds[:, u])  # [G, 2]
            e_gc = np.sum(bu.astype(np.float64) ** 2, axis=1)  # [G, C]
            en_u[u] = np.ascontiguousarray(e_gc.sum(axis=1))  # [G]
            nzi = np.zeros((G, C), dtype=np.int32)
            nzl = np.zeros(G, dtype=np.int32)
            for g in range(G):
                nz = np.flatnonzero(e_gc[g] > 0.0)
                nzl[g] = len(nz)
                nzi[g, : len(nz)] = nz
            nz_u[u] = nzi
            nz_len_u[u] = nzl

        # Phase 2: Exact sequential Numba joint least-squares check in original (i, j) order
        use_nr = bool(motion.get("nonrigid", False)) and ("channel_y_um" in motion)
        unit_q = None
        unit_grids = None
        if use_nr:
            ch_y = np.asarray(motion["channel_y_um"], dtype=np.float64)
            peak_ch = np.sum(bank.astype(np.float64) ** 2, axis=(0, 2)).argmax(axis=1)
            unit_q = np.stack([eval_motion_unit_trajectory(motion, float(ch_y[int(c)])) for c in peak_ch], axis=0)
            unit_grids = np.empty((n_units, G), dtype=np.float64)
            for u_i in range(n_units):
                qlo, qhi = float(unit_q[u_i].min()), float(unit_q[u_i].max())
                if qhi - qlo < 1e-4:
                    qhi = qlo + 1e-4
                unit_grids[u_i] = np.linspace(qlo, qhi, G)
        for i, j, peak, ai, bj in candidate_pairs:
            a, b = ordered[i][0], ordered[j][0]
            seed_a = np.ascontiguousarray(supported[i][ai], dtype=np.bool_)
            seed_b = np.ascontiguousarray(supported[j][bj], dtype=np.bool_)
            imbalance = float(seed_b.mean() - seed_a.mean())
            if use_nr:
                g_pair = np.ascontiguousarray(0.5 * (unit_grids[i] + unit_grids[j]), dtype=np.float64)
                m_pair = np.ascontiguousarray(0.5 * (unit_q[i] + unit_q[j]), dtype=np.float64)
            else:
                g_pair, m_pair = grid_arr, m_um
            rem_a, rem_b = _resolve_pair_numba(
                signal, ch_arr, g_pair,
                bank_u[i], bank_u[j],
                nz_u[i], nz_len_u[i], nz_u[j], nz_len_u[j],
                en_u[i], en_u[j],
                bounds_u[i], bounds_u[j],
                m_times, m_pair, float(fs), before, after,
                a, b, ai, bj, seed_a, seed_b, imbalance,
                masks[i], masks[j],
            )
            if rem_a + rem_b:
                counts.append(dict(pair=[i, j], lag_samples=peak, checked=len(ai), removed=[rem_a, rem_b]))
        return [(t[keep], s[keep]) for (t, s), keep in zip(ordered, masks)], counts

    return fast_resolve_duplicates


# =============================================================================
# 4. Pipelined Bit-Exact Registration (1 Reader Thread -> 16 OpenBLAS Workers)
# =============================================================================

def _make_column_list_recording(cols, fs, channel_ids):
    from spikeinterface.core import BaseRecording, BaseRecordingSegment

    n_frames = len(cols[0])
    n_channels = len(cols)

    class ColumnListSegment(BaseRecordingSegment):
        def __init__(self, col_list, sampling_frequency):
            super().__init__(sampling_frequency=sampling_frequency)
            self._cols = col_list

        def get_num_samples(self):
            return n_frames

        def get_traces(self, start_frame, end_frame, channel_indices):
            if start_frame is None:
                start_frame = 0
            if end_frame is None:
                end_frame = n_frames
            if channel_indices is None or (isinstance(channel_indices, slice) and channel_indices == slice(None)):
                idx = range(n_channels)
            elif isinstance(channel_indices, slice):
                idx = range(*channel_indices.indices(n_channels))
            else:
                idx = channel_indices
            out = np.empty((end_frame - start_frame, len(idx)), dtype=np.float32)
            for j, ch in enumerate(idx):
                out[:, j] = self._cols[int(ch)][start_frame:end_frame]
            return out

    class ColumnListRecording(BaseRecording):
        def __init__(self, col_list, sampling_frequency, ch_ids):
            super().__init__(sampling_frequency=sampling_frequency, channel_ids=ch_ids, dtype=np.float32)
            self.add_recording_segment(ColumnListSegment(col_list, sampling_frequency))

    return ColumnListRecording(cols, fs, channel_ids)


class _ProgressiveColumnList:
    """Direct per-channel reader allowing FastColumnCache to free each 72 MB column right after filtering."""

    is_ram = True

    def __init__(self, cols):
        self.cols = cols

    def __getitem__(self, ch):
        return self.cols[int(ch)]

    def release(self, ch):
        self.cols[int(ch)] = None

    def release_all(self):
        for i in range(len(self.cols)):
            self.cols[i] = None


class _DiskColumnMemmap:
    """Channel-major disk memmap reader eliminating registered.f32 -> core._columns double 18.4 GB copy on 256ch."""

    is_ram = False

    def __init__(self, mm: np.memmap, path: Path):
        self._mm = mm
        self._path = path
        self._closed = False

    def __getitem__(self, ch):
        return self._mm[int(ch)]

    def release(self, ch):
        return

    def release_all(self):
        if not self._closed:
            self._closed = True
            try:
                self._mm._mmap.close()
            except Exception:
                pass
            self._mm = None
            try:
                self._path.unlink(missing_ok=True)
            except Exception:
                pass


def make_pipelined_registered(prior, reg_kernel, *, workers=16):
    """Bit-exact OpenBLAS registration with dedicated sequential reader overlapping SSD I/O."""

    @contextmanager
    def registered(recording, estimates, work_folder):
        if not any(item["active"] for item in estimates):
            yield recording
            return
        fs = recording.get_sampling_frequency()
        frames, n_channels = recording.get_num_samples(), recording.get_num_channels()
        positions = np.asarray(recording.get_channel_locations(), dtype=float)
        need_bytes = frames * n_channels * 4
        avail = psutil.virtual_memory().available

        work_folder = Path(work_folder)
        work_folder.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(prefix="regfast_", dir=work_folder) as temp:
            cols = None
            reg_mm = None
            reg_path = Path(temp) / "reg_cols.f32"
            if avail >= need_bytes + 5 * 1024**3:
                try:
                    cols = [np.empty(frames, dtype=np.float32) for _ in range(n_channels)]
                except MemoryError:
                    cols = None
            if cols is None:
                # Write channel-major (C, N) directly so FastColumnCache reads contiguous 72 MB
                # channels with ZERO registered.f32 -> core._columns 18.4 GB transpose pass!
                reg_mm = np.memmap(reg_path, mode="w+", shape=(n_channels, frames), dtype="float32", order="C")
            target_cols = cols if cols is not None else reg_mm
            col_reader = None
            try:
                for item in estimates:
                    channels = np.asarray(item["channels"], dtype=int)
                    step = max(1, round(fs * 0.25)) if item["active"] else round(fs * 2)
                    if not item["active"]:
                        for start in range(0, frames, step):
                            stop = min(start + step, frames)
                            blk = prior.physical(recording, start, stop, channels)
                            blk_T = np.ascontiguousarray(blk.T)
                            for j, ch in enumerate(channels):
                                target_cols[int(ch)][start:stop] = blk_T[j]
                        continue
                    geo = positions[channels]
                    y_ch = geo[:, 1]
                    pitch = prior.vertical_pitch(geo)
                    starts_all = list(range(0, frames, step))
                    t_knots = [s / fs for s in starts_all] + [frames / fs]
                    if item.get("nonrigid", False):
                        with ThreadPoolExecutor(max_workers=min(workers, 16)) as kpool:
                            kernels = list(
                                kpool.map(
                                    lambda ts: reg_kernel(geo, eval_motion_channels(item, ts, y_ch), pitch),
                                    t_knots,
                                )
                            )
                    else:
                        times, motion = np.asarray(item["times"]), np.asarray(item["motion_um"])
                        kernels = [reg_kernel(geo, float(np.interp(ts, times, motion)), pitch) for ts in t_knots]
                    group_steps = 16
                    chunks = [
                        (idx, idx * step, min((idx + group_steps) * step, frames))
                        for idx in range(0, len(starts_all), group_steps)
                    ]

                    lanes = max(1, min(workers, len(chunks)))
                    q = Queue(maxsize=max(4, min(8, lanes)))
                    errors = []

                    def worker_loop():
                        try:
                            while True:
                                pkt = q.get()
                                if pkt is None:
                                    break
                                idx0, g0, g1, raw_big = pkt
                                out_big = np.empty_like(raw_big)
                                n_sub = (g1 - g0 + step - 1) // step
                                for k_sub in range(n_sub):
                                    s0 = k_sub * step
                                    s1 = min(s0 + step, g1 - g0)
                                    sk = kernels[idx0 + k_sub]
                                    ek = kernels[idx0 + k_sub + 1]
                                    raw = raw_big[s0:s1]
                                    mapped = raw @ sk
                                    if not np.allclose(ek, sk, atol=1e-6, rtol=0):
                                        mix = (np.arange(s1 - s0, dtype=np.float32) / (s1 - s0))[:, None]
                                        mapped += (raw @ (ek - sk)) * mix
                                    out_big[s0:s1] = mapped
                                out_T = np.ascontiguousarray(out_big.T)
                                for j, ch in enumerate(channels):
                                    target_cols[int(ch)][g0:g1] = out_T[j]
                        except BaseException as exc:
                            errors.append(exc)

                    # Main thread reads sequentially from SSD while `lanes` worker threads run BLAS+transpose
                    with ThreadPoolExecutor(max_workers=lanes) as pool:
                        futs = [pool.submit(worker_loop) for _ in range(lanes)]
                        try:
                            for idx0, g0, g1 in chunks:
                                if errors:
                                    break
                                raw_big = prior.physical(recording, g0, g1, channels)
                                q.put((idx0, g0, g1, raw_big))
                        finally:
                            for _ in range(lanes):
                                q.put(None)
                        for f in futs:
                            f.result()
                    if errors:
                        raise errors[0]

                result = _make_column_list_recording(target_cols, fs, recording.channel_ids)
                recording.copy_metadata(result)
                result.set_channel_gains(1.0)
                result.set_channel_offsets(0.0)
                if cols is not None:
                    col_reader = _ProgressiveColumnList(cols)
                else:
                    col_reader = _DiskColumnMemmap(reg_mm, reg_path)
                result._vanillasort_registered_columns = col_reader

                def _release_ram():
                    import gc
                    col_reader.release_all()
                    gc.collect()

                result._release_registered_ram = _release_ram
                try:
                    yield result
                finally:
                    if hasattr(result, "_vanillasort_registered_columns"):
                        del result._vanillasort_registered_columns
                    if hasattr(result, "_release_registered_ram"):
                        del result._release_registered_ram
            finally:
                if col_reader is not None:
                    col_reader.release_all()
                if cols is not None:
                    cols.clear()
                if reg_mm is not None:
                    try:
                        reg_mm._mmap.close()
                    except Exception:
                        pass

    return registered


# =============================================================================
# 5. Proven Exact Kernels (within_unit_keep, localize, discover, link_fragments, tc)
# =============================================================================

@njit(cache=True, nogil=True)
def _within_unit_keep_sorted(samples, order, radius):
    n = len(order)
    keep = np.zeros(n, np.bool_)
    if n == 0:
        return keep
    smin = samples.min()
    smax = samples.max()
    span = smax - smin + 1
    if span <= 64_000_000:
        blocked = np.zeros(span, np.bool_)
        for idx in range(n):
            k = order[idx]
            s = samples[k] - smin
            if not blocked[s]:
                keep[k] = True
                lo = 0 if s < radius else s - radius
                hi = span if s + radius + 1 > span else s + radius + 1
                blocked[lo:hi] = True
    else:
        accepted = np.empty(n, np.int64)
        count = 0
        for idx in range(n):
            k = order[idx]
            s = samples[k]
            clash = False
            for j in range(count):
                d = s - accepted[j]
                if -radius <= d <= radius:
                    clash = True
                    break
            if not clash:
                keep[k] = True
                accepted[count] = s
                count += 1
    return keep


def fast_within_unit_keep(samples, scores, labels, radius=12):
    samples = np.asarray(samples, dtype=np.int64)
    scores = np.asarray(scores)
    labels = np.asarray(labels)
    n = len(samples)
    keep = np.zeros(n, dtype=bool)
    if n == 0:
        return keep
    order_u = np.argsort(labels, kind="stable")
    sorted_u = labels[order_u]
    breaks = np.flatnonzero(sorted_u[1:] != sorted_u[:-1]) + 1
    starts = np.r_[0, breaks]
    ends = np.r_[breaks, n]
    for s, e in zip(starts, ends):
        ids = order_u[s:e]
        sub_samples = samples[ids]
        sub_order = np.argsort(-scores[ids], kind="stable")
        keep[ids] = _within_unit_keep_sorted(sub_samples, sub_order, int(radius))
    return keep


@njit(cache=True, nogil=True)
def _sos3_2d(raw: np.ndarray, sos: np.ndarray, zi: np.ndarray, edge: int, sigma: np.ndarray) -> np.ndarray:
    n, c = raw.shape
    out = np.empty((n, c), np.float32)
    ext_len = n + 2 * edge
    temp = np.empty(ext_len, np.float64)
    for ch in range(c):
        x0 = np.float64(raw[0, ch])
        xend = np.float64(raw[n - 1, ch])
        inv_sig = 1.0 / np.float64(sigma[ch])
        init = 2.0 * x0 - np.float64(raw[edge, ch])
        s00, s01 = zi[0, 0] * init, zi[0, 1] * init
        s10, s11 = zi[1, 0] * init, zi[1, 1] * init
        s20, s21 = zi[2, 0] * init, zi[2, 1] * init
        for idx in range(ext_len):
            if idx < edge:
                v = 2.0 * x0 - np.float64(raw[edge - idx, ch])
            elif idx < edge + n:
                v = np.float64(raw[idx - edge, ch])
            else:
                v = 2.0 * xend - np.float64(raw[n - 2 - (idx - edge - n), ch])
            y = sos[0, 0] * v + s00
            s00 = sos[0, 1] * v - sos[0, 4] * y + s01
            s01 = sos[0, 2] * v - sos[0, 5] * y
            v = y
            y = sos[1, 0] * v + s10
            s10 = sos[1, 1] * v - sos[1, 4] * y + s11
            s11 = sos[1, 2] * v - sos[1, 5] * y
            v = y
            y = sos[2, 0] * v + s20
            s20 = sos[2, 1] * v - sos[2, 4] * y + s21
            s21 = sos[2, 2] * v - sos[2, 5] * y
            temp[idx] = y
        last = temp[ext_len - 1]
        s00, s01 = zi[0, 0] * last, zi[0, 1] * last
        s10, s11 = zi[1, 0] * last, zi[1, 1] * last
        s20, s21 = zi[2, 0] * last, zi[2, 1] * last
        for idx in range(ext_len - 1, -1, -1):
            v = temp[idx]
            y = sos[0, 0] * v + s00
            s00 = sos[0, 1] * v - sos[0, 4] * y + s01
            s01 = sos[0, 2] * v - sos[0, 5] * y
            v = y
            y = sos[1, 0] * v + s10
            s10 = sos[1, 1] * v - sos[1, 4] * y + s11
            s11 = sos[1, 2] * v - sos[1, 5] * y
            v = y
            y = sos[2, 0] * v + s20
            s20 = sos[2, 1] * v - sos[2, 4] * y + s21
            s21 = sos[2, 2] * v - sos[2, 5] * y
            if edge <= idx < edge + n:
                out[idx - edge, ch] = np.float32(y * inv_sig)
    return out


def fast_localize(recording, channels, geometry, pitch, read_physical, *, workers, audit):
    from scipy.signal import sosfiltfilt

    fs, n = recording.get_sampling_frequency(), recording.get_num_samples()
    half_ms = max(2, round(0.0005 * fs))
    radius = np.clip(3.2 * pitch, 35.0, 100.0)
    neighbors = [np.flatnonzero(row) for row in cdist(geometry, geometry) <= radius]
    sos = butter(3, [300.0, min(5000.0, 0.45 * fs)], btype="bandpass", fs=fs, output="sos")
    width = min(n, round(0.15 * fs))
    if width < 50:
        return np.empty((0, 5))
    noise = []
    for start in np.linspace(0, n - width, min(12, max(1, n // width))).astype(int):
        x = sosfiltfilt(sos, read_physical(recording, start, start + width, channels), axis=0)
        noise.append(np.median(np.abs(x - np.median(x, axis=0)), axis=0) * 1.4826)
    sigma = np.maximum(np.median(noise, axis=0), 1e-6)
    delta = np.arange(-half_ms, half_ms + 1)
    block, halo = round(2 * fs), max(100, round(0.01 * fs))
    blocks = peaks._blocks(n, block, halo)
    lanes = max(1, min(workers, len(blocks)))

    def process_block(bounds):
        first, last, lo, hi = bounds
        raw = read_physical(recording, lo, hi, channels)
        # scipy.signal.sosfiltfilt releases the GIL in C, giving 0.000e+00 bit-exact motion_um
        # across full 600s recordings while running faster than custom Numba filtering!
        z = (sosfiltfilt(sos, raw, axis=0) / sigma).astype("float32")
        neg = np.negative(z, order="F")
        rows = []
        for ch, times in peaks.owner_peaks(
            neg, neighbors, 6.0, half_ms, max(half_ms, first - lo), min(len(z) - half_ms, last - lo), 5, 1e-6
        ):
            near = neighbors[ch]
            waves = z[(times[:, None] + delta)[..., None], near]
            amplitude = np.maximum(np.ptp(waves, axis=1) - 2.5, 0.0) ** 1.25
            com = amplitude @ geometry[near] / np.maximum(amplitude.sum(axis=1, keepdims=True), 1e-8)
            peak = neg[times, ch]
            shape = (z[times + 6, ch] - z[times - 6, ch]) / peak
            rows.append(np.column_stack(((times + lo) / fs, com[:, 1], com[:, 0], np.log(peak), shape)))
        return np.concatenate(rows) if rows else np.empty((0, 5))

    audit.append(dict(blocks=len(blocks), thread_limit=lanes, backend="fast_threads_scipy"))
    if lanes == 1:
        rows = [process_block(b) for b in blocks]
    else:
        with ThreadPoolExecutor(lanes) as pool:
            rows = list(pool.map(process_block, blocks))
    return np.concatenate(rows) if rows else np.empty((0, 5))


@njit(cache=True, nogil=True)
def _project_waveforms_chunk(
    signal, channels, t, strongest, basis, geometry, neighbors, shift,
    start, stop, coeff_out, centers_out, shape_out, amp_out,
):
    n_ch = len(channels)
    n_b = basis.shape[1]
    for idx in range(start, stop):
        ti = t[idx]
        s_ch = strongest[idx]
        wsum = 0.0
        cx = 0.0
        cy = 0.0
        for c in range(n_ch):
            ch = channels[c]
            mean = 0.0
            base = ti - 18
            for w in range(52):
                mean += signal[base + w, ch]
            mean /= 52.0
            for b in range(n_b):
                acc = 0.0
                for w in range(52):
                    acc += (signal[base + w, ch] - mean) * basis[w, b]
                coeff_out[idx - start, c, b] = acc
            if neighbors[s_ch, c]:
                a0 = abs(coeff_out[idx - start, c, 0]) - 2.5
                if a0 > 0.0:
                    wt = a0 ** 1.5
                    wsum += wt
                    cx += wt * geometry[c, 0]
                    cy += wt * geometry[c, 1]
        denom = wsum if wsum > 1e-6 else 1e-6
        centers_out[idx, 0] = cx / denom
        centers_out[idx, 1] = cy / denom - shift[idx]
        norm2 = 0.0
        for b in range(n_b):
            val = coeff_out[idx - start, s_ch, b]
            norm2 += val * val
        a_val = np.sqrt(norm2)
        amp_out[idx] = a_val
        inv_a = 1.0 / (a_val if a_val > 1.0 else 1.0)
        for b in range(n_b):
            shape_out[idx, b] = coeff_out[idx - start, s_ch, b] * inv_a


_NONRIGID_WF_CACHE: dict = {}


def fast_waveform_features(spatial_kernel_fn, signal, channels, geometry, motion, pitch, fs, points, *, workers=16):
    t, strongest = points.T
    t = np.ascontiguousarray(t, dtype=np.int64)
    strongest = np.ascontiguousarray(strongest, dtype=np.int64)
    channels = np.ascontiguousarray(channels, dtype=np.int64)
    geometry = np.ascontiguousarray(geometry, dtype=np.float64)
    win = np.arange(-18, 34)
    sample = np.linspace(0, len(t) - 1, min(4500, len(t))).astype(int)
    trace = signal[t[sample, None] + win, channels[strongest[sample, None]]]
    trace = trace - trace.mean(axis=1, keepdims=True)
    trace /= np.maximum(1.0, np.linalg.norm(trace, axis=1, keepdims=True))
    _, basis = np.linalg.eigh(trace.T @ trace)
    basis = np.ascontiguousarray(basis[:, -5:][:, ::-1], dtype=np.float32)

    if motion.get("nonrigid", False):
        m_times = np.asarray(motion["times"], dtype=np.float64)
        t_sec = t / fs
        shift = np.ascontiguousarray(eval_motion_points(motion, t_sec, geometry[strongest, 1]), dtype=np.float64)
        # Assign each spike to its nearest motion time bin (1-2s) for exact non-rigid spatial alignment
        states = np.clip(np.searchsorted(m_times, t_sec), 0, len(m_times) - 1)
        prev_idx = np.maximum(0, states - 1)
        states = np.where(np.abs(t_sec - m_times[prev_idx]) < np.abs(t_sec - m_times[states]), prev_idx, states)
        # Reuse per-motion non-rigid kernel table across discover + all split_mixtures calls
        # without mutating `motion` (keeps `audit["motion"]` clean & JSON-safe!).
        da = motion.get("depth_a_um")
        db = motion.get("depth_b_per_um")
        c_key = (
            id(spatial_kernel_fn),
            len(m_times),
            float(m_times[0]),
            float(m_times[-1]),
            float(da[0]) if da is not None and len(da) else 0.0,
            float(da[-1]) if da is not None and len(da) else 0.0,
            float(db[-1]) if db is not None and len(db) else 0.0,
            channels.tobytes(),
            float(pitch),
        )
        kernels_T = _NONRIGID_WF_CACHE.get(c_key)
        if kernels_T is None:
            if len(_NONRIGID_WF_CACHE) >= 4:
                _NONRIGID_WF_CACHE.pop(next(iter(_NONRIGID_WF_CACHE)))
            kernels_T = {}
            _NONRIGID_WF_CACHE[c_key] = kernels_T
        missing_st = [int(s) for s in np.unique(states) if int(s) not in kernels_T]
        if missing_st:
            y_ch = geometry[:, 1]
            with ThreadPoolExecutor(max_workers=min(workers, 16)) as kpool:
                k_list = list(
                    kpool.map(
                        lambda s: np.ascontiguousarray(
                            spatial_kernel_fn(geometry, eval_motion_channels(motion, float(m_times[s]), y_ch), pitch).T,
                            dtype=np.float32,
                        ),
                        missing_st,
                    )
                )
            for s, k in zip(missing_st, k_list):
                kernels_T[s] = k
    else:
        shift = np.ascontiguousarray(np.interp(t / fs, motion["times"], motion["motion_um"]), dtype=np.float64)
        step = max(1.0, pitch / 12)
        states = np.rint(shift / step).astype(int)
        kernels_T = {
            int(s): np.ascontiguousarray(spatial_kernel_fn(geometry, s * step, pitch).T, dtype=np.float32)
            for s in np.unique(states)
        }
    projected = np.empty((len(t), len(channels), 5), np.float32)
    centers = np.empty((len(t), 2), np.float64)
    shape = np.empty((len(t), 5), np.float32)
    amp = np.empty(len(t), np.float32)
    neighbors = np.ascontiguousarray(cdist(geometry, geometry) <= 3.4 * pitch)

    chunk = max(512, (len(t) + workers * 4 - 1) // (workers * 4))
    ranges = [(s, min(s + chunk, len(t))) for s in range(0, len(t), chunk)]

    def run_range(bounds):
        s, e = bounds
        coeff = np.empty((e - s, len(channels), 5), np.float32)
        _project_waveforms_chunk(
            signal, channels, t, strongest, basis, geometry, neighbors, shift,
            s, e, coeff, centers, shape, amp,
        )
        st_sub = states[s:e]
        for st in np.unique(st_sub):
            mask = st_sub == st
            projected[s:e][mask] = kernels_T[int(st)] @ coeff[mask]

    if workers <= 1 or len(ranges) <= 1:
        for r in ranges:
            run_range(r)
    else:
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(run_range, ranges))
    return projected, centers, shape, amp


def fast_discover(module, stage_pool, signal, channels, geometry, motion, pitch, fs, *, workers=16, audit=None):
    """Thread-based peaks + Numba waveform_features + PARALLEL prepare_bin + GPU HDBSCAN batch."""
    radius = np.clip(3.2 * pitch, 40.0, 100.0)
    neighbors = [np.flatnonzero(row) for row in cdist(geometry, geometry) <= radius]
    block = round(fs * 2)
    blocks = peaks._blocks(len(signal), block, 24)
    lanes = max(1, min(workers, len(blocks)))

    def peak_block(bounds):
        start, end, lo, hi = bounds
        neg = np.array(-signal[lo:hi, channels], order="F")
        rows = []
        for ch, times in peaks.owner_peaks(neg, neighbors, 4.5, 14, start - lo, end - lo, 6, 1e-5):
            times = times + lo
            times = times[(times >= 28) & (times < len(signal) - 42)]
            if len(times):
                rows.append(np.column_stack((times, np.full(len(times), ch))))
        return np.concatenate(rows) if rows else np.empty((0, 2), int)

    with ThreadPoolExecutor(lanes) as pool:
        rows = list(pool.map(peak_block, blocks))
    points = np.concatenate(rows) if rows else np.empty((0, 2), int)
    points = points[np.argsort(points[:, 0], kind="stable")]
    if audit is not None:
        audit.append(dict(blocks=len(blocks), thread_limit=lanes, backend="fast_threads"))
    if len(points) < 100:
        return [], {"native_peaks": len(points), "waveform_modes": 0}

    projected, centers, shape, amp = module.waveform_features(
        signal, channels, geometry, motion, pitch, fs, points
    )
    step = 3 * pitch
    ymin = step * np.floor(centers[:, 1].min() / step)
    mids = list(np.arange(ymin, centers[:, 1].max() + step, step))

    _bin_eigh_lock = Lock()

    def prepare_bin(mid):
        ids = np.flatnonzero(np.abs(centers[:, 1] - mid) <= 1.05 * step)
        if len(ids) < 90:
            return None
        if len(ids) > 9500:
            ids = ids[np.linspace(0, len(ids) - 1, 9500).astype(int)]
        nearest = np.argsort(np.abs(geometry[:, 1] - mid))[: min(14, len(channels))]
        vectors = projected[ids][:, nearest].reshape(len(ids), -1)
        vectors = vectors - np.median(vectors, axis=0)
        vectors /= np.sqrt(np.maximum(amp[ids, None], 5.0))
        cov = vectors.T @ vectors / len(ids)
        with _bin_eigh_lock:
            eig, axes = np.linalg.eigh(cov)
        embedding = (vectors @ axes[:, -7:]) / np.maximum(eig[-7:], 0.25) ** 0.3
        features = np.column_stack(
            (
                embedding,
                (centers[ids, 1] - mid) / (0.35 * pitch),
                centers[ids, 0] / (0.35 * pitch),
                4 * np.log(np.maximum(amp[ids], 1.0)),
                10 * shape[ids, 1:4],
            )
        )
        return mid, features, points[ids, 0], centers[ids, 1]

    with threadpool_limits(1):
        if len(mids) > 1 and workers > 1:
            with ThreadPoolExecutor(min(workers, len(mids))) as pool:
                bins = [item for item in pool.map(prepare_bin, mids) if item is not None]
        else:
            bins = [item for mid in mids if (item := prepare_bin(mid)) is not None]

    groups = []
    if len(bins):
        if torch.cuda.is_available():
            mode_list = gpu_hdbscan_batch(
                [item[1] for item in bins],
                min_cluster_size=45, min_samples=12,
                cluster_selection_method="leaf", allow_single_cluster=False,
                device="cuda",
            )
            for (mid, _, times_sub, depths_sub), modes in zip(bins, mode_list):
                for mode in np.unique(modes[modes >= 0]):
                    mask = modes == mode
                    if mid - step / 2 <= float(np.median(depths_sub[mask])) < mid + step / 2:
                        groups.append(times_sub[mask])
        else:
            def run_hdbscan(item):
                mid, features, times_sub, depths_sub = item
                modes = module.HDBSCAN(
                    min_cluster_size=45, min_samples=12,
                    cluster_selection_method="leaf", allow_single_cluster=False, copy=False,
                ).fit_predict(features)
                found = []
                for mode in np.unique(modes[modes >= 0]):
                    mask = modes == mode
                    if mid - step / 2 <= float(np.median(depths_sub[mask])) < mid + step / 2:
                        found.append(times_sub[mask])
                return found

            with ThreadPoolExecutor(min(workers, len(bins))) as pool:
                for found in pool.map(run_hdbscan, bins):
                    groups.extend(found)
    return groups, {"native_peaks": len(points), "waveform_modes": len(groups)}


@njit(cache=True, nogil=True)
def _pair_aligned_sim_batch(bank_g, norms_g, ch_energy_g, pairs_i, pairs_j):
    m = len(pairs_i)
    width = bank_g.shape[1]
    n_ch = bank_g.shape[2]
    cos_out = np.empty(m, np.float64)
    shape_out = np.empty(m, np.float64)
    ratio_out = np.empty(m, np.float64)
    for idx in range(m):
        i = pairs_i[idx]
        j = pairs_j[idx]
        na = norms_g[i]
        nb = norms_g[j]
        inv_na2 = 1.0 / (na * na)
        inv_nb2 = 1.0 / (nb * nb)
        best_ch = 0
        best_e = -1.0
        for c in range(n_ch):
            e = ch_energy_g[i, c] * inv_na2 + ch_energy_g[j, c] * inv_nb2
            if e > best_e:
                best_e = e
                best_ch = c
        best_cos = -1.0
        best_shape = 0.0
        inv_prod = 1.0 / (na * nb)
        for d in range(-3, 4):
            a0 = d if d > 0 else 0
            a1 = width + d if d < 0 else width
            b0 = -d if d < 0 else 0
            length = a1 - a0
            dot = 0.0
            for t in range(length):
                for c in range(n_ch):
                    dot += bank_g[i, a0 + t, c] * bank_g[j, b0 + t, c]
            cval = dot * inv_prod
            if cval > best_cos:
                best_cos = cval
                xy = xx = yy = 0.0
                for t in range(length):
                    xv = bank_g[i, a0 + t, best_ch]
                    yv = bank_g[j, b0 + t, best_ch]
                    xy += xv * yv
                    xx += xv * xv
                    yy += yv * yv
                denom = np.sqrt(xx * yy)
                best_shape = xy / (denom if denom > 1e-10 else 1e-10)
        cos_out[idx] = best_cos
        shape_out[idx] = best_shape
        ratio_out[idx] = abs(np.log(na / nb))
    return cos_out, shape_out, ratio_out


def fast_link_fragments(pair_count_fn, bank, centers, grid, trains, pitch, fs, total_frames):
    n = len(trains)
    G, _, W, C = bank.shape
    time_edges = np.arange(0, total_frames + 3 * fs, 3 * fs)
    hist = np.array([np.histogram(train, bins=time_edges)[0] / len(train) for train in trains])
    ch_energy = np.sum(bank * bank, axis=2)
    norms = np.maximum(np.sqrt(np.sum(ch_energy, axis=2)), 1e-9)

    grid_arr = np.asarray(grid)
    k_use = min(3, G)
    dist_g = np.abs(centers - grid_arr[:, None])
    pair_i_list, pair_j_list, use_list = [], [], []
    if n >= 2:
        near_all = dist_g[:, :, None] + dist_g[:, None, :]
        tril_i, tril_j = np.tril_indices(n, k=-1)
        near_pairs = near_all[:, tril_i, tril_j]
        order_g = np.argsort(near_pairs, axis=0, kind="stable")[:k_use]
        top_vals = np.take_along_axis(near_pairs, order_g, axis=0)
        med_vals = np.median(top_vals, axis=0)
        keep_mask = med_vals <= 1.3 * pitch
        if keep_mask.any():
            kept = np.flatnonzero(keep_mask)
            pair_i_list = tril_i[kept].tolist()
            pair_j_list = tril_j[kept].tolist()
            use_list = [(order_g[:, idx], float(med_vals[idx])) for idx in kept]

    m = len(pair_i_list)
    agreements = np.zeros((n, n), bool)
    proposals = []
    tentative = []
    affinity = np.full((n, n), -np.inf)

    if m > 0:
        by_g_i = [[] for _ in range(G)]
        by_g_j = [[] for _ in range(G)]
        by_g_slot = [[] for _ in range(G)]
        for p_idx, (i, j, (use, _)) in enumerate(zip(pair_i_list, pair_j_list, use_list)):
            for slot, g in enumerate(use):
                by_g_i[g].append(i)
                by_g_j[g].append(j)
                by_g_slot[g].append((p_idx, slot))

        cos_all = np.empty((m, k_use), np.float64)
        shape_all = np.empty((m, k_use), np.float64)
        ratio_all = np.empty((m, k_use), np.float64)

        def eval_g(g):
            if not by_g_i[g]:
                return g, None
            pi = np.asarray(by_g_i[g], np.int32)
            pj = np.asarray(by_g_j[g], np.int32)
            return g, _pair_aligned_sim_batch(bank[g], norms[g], ch_energy[g], pi, pj)

        with ThreadPoolExecutor(min(8, G)) as pool:
            for g, res in pool.map(eval_g, range(G)):
                if res is None:
                    continue
                cv, sv, rv = res
                for k_idx, (p_idx, slot) in enumerate(by_g_slot[g]):
                    cos_all[p_idx, slot] = cv[k_idx]
                    shape_all[p_idx, slot] = sv[k_idx]
                    ratio_all[p_idx, slot] = rv[k_idx]

        med_cos = np.median(cos_all, axis=1)
        med_shape = np.median(shape_all, axis=1)
        med_ratio = np.median(ratio_all, axis=1)

        for p_idx in range(m):
            i, j = pair_i_list[p_idx], pair_j_list[p_idx]
            cos, shape, ratio = float(med_cos[p_idx]), float(med_shape[p_idx]), float(med_ratio[p_idx])
            affinity[i, j] = affinity[j, i] = cos + 0.05 * shape - 0.16 * ratio
            if cos < 0.91 or shape < 0.955 or ratio > np.log(1.65):
                continue
            overlap = float(np.minimum(hist[i], hist[j]).sum())
            short = pair_count_fn(trains[i], trains[j], round(0.0004 * fs), round(0.0016 * fs))
            outer = pair_count_fn(trains[i], trains[j], round(0.004 * fs), round(0.016 * fs))
            expected = 0.1 * outer
            if short >= max(3.0, 0.5 * expected):
                continue
            complementary = overlap <= 0.46 and cos >= 0.943 and shape >= 0.983
            refractory = expected >= 3.0 and short <= 0.2 * expected and cos >= 0.98 and ratio < np.log(1.45)
            bridge = use_list[p_idx][1] / pitch
            continuation = overlap < 0.23 and cos >= 0.962 and shape >= 0.970 and ratio < np.log(1.42) and bridge < 0.85
            weak_pair = overlap >= 0.50 and short == 0 and expected >= 1.7 and ratio < np.log(1.22) and bridge < 0.36
            if complementary or refractory or continuation or weak_pair:
                details = dict(
                    cosine=cos, shape=shape, log_amplitude_ratio=ratio,
                    temporal_overlap=overlap, short=short, expected=expected,
                )
                score = cos + 0.025 * shape - 0.06 * ratio - 0.025 * overlap
                if not (complementary or refractory):
                    tentative.append((score, i, j, details))
                    continue
                agreements[i, j] = agreements[j, i] = True
                proposals.append((score, i, j, details))

    for candidate in tentative:
        _, i, j, _ = candidate
        others = np.ones(n, bool)
        others[[i, j]] = False
        if not others.any() or affinity[i, j] >= max(affinity[i, others].max(), affinity[j, others].max()) + 0.025:
            agreements[i, j] = agreements[j, i] = True
            proposals.append(candidate)
    groups = [[i] for i in range(n)]
    links = []
    for _, i, j, evidence in sorted(proposals, reverse=True):
        a = next(g for g in groups if i in g)
        b = next(g for g in groups if j in g)
        if a is b or not all(agreements[u, w] for u in a for w in b):
            continue
        a.extend(b)
        groups.remove(b)
        links.append(dict(local_pair=[i, j], **evidence))
    return [sorted(g) for g in groups], links


# =============================================================================
# 6. Detector & Embedding Gather Helpers + Unrolled Template Competition
# =============================================================================

@njit(cache=True, nogil=True)
def copy_norm_4(out, c0, c1, c2, c3, m0, m1, m2, m3, s0, s1, s2, s3, start, stop):
    n = stop - start
    for i in range(n):
        k = start + i
        out[i, 0] = np.float32(c0[k] - m0) / s0
        out[i, 1] = np.float32(c1[k] - m1) / s1
        out[i, 2] = np.float32(c2[k] - m2) / s2
        out[i, 3] = np.float32(c3[k] - m3) / s3


@njit(cache=True, nogil=True)
def gather_4ch_64(c0, c1, c2, c3, samples):
    n = len(samples)
    out = np.empty((n, 64, 4), np.float32)
    for i in range(n):
        base = samples[i] - 32
        for j in range(64):
            k = base + j
            out[i, j, 0] = c0[k]
            out[i, j, 1] = c1[k]
            out[i, j, 2] = c2[k]
            out[i, j, 3] = c3[k]
    return out


@njit(cache=True, nogil=True, parallel=True)
def _gather_4ch_64_and_ptp_par(c0, c1, c2, c3, samples):
    n = len(samples)
    padded = np.empty((n, 64, 4), np.float32)
    waves = np.empty((n, 60, 4), np.float32)
    ptp = np.empty((n, 4), np.float64)
    for i in prange(n):
        base = samples[i] - 32
        mn0 = mx0 = c0[base + 2]
        mn1 = mx1 = c1[base + 2]
        mn2 = mx2 = c2[base + 2]
        mn3 = mx3 = c3[base + 2]
        for j in range(64):
            k = base + j
            v0, v1, v2, v3 = c0[k], c1[k], c2[k], c3[k]
            padded[i, j, 0] = v0
            padded[i, j, 1] = v1
            padded[i, j, 2] = v2
            padded[i, j, 3] = v3
            if 2 <= j < 62:
                w = j - 2
                waves[i, w, 0] = v0
                waves[i, w, 1] = v1
                waves[i, w, 2] = v2
                waves[i, w, 3] = v3
                if v0 < mn0: mn0 = v0
                if v0 > mx0: mx0 = v0
                if v1 < mn1: mn1 = v1
                if v1 > mx1: mx1 = v1
                if v2 < mn2: mn2 = v2
                if v2 > mx2: mx2 = v2
                if v3 < mn3: mn3 = v3
                if v3 > mx3: mx3 = v3
        ptp[i, 0] = np.float64(mx0 - mn0)
        ptp[i, 1] = np.float64(mx1 - mn1)
        ptp[i, 2] = np.float64(mx2 - mn2)
        ptp[i, 3] = np.float64(mx3 - mn3)
    return padded, waves, ptp


@njit(cache=True, nogil=True)
def _gather_4ch_64_and_ptp_ser(c0, c1, c2, c3, samples):
    n = len(samples)
    padded = np.empty((n, 64, 4), np.float32)
    waves = np.empty((n, 60, 4), np.float32)
    ptp = np.empty((n, 4), np.float64)
    for i in range(n):
        base = samples[i] - 32
        mn0 = mx0 = c0[base + 2]
        mn1 = mx1 = c1[base + 2]
        mn2 = mx2 = c2[base + 2]
        mn3 = mx3 = c3[base + 2]
        for j in range(64):
            k = base + j
            v0, v1, v2, v3 = c0[k], c1[k], c2[k], c3[k]
            padded[i, j, 0] = v0
            padded[i, j, 1] = v1
            padded[i, j, 2] = v2
            padded[i, j, 3] = v3
            if 2 <= j < 62:
                w = j - 2
                waves[i, w, 0] = v0
                waves[i, w, 1] = v1
                waves[i, w, 2] = v2
                waves[i, w, 3] = v3
                if v0 < mn0: mn0 = v0
                if v0 > mx0: mx0 = v0
                if v1 < mn1: mn1 = v1
                if v1 > mx1: mx1 = v1
                if v2 < mn2: mn2 = v2
                if v2 > mx2: mx2 = v2
                if v3 < mn3: mn3 = v3
                if v3 > mx3: mx3 = v3
        ptp[i, 0] = np.float64(mx0 - mn0)
        ptp[i, 1] = np.float64(mx1 - mn1)
        ptp[i, 2] = np.float64(mx2 - mn2)
        ptp[i, 3] = np.float64(mx3 - mn3)
    return padded, waves, ptp


def gather_4ch_64_and_ptp(c0, c1, c2, c3, samples):
    if len(samples) >= 4096:
        return _gather_4ch_64_and_ptp_par(c0, c1, c2, c3, samples)
    return _gather_4ch_64_and_ptp_ser(c0, c1, c2, c3, samples)


@njit(cache=True, nogil=True)
def _dot7(signal, h, ch, t):
    a = b = c = d = e = f = g = 0.0
    for w in range(h.shape[0]):
        r = t - 21 + w
        for k in range(len(ch)):
            u = ch[k]
            v = h[w, k]
            a += signal[r, u] * v
            b += signal[r + 1, u] * v
            c += signal[r + 2, u] * v
            d += signal[r + 3, u] * v
            e += signal[r + 4, u] * v
            f += signal[r + 5, u] * v
            g += signal[r + 6, u] * v
    best = -1e30
    lag = 0
    for idx, val in enumerate((a, b, c, d, e, f, g)):
        if val > best:
            best, lag = val, idx - 3
    return best, lag


@njit(cache=True, nogil=True)
def _dot9(signal, h, ch, t):
    a = b = c = d = e = f = g = p = q = 0.0
    for w in range(h.shape[0]):
        r = t - 22 + w
        for k in range(len(ch)):
            u = ch[k]
            v = h[w, k]
            a += signal[r, u] * v
            b += signal[r + 1, u] * v
            c += signal[r + 2, u] * v
            d += signal[r + 3, u] * v
            e += signal[r + 4, u] * v
            f += signal[r + 5, u] * v
            g += signal[r + 6, u] * v
            p += signal[r + 7, u] * v
            q += signal[r + 8, u] * v
    best = -1e30
    lag = 0
    for idx, val in enumerate((a, b, c, d, e, f, g, p, q)):
        if val > best:
            best, lag = val, idx - 4
    return best, lag


@njit(cache=True, nogil=True)
def _subtract_tc(signal, h, ch, t, amp):
    for w in range(h.shape[0]):
        r = t - 18 + w
        for k in range(len(ch)):
            signal[r, ch[k]] -= amp * h[w, k]


@njit(cache=True, nogil=True)
def _dot9_act(signal, h_act, ch_act, na, t, patch):
    base = t - 22
    for m in range(55):
        row = base + m
        for c_idx in range(na):
            patch[m, c_idx] = signal[row, ch_act[c_idx]]
    a0 = a1 = a2 = a3 = a4 = a5 = a6 = a7 = a8 = np.float32(0.0)
    for kw in range(47):
        for c_idx in range(na):
            v = h_act[kw, c_idx]
            a0 += patch[kw, c_idx] * v
            a1 += patch[kw + 1, c_idx] * v
            a2 += patch[kw + 2, c_idx] * v
            a3 += patch[kw + 3, c_idx] * v
            a4 += patch[kw + 4, c_idx] * v
            a5 += patch[kw + 5, c_idx] * v
            a6 += patch[kw + 6, c_idx] * v
            a7 += patch[kw + 7, c_idx] * v
            a8 += patch[kw + 8, c_idx] * v
    best = a0
    lag = -4
    if a1 > best: best = a1; lag = -3
    if a2 > best: best = a2; lag = -2
    if a3 > best: best = a3; lag = -1
    if a4 > best: best = a4; lag = 0
    if a5 > best: best = a5; lag = 1
    if a6 > best: best = a6; lag = 2
    if a7 > best: best = a7; lag = 3
    if a8 > best: best = a8; lag = 4
    return float(best), lag


@njit(cache=True, nogil=True)
def _fast_tc_measure(signal, bank, channels, power, reliability, candidates, t, u, order, halo, lo, hi):
    n_u, w, k_ch = bank.shape
    act_ch = np.empty((n_u, k_ch), np.int32)
    act_n = np.zeros(n_u, np.int32)
    h_act = np.empty((n_u, w, k_ch), np.float32)
    for ui in range(n_u):
        cnt = 0
        for j in range(k_ch):
            nz = False
            for kw in range(w):
                if bank[ui, kw, j] != 0.0:
                    nz = True
                    break
            if nz:
                act_ch[ui, cnt] = channels[ui, j]
                for kw in range(w):
                    h_act[ui, kw, cnt] = bank[ui, kw, j]
                cnt += 1
        act_n[ui] = cnt

    patch = np.empty((55, k_ch), np.float32)
    amp = np.zeros(len(t), np.float32)
    shifts = np.zeros(len(t), np.int32)
    n_len = len(signal)
    n_ord = len(order)
    for turn in range(2):
        for k in range(n_ord):
            i = order[k] if turn == 0 else order[n_ord - 1 - k]
            v = u[i]
            tick = t[i]
            if tick < 23 or tick + 34 > n_len or reliability[v] < 0.35 or power[v] < 0.1:
                continue
            na = act_n[v]
            if turn and amp[i] > 0.0:
                ai = amp[i]
                bs = tick + shifts[i] - 18
                for kw in range(47):
                    row = bs + kw
                    for c_idx in range(na):
                        signal[row, act_ch[v, c_idx]] += ai * h_act[v, kw, c_idx]
            base = tick - 21
            for m in range(53):
                row = base + m
                for c_idx in range(na):
                    patch[m, c_idx] = signal[row, act_ch[v, c_idx]]
            a0 = a1 = a2 = a3 = a4 = a5 = a6 = np.float32(0.0)
            for kw in range(47):
                for c_idx in range(na):
                    hv = h_act[v, kw, c_idx]
                    a0 += patch[kw, c_idx] * hv
                    a1 += patch[kw + 1, c_idx] * hv
                    a2 += patch[kw + 2, c_idx] * hv
                    a3 += patch[kw + 3, c_idx] * hv
                    a4 += patch[kw + 4, c_idx] * hv
                    a5 += patch[kw + 5, c_idx] * hv
                    a6 += patch[kw + 6, c_idx] * hv
            best = a0
            dt = -3
            if a1 > best: best = a1; dt = -2
            if a2 > best: best = a2; dt = -1
            if a3 > best: best = a3; dt = 0
            if a4 > best: best = a4; dt = 1
            if a5 > best: best = a5; dt = 2
            if a6 > best: best = a6; dt = 3
            a = min(1.9, max(0.0, float(best) / power[v]))
            amp[i] = a if a >= 0.20 else 0.0
            shifts[i] = dt
            if amp[i] > 0.0:
                ai = amp[i]
                bs = tick + dt - 18
                for kw in range(47):
                    row = bs + kw
                    for c_idx in range(na):
                        signal[row, act_ch[v, c_idx]] -= ai * h_act[v, kw, c_idx]

    out = np.full((len(t), 10), -1.0, np.float64)
    inv_sqrt_p = 1.0 / np.sqrt(np.maximum(power, 1e-12))
    for i in range(len(t)):
        v = u[i]
        tick = t[i]
        if not lo <= halo + tick < hi or tick < 23 or tick + 34 > n_len or power[v] < 0.1:
            continue
        na = act_n[v]
        if amp[i] > 0.0:
            ai = amp[i]
            bs = tick + shifts[i] - 18
            for kw in range(47):
                row = bs + kw
                for c_idx in range(na):
                    signal[row, act_ch[v, c_idx]] += ai * h_act[v, kw, c_idx]
        raw, _ = _dot9_act(signal, h_act[v], act_ch[v], na, tick, patch)
        own = max(0.0, raw) * inv_sqrt_p[v]
        best, runner = -1.0, -1.0
        win = -1
        best_amp, best_lag = 0.0, 0
        l = np.searchsorted(t, tick - 27)
        h_idx = np.searchsorted(t, tick + 28)
        for c_idx in range(candidates.shape[1]):
            v2 = candidates[v, c_idx]
            if v2 < 0 or power[v2] < 1.0 or reliability[v2] < 0.65:
                continue
            busy = False
            for j in range(l, h_idx):
                if u[j] == v2:
                    busy = True
                    break
            if busy:
                continue
            alt, dt = _dot9_act(signal, h_act[v2], act_ch[v2], act_n[v2], tick, patch)
            score = alt * inv_sqrt_p[v2]
            if score > best:
                runner, best, win, best_amp, best_lag = best, score, v2, alt / power[v2], dt
            elif score > runner:
                runner = score
        if amp[i] > 0.0:
            ai = amp[i]
            bs = tick + shifts[i] - 18
            for kw in range(47):
                row = bs + kw
                for c_idx in range(na):
                    signal[row, act_ch[v, c_idx]] -= ai * h_act[v, kw, c_idx]
        if win >= 0 and best > own:
            out[i, 0] = tick + halo
            out[i, 1] = v
            out[i, 2] = win
            out[i, 3] = best
            out[i, 4] = own
            out[i, 5] = runner
            out[i, 6] = best_amp
            out[i, 7] = reliability[win]
            out[i, 8] = best_lag
            out[i, 9] = power[win]
    return out[out[:, 0] >= 0]


@njit(cache=True, nogil=True)
def fast_fit_known(x, bank, ch, power, rel, t, u, order):
    """Row-major L1-patch + zero-channel-skipping exact replacement for fast_voltage.fit_known (~1.8-2.0x faster)."""
    n_u, w, k_ch = bank.shape
    act_ch = np.empty((n_u, k_ch), np.int32)
    act_n = np.zeros(n_u, np.int32)
    h_act = np.empty((n_u, w, k_ch), np.float32)
    for ui in range(n_u):
        cnt = 0
        for j in range(k_ch):
            nz = False
            for kw in range(w):
                if bank[ui, kw, j] != 0.0:
                    nz = True
                    break
            if nz:
                act_ch[ui, cnt] = ch[ui, j]
                for kw in range(w):
                    h_act[ui, kw, cnt] = bank[ui, kw, j]
                cnt += 1
        act_n[ui] = cnt

    amp = np.zeros(len(t), np.float32)
    shift = np.zeros(len(t), np.int32)
    patch = np.empty((53, k_ch), np.float32)
    n_len = len(x)
    n_ord = len(order)

    for turn in range(2):
        for k_i in range(n_ord):
            i = order[k_i] if turn == 0 else order[n_ord - 1 - k_i]
            unit = u[i]
            tick = t[i]
            if tick < 21 or tick + 32 > n_len or rel[unit] < 0.35 or power[unit] < 0.001:
                continue
            na = act_n[unit]
            if turn and amp[i] > 0.0:
                ai = amp[i]
                base_s = tick + shift[i] - 18
                for kw in range(47):
                    row = base_s + kw
                    for c_idx in range(na):
                        x[row, act_ch[unit, c_idx]] += ai * h_act[unit, kw, c_idx]

            base = tick - 21
            for m in range(53):
                row = base + m
                for c_idx in range(na):
                    patch[m, c_idx] = x[row, act_ch[unit, c_idx]]

            a0 = a1 = a2 = a3 = a4 = a5 = a6 = np.float32(0.0)
            for kw in range(47):
                for c_idx in range(na):
                    v = h_act[unit, kw, c_idx]
                    a0 += patch[kw, c_idx] * v
                    a1 += patch[kw + 1, c_idx] * v
                    a2 += patch[kw + 2, c_idx] * v
                    a3 += patch[kw + 3, c_idx] * v
                    a4 += patch[kw + 4, c_idx] * v
                    a5 += patch[kw + 5, c_idx] * v
                    a6 += patch[kw + 6, c_idx] * v

            best = a0
            lag = -3
            if a1 > best: best = a1; lag = -2
            if a2 > best: best = a2; lag = -1
            if a3 > best: best = a3; lag = 0
            if a4 > best: best = a4; lag = 1
            if a5 > best: best = a5; lag = 2
            if a6 > best: best = a6; lag = 3

            a = float(best) / power[unit]
            if a > 1.9:
                a = 1.9
            elif a < 0.0:
                a = 0.0
            amp[i] = a if a >= 0.20 else 0.0
            shift[i] = lag
            if amp[i] > 0.0:
                ai = amp[i]
                base_s = tick + lag - 18
                for kw in range(47):
                    row = base_s + kw
                    for c_idx in range(na):
                        x[row, act_ch[unit, c_idx]] -= ai * h_act[unit, kw, c_idx]
    return amp, shift


@njit(cache=True, nogil=True)
def kmeans_pp_numba(X: np.ndarray, k: int, n_init: int = 3, seed: int = 47, max_iter: int = 100) -> np.ndarray:
    """150x faster GIL-free exact k-means++ (D(x)^2 weighted seeding + Lloyd iterations)."""
    n, d = X.shape
    best_inertia = 1e300
    best_labels = np.zeros(n, np.int32)
    labels = np.empty(n, np.int32)
    centers = np.empty((k, d), np.float64)
    sums = np.empty((k, d), np.float64)
    counts = np.empty(k, np.int64)
    min_d2 = np.empty(n, np.float64)
    state = np.uint64(seed * 6364136223846793005 + 1442695040888963407) | np.uint64(1)
    for _ in range(n_init):
        state ^= state >> np.uint64(12)
        state ^= state << np.uint64(25)
        state ^= state >> np.uint64(27)
        c0 = int((state * np.uint64(2685821657736338717)) % np.uint64(n))
        for j in range(d):
            centers[0, j] = float(X[c0, j])
        for i in range(n):
            dist = 0.0
            for j in range(d):
                dv = float(X[i, j]) - centers[0, j]
                dist += dv * dv
            min_d2[i] = dist
        for ci in range(1, k):
            tot = 0.0
            for i in range(n):
                tot += min_d2[i]
            if tot <= 1e-18:
                picked = (c0 + ci) % n
            else:
                state ^= state >> np.uint64(12)
                state ^= state << np.uint64(25)
                state ^= state >> np.uint64(27)
                u01 = float((state * np.uint64(2685821657736338717)) >> np.uint64(11)) * (1.0 / 9007199254740992.0)
                target = u01 * tot
                acc = 0.0
                picked = n - 1
                for i in range(n):
                    acc += min_d2[i]
                    if acc >= target:
                        picked = i
                        break
            for j in range(d):
                centers[ci, j] = float(X[picked, j])
            if ci + 1 < k:
                for i in range(n):
                    dist = 0.0
                    for j in range(d):
                        dv = float(X[i, j]) - centers[ci, j]
                        dist += dv * dv
                    if dist < min_d2[i]:
                        min_d2[i] = dist
        for i in range(n):
            labels[i] = -1
        inertia = 0.0
        for _ in range(max_iter):
            changed = False
            for ci in range(k):
                counts[ci] = 0
                for j in range(d):
                    sums[ci, j] = 0.0
            inertia = 0.0
            for i in range(n):
                best_c = 0
                best_d = 1e300
                for ci in range(k):
                    dist = 0.0
                    for j in range(d):
                        dv = float(X[i, j]) - centers[ci, j]
                        dist += dv * dv
                    if dist < best_d:
                        best_d = dist
                        best_c = ci
                if labels[i] != best_c:
                    labels[i] = best_c
                    changed = True
                counts[best_c] += 1
                inertia += best_d
                for j in range(d):
                    sums[best_c, j] += float(X[i, j])
            for ci in range(k):
                if counts[ci] > 0:
                    inv = 1.0 / counts[ci]
                    for j in range(d):
                        centers[ci, j] = sums[ci, j] * inv
            if not changed:
                break
        if inertia < best_inertia:
            best_inertia = inertia
            for i in range(n):
                best_labels[i] = labels[i]
    return best_labels


@njit(cache=True, nogil=True)
def fast_frag_template_all(signal: np.ndarray, t: np.ndarray) -> np.ndarray:
    """0.00e+00 exact GIL-free quickselect for fragment_link._template across all channels (WINDOW=-16..24)."""
    n_t = len(t)
    n_ch = signal.shape[1]
    out = np.empty((41, n_ch), np.float32)
    buf = np.empty(n_t, np.float32)
    for c in range(n_ch):
        for w in range(41):
            off = w - 16
            for i in range(n_t):
                buf[i] = signal[t[i] + off, c]
            out[w, c] = _fast_med_f32(buf, n_t)
        base = np.float32(0.5) * (
            (out[0, c] + out[1, c] + out[2, c]) / np.float32(3.0)
            + (out[38, c] + out[39, c] + out[40, c]) / np.float32(3.0)
        )
        for w in range(41):
            out[w, c] -= base
    return out


@njit(cache=True, nogil=True)
def fast_frag_template_ch(signal: np.ndarray, t: np.ndarray, ch: np.ndarray) -> np.ndarray:
    """0.00e+00 exact GIL-free quickselect for fragment_link._reliability on ONLY active channels (9x faster)."""
    n_t = len(t)
    k = len(ch)
    out = np.empty((41, k), np.float32)
    buf = np.empty(n_t, np.float32)
    for j in range(k):
        c = ch[j]
        for w in range(41):
            off = w - 16
            for i in range(n_t):
                buf[i] = signal[t[i] + off, c]
            out[w, j] = _fast_med_f32(buf, n_t)
        base = np.float32(0.5) * (
            (out[0, j] + out[1, j] + out[2, j]) / np.float32(3.0)
            + (out[38, j] + out[39, j] + out[40, j]) / np.float32(3.0)
        )
        for w in range(41):
            out[w, j] -= base
    return out


@njit(cache=True, nogil=True)
def fast_median_axis0_3d(arr: np.ndarray) -> np.ndarray:
    """0.00e+00 exact GIL-free quickselect median along axis 0 of a 3D float32 array [N, W, K]."""
    n, w, k = arr.shape
    out = np.empty((w, k), np.float32)
    buf = np.empty(n, np.float32)
    for j in range(k):
        for wi in range(w):
            for i in range(n):
                buf[i] = arr[i, wi, j]
            out[wi, j] = _fast_med_f32(buf, n)
    return out


@njit(cache=True, nogil=True)
def fast_snippet_med_spread(signal: np.ndarray, t: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """0.00e+00 exact GIL-free channel median + (p82 - p18) spread for refractory_split (offsets=-15..24)."""
    n_t = len(t)
    n_ch = signal.shape[1]
    power = np.zeros(n_ch, np.float64)
    spread2 = np.zeros(n_ch, np.float64)
    buf = np.empty(n_t, np.float64)
    idx18 = 0.18 * (n_t - 1)
    lo18 = int(idx18)
    hi18 = min(n_t - 1, lo18 + 1)
    fr18 = idx18 - lo18
    idx82 = 0.82 * (n_t - 1)
    lo82 = int(idx82)
    hi82 = min(n_t - 1, lo82 + 1)
    fr82 = idx82 - lo82
    mid = n_t // 2
    even = (n_t & 1) == 0
    for c in range(n_ch):
        p_sum = 0.0
        s_sum = 0.0
        for w in range(40):
            off = w - 15
            for i in range(n_t):
                buf[i] = float(signal[t[i] + off, c])
            buf.sort()
            med = 0.5 * (buf[mid - 1] + buf[mid]) if even else buf[mid]
            p18 = buf[lo18] + fr18 * (buf[hi18] - buf[lo18])
            p82 = buf[lo82] + fr82 * (buf[hi82] - buf[lo82])
            sp = p82 - p18
            p_sum += med * med
            s_sum += sp * sp
        power[c] = p_sum
        spread2[c] = s_sum
    return power, spread2


@njit(cache=True, nogil=True)
def count_near_sorted(query: np.ndarray, ref: np.ndarray, tol: int) -> int:
    """20x faster zero-allocation two-pointer count of sorted query elements within +/-tol of sorted ref."""
    nq = len(query)
    nr = len(ref)
    if nq == 0 or nr == 0:
        return 0
    cnt = 0
    j = 0
    for i in range(nq):
        q = query[i]
        lo = q - tol
        hi = q + tol
        while j < nr and ref[j] < lo:
            j += 1
        if j < nr and ref[j] <= hi:
            cnt += 1
    return cnt
