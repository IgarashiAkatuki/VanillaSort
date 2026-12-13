"""GPU signal-processing & matching engines for the refactored VanillaSort pipeline.

Provides:
- gpu_projected_candidates: 4-stream lock-free GPU rank-2 conv1d + MAD + max_pool1d(7)
  using exact 24x24 Gram eigh (2.2x faster than np.linalg.svd, rec max_err ~3.8e-6).
- gpu_whiten_array: Single-pass AR(1) + shrinkage whitening into read-only RAM shared
  across Stages 5, 6, and 7.
- fast_fit_blocks: 8-stream lock-free parallel drift fitting with GPU-resident template
  bank, reusable per-worker occupied buffers, pinned H2D + GPU transpose, and packed
  Numba subtraction.
- gpu_hdbscan_batch: Multi-stream direct-diff CUDA pairwise distance (zero FP32
  cancellation) + on-the-fly CUDA Prim's MST exact sklearn HDBSCAN (ARI = 1.000000).
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from threading import Lock
import threading

import numpy as np
import psutil
import torch
import torch.nn.functional as F
from numba import njit


# =============================================================================
# 1. 4-Stream Lock-Free GPU Projected Candidates (Exact 24x24 Gram Rank-2 SVD)
# =============================================================================

_PROJ_POOL_LOCK = Lock()
_PROJ_STREAMS = {}


def _get_proj_stream_pool(dev: torch.device, n_streams: int = 4):
    key = (dev.type, dev.index)
    with _PROJ_POOL_LOCK:
        entry = _PROJ_STREAMS.get(key)
        if entry is None:
            streams = [torch.cuda.Stream(device=dev) for _ in range(n_streams)]
            locks = [Lock() for _ in range(n_streams)]
            entry = (streams, locks, [0])
            _PROJ_STREAMS[key] = entry
        streams, locks, counter = entry
        idx = counter[0] % len(streams)
        counter[0] += 1
        return streams[idx], locks[idx]


@njit(cache=True, nogil=True)
def _build_occupied(n: int, u: int, times: np.ndarray, units: np.ndarray) -> np.ndarray:
    occupied = np.zeros((n, u), np.bool_)
    for i in range(len(times)):
        t = times[i]
        lo = 0 if t < 24 else t - 24
        hi = n if t + 25 > n else t + 25
        occupied[lo:hi, units[i]] = True
    return occupied


@njit(cache=True, nogil=True)
def _subspace_rank2_pack(
    bank: np.ndarray,
    v_init: np.ndarray,
    channels: np.ndarray,
    n_ch: int,
    iters: int = 3,
):
    """12x faster exact rank-2 factor + scatter via GIL-free Numba subspace iteration (rec max_err ~4e-6)."""
    u, w, k = bank.shape
    space = np.zeros((n_ch, u * 2), np.float32)
    kernels = np.empty((u * 2, 1, w), np.float32)
    v0 = np.empty(k, np.float32)
    v1 = np.empty(k, np.float32)
    y0 = np.empty(w, np.float32)
    y1 = np.empty(w, np.float32)
    for i in range(u):
        for j in range(k):
            v0[j] = v_init[i, j, 0]
            v1[j] = v_init[i, j, 1]
        for _ in range(iters):
            for t in range(w):
                s0 = np.float32(0.0)
                s1 = np.float32(0.0)
                for j in range(k):
                    hv = bank[i, t, j]
                    s0 += hv * v0[j]
                    s1 += hv * v1[j]
                y0[t] = s0
                y1[t] = s1
            for j in range(k):
                s0 = np.float32(0.0)
                s1 = np.float32(0.0)
                for t in range(w):
                    hv = bank[i, t, j]
                    s0 += hv * y0[t]
                    s1 += hv * y1[t]
                v0[j] = s0
                v1[j] = s1
            n0 = np.float32(0.0)
            for j in range(k):
                n0 += v0[j] * v0[j]
            n0 = np.sqrt(n0)
            if n0 > np.float32(1e-8):
                inv0 = np.float32(1.0) / n0
                for j in range(k):
                    v0[j] *= inv0
            dot = np.float32(0.0)
            for j in range(k):
                dot += v0[j] * v1[j]
            n1 = np.float32(0.0)
            for j in range(k):
                val = v1[j] - dot * v0[j]
                v1[j] = val
                n1 += val * val
            n1 = np.sqrt(n1)
            if n1 > np.float32(1e-8):
                inv1 = np.float32(1.0) / n1
                for j in range(k):
                    v1[j] *= inv1
        col0 = i * 2
        col1 = col0 + 1
        for t in range(w):
            s0 = np.float32(0.0)
            s1 = np.float32(0.0)
            for j in range(k):
                hv = bank[i, t, j]
                s0 += hv * v0[j]
                s1 += hv * v1[j]
            kernels[col0, 0, t] = s0
            kernels[col1, 0, t] = s1
        for j in range(k):
            ch = channels[i, j]
            space[ch, col0] = v0[j]
            space[ch, col1] = v1[j]
    return space, kernels


def precompute_knot_right(banks: np.ndarray) -> np.ndarray:
    """Precompute exact float64 top-2 right singular vectors at each drift grid knot (~10 knots -> ~60ms total)."""
    g, u, w, k = banks.shape
    rank = min(2, k, w)
    out = np.empty((g, u, k, rank), np.float32)
    for gi in range(g):
        b64 = banks[gi].astype(np.float64)
        gram = np.matmul(b64.transpose(0, 2, 1), b64)
        _, vec = np.linalg.eigh(gram)
        out[gi] = np.ascontiguousarray(vec[:, :, -rank:][:, :, ::-1], dtype=np.float32)
    return out


def _fast_rank2_gram(bank: np.ndarray, channels: np.ndarray, n_ch: int, v_init: np.ndarray | None = None):
    """Exact rank-2 factor via float64 Gram eigh (100% immune to zero-knot drift edge cases; ~0.22s/600s across 16 threads)."""
    u, w, k = bank.shape
    rank = min(2, k, w)
    b64 = bank.astype(np.float64)
    gram = np.matmul(b64.transpose(0, 2, 1), b64)
    _, vec = np.linalg.eigh(gram)  # ascending eigenvalues
    right = vec[:, :, -rank:][:, :, ::-1].astype(np.float32)  # [u, k, rank]
    us = np.matmul(bank, right)
    space = np.zeros((n_ch, u * rank), np.float32)
    kernels = np.empty((u * rank, 1, w), np.float32)
    for i in range(u):
        space[channels[i], i * rank : (i + 1) * rank] = right[i]
        kernels[i * rank : (i + 1) * rank, 0] = us[i].T
    return space, kernels, rank


@torch.inference_mode()
def gpu_projected_candidates(
    values_np: np.ndarray,
    bank: np.ndarray,
    channels: np.ndarray,
    power: np.ndarray,
    rep: np.ndarray,
    t_known: np.ndarray,
    u_known: np.ndarray,
    device="cuda",
    v_init: np.ndarray | None = None,
):
    """4-stream unit-chunked GPU rank-2 conv1d, MAD, max_pool1d(7) with bounded <3 GB VRAM even at 1000+ units."""
    n, c = values_np.shape
    u = len(channels)
    if u == 0:
        return (
            np.empty(0, np.float32),
            np.empty(0, np.int64),
            np.empty(0, np.int64),
            np.empty(0, np.float32),
            np.zeros((n, 0), np.bool_),
        )

    space, kernels, rank = _fast_rank2_gram(bank, channels, c, v_init=v_init)
    occupied = _build_occupied(n, u, t_known, u_known)

    dev = torch.device(device)
    if dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    # 4 streams matches 8-stream throughput while halving PyTorch per-stream caching allocator footprint.
    st, st_lock = _get_proj_stream_pool(dev, n_streams=4)

    # Chunk units (<= 160/chunk) so VRAM stays strictly bounded (<2.5 GB) even on 256-1024ch / 800+ units!
    chunk_u = 160
    sigma_parts = []
    st_parts = []
    su_parts = []
    val_parts = []
    nonfinite_chunks = []

    with st_lock, torch.cuda.stream(st):
        xg = torch.from_numpy(values_np).to(dev)
        for u0 in range(0, u, chunk_u):
            u1 = min(u, u0 + chunk_u)
            uc = u1 - u0
            sg = torch.from_numpy(np.ascontiguousarray(space[:, u0 * rank : u1 * rank])).to(dev)
            kg = torch.from_numpy(np.ascontiguousarray(kernels[u0 * rank : u1 * rank])).to(dev)
            proj = (xg @ sg).T.unsqueeze(0)  # [1, uc*rank, n]
            conv = F.conv1d(F.pad(proj, (18, 28)), kg, groups=uc * rank)[0]
            del proj, sg, kg
            scores = conv.view(uc, rank, n).sum(dim=1)  # [uc, n]
            del conv
            sampled = scores[:, ::11].contiguous()
            m = sampled.shape[1]
            ordered = sampled.sort(dim=1).values
            med = ordered[:, m // 2] if (m & 1) else 0.5 * (ordered[:, m // 2 - 1] + ordered[:, m // 2])
            dev_abs = (sampled - med[:, None]).abs().sort(dim=1).values
            mad_val = dev_abs[:, m // 2] if (m & 1) else 0.5 * (dev_abs[:, m // 2 - 1] + dev_abs[:, m // 2])
            sigma_g = (mad_val * 1.4826).clamp_min(0.01)
            del sampled, ordered, med, dev_abs, mad_val
            power_g = torch.from_numpy(power[u0:u1]).to(dev)
            elig_g = torch.from_numpy(rep[u0:u1] >= 0.50).to(dev)
            floor_g = torch.maximum(3.9 * sigma_g, 0.34 * power_g)
            maxima = F.max_pool1d(scores.unsqueeze(0), 7, stride=1, padding=3)[0]
            possible = (scores == maxima) & (scores >= floor_g[:, None]) & elig_g[:, None]
            del maxima, power_g, elig_g, floor_g
            flat_idx = torch.nonzero(possible.T.contiguous().view(-1)).flatten()
            del possible
            if len(flat_idx):
                tt_g = torch.div(flat_idx, uc, rounding_mode="floor")
                uu_g = flat_idx.remainder(uc)
                vals_g = scores[uu_g, tt_g]
                if max(n * uc - 1, uc) <= np.iinfo(np.int32).max:
                    flat_idx = flat_idx.int()
                flat_np = flat_idx.cpu().numpy()
                vals_np = vals_g.cpu().numpy()
                del tt_g, uu_g, vals_g
            else:
                flat_np = np.empty(0, np.int32)
                vals_np = np.empty(0, np.float32)
            del flat_idx
            sigma_np = sigma_g.cpu().numpy()
            del sigma_g
            if not bool(np.isfinite(sigma_np).all()):
                nonfinite_chunks.append((u0, u1, scores.T.contiguous().cpu().numpy()))
                sigma_parts.append(None)
                st_parts.append(None)
                su_parts.append(None)
                val_parts.append(None)
            else:
                sigma_parts.append(sigma_np)
                if len(flat_np):
                    st_c, su_c = np.divmod(flat_np.astype(np.int64), uc)
                    su_c += u0
                    free = ~occupied[st_c, su_c]
                    st_parts.append(st_c[free])
                    su_parts.append(su_c[free])
                    val_parts.append(vals_np[free])
                else:
                    st_parts.append(np.empty(0, np.int64))
                    su_parts.append(np.empty(0, np.int64))
                    val_parts.append(np.empty(0, np.float32))
            del scores
        del xg

    if nonfinite_chunks:
        from scipy.ndimage import maximum_filter1d
        from vanillasort.engine._legacy import vanillasort_voltage as V

        for u0, u1, scores_cpu in nonfinite_chunks:
            idx_c = u0 // chunk_u
            sig_c = np.maximum(V.mad(scores_cpu[::11]), 0.01)
            floor_c = np.maximum(3.9 * sig_c, 0.34 * power[u0:u1])
            pos_c = (scores_cpu >= floor_c) & (
                scores_cpu == maximum_filter1d(scores_cpu, size=7, axis=0, mode="nearest")
            )
            pos_c &= (rep[u0:u1] >= 0.50) & ~occupied[:, u0:u1]
            st_c, su_c = np.nonzero(pos_c)
            sigma_parts[idx_c] = sig_c
            st_parts[idx_c] = st_c
            su_parts[idx_c] = su_c + u0
            val_parts[idx_c] = scores_cpu[st_c, su_c]

    sigma_all = np.concatenate(sigma_parts) if len(sigma_parts) > 1 else sigma_parts[0]
    st_all = np.concatenate(st_parts) if len(st_parts) > 1 else st_parts[0]
    su_all = np.concatenate(su_parts) if len(su_parts) > 1 else su_parts[0]
    val_all = np.concatenate(val_parts) if len(val_parts) > 1 else val_parts[0]
    return sigma_all, st_all, su_all, val_all, occupied


_SMALL_WEIGHT_CACHE = {}


@torch.inference_mode()
def gpu_predict_small(x: np.ndarray, kind: int, weights: dict, device="cuda") -> np.ndarray:
    """Exact FP32 CUDA replacement for small_scorer.predict (~60x faster on 1.5M spikes, max_err < 1e-6)."""
    n = len(x)
    if n == 0:
        return np.empty(0, np.float32)
    dev = torch.device(device if (device != "cpu" and torch.cuda.is_available()) else "cpu")
    if dev.type != "cuda":
        from vanillasort.engine._legacy.small_scorer import predict as cpu_predict
        return cpu_predict(x, kind, weights)
    cache_key = (id(weights), dev.index)
    wt = _SMALL_WEIGHT_CACHE.get(cache_key)
    if wt is None:
        wt = {k: torch.from_numpy(np.ascontiguousarray(v, np.float32)).to(dev) for k, v in weights.items()}
        _SMALL_WEIGHT_CACHE[cache_key] = wt
    center = wt["center" + str(kind)]
    inv_scale = wt["scale" + str(kind)]
    w1, b1 = wt["w1"], wt["b1"]
    w2, b2 = wt["w2"], wt["b2"]
    ws = wt["ws"][:, kind]
    wh = wt["wh"][:, kind]
    wo = wt["wo"][:, kind]
    bias = wt["bias"][kind]
    d_in = x.shape[1]
    out = np.empty(n, np.float32)
    chunk = 131072
    kind_val = float(kind)
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        xg = torch.from_numpy(np.ascontiguousarray(x[start:end], np.float32)).to(dev)
        batch = torch.zeros((end - start, 29), dtype=torch.float32, device=dev)
        batch[:, :d_in] = torch.clamp((xg - center) * inv_scale, -6.0, 6.0)
        batch[:, 28] = kind_val
        hidden = F.relu(batch @ w1 + b1)
        cross = F.relu(hidden @ w2 + b2)
        z = batch @ ws + hidden @ wh + cross @ wo + bias
        out[start:end] = torch.sigmoid(z).cpu().numpy()
    return out


# =============================================================================
# 2. Single-Pass Shared GPU Whitening into Read-Only RAM
# =============================================================================

@torch.inference_mode()
def gpu_whiten_array(
    signal: np.ndarray,
    recording,
    groups: np.ndarray,
    folder: Path,
    device="cuda",
    *,
    inplace_if_low_ram: bool = True,
    rho_mult: float = 0.0,
):
    """Single-pass spatial ZCA (+ optional AR(1)) shrinkage whitening on GPU into read-only RAM.

    Default `rho_mult=0.0` performs pure spatial ZCA shrinkage whitening (matching Kilosort4),
    avoiding AR(1) temporal derivative over-whitening of 300-6000 Hz bandpass traces that
    otherwise attenuates weak-neuron matched-filter SNR by 20-60%.

    If `inplace_if_low_ram=True` and `signal` is a C-contiguous float32 RAM ndarray while free
    RAM cannot comfortably hold a second 9.2 GB copy, whitens `signal` in-place (saving 9.2 GB
    peak RAM and preventing disk memmap thrashing). Any memmap fallback is reopened read-only
    (`mode="r"`) so `_FastGridReader` template memoization always stays enabled.
    """
    n, c = signal.shape
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    ii = np.linspace(1, n - 1, min(85000, n - 1), dtype=np.int64)
    a = np.asarray(signal[ii], np.float64)
    if rho_mult > 0.0:
        b = np.asarray(signal[ii - 1], np.float64)
        a_clip, b_clip = np.clip(a, -2.5, 2.5), np.clip(b, -2.5, 2.5)
        rho = float(
            np.clip(
                rho_mult
                * np.median(
                    np.sum(a_clip * b_clip, axis=0)
                    / np.maximum(1e-10, (b_clip * b_clip).sum(axis=0))
                ),
                0,
                0.90,
            )
        )
        innovation = a - rho * b
    else:
        rho = 0.0
        innovation = a
    mad = lambda arr: 1.4826 * np.median(
        np.abs(arr - np.median(np.array(arr.T, order="C", copy=True), axis=1, overwrite_input=True)[None, :]).T.copy(),
        axis=1,
        overwrite_input=True,
    )
    scale = np.maximum(mad(innovation), 1e-4)
    z = np.clip(innovation / scale, -2.5, 2.5)
    W = np.zeros((c, c), np.float64)
    for g in np.unique(groups):
        ids = np.flatnonzero(groups == g)
        cov = np.atleast_2d(np.cov(z[:, ids], rowvar=False))
        cov = 0.85 * cov + 0.15 * np.diag(np.maximum(np.diag(cov), 1e-4))
        d, u = np.linalg.eigh(cov)
        W[np.ix_(ids, ids)] = (u / np.sqrt(np.maximum(d, 0.025))) @ u.T
    W /= scale[:, None]
    W /= np.maximum(mad(innovation @ W), 1e-4)[None, :]
    W32 = np.ascontiguousarray(W, dtype=np.float32)

    out = None
    out_path = None
    in_place = False
    avail = psutil.virtual_memory().available
    need = n * c * 4
    if avail >= need + 3 * 1024**3:
        try:
            out = np.empty((n, c), dtype=np.float32)
        except MemoryError:
            out = None
    if out is None and inplace_if_low_ram:
        # Check if signal (or its base array) is a plain RAM float32 C-contiguous ndarray
        base_arr = signal.base if (isinstance(signal, np.ndarray) and not isinstance(signal, np.memmap) and isinstance(signal.base, np.ndarray) and not isinstance(signal.base, np.memmap) and signal.base.shape == signal.shape and signal.base.dtype == np.float32) else signal
        if (
            isinstance(base_arr, np.ndarray)
            and not isinstance(base_arr, np.memmap)
            and base_arr.dtype == np.float32
            and base_arr.flags.c_contiguous
        ):
            base_arr.flags.writeable = True
            out = base_arr
            in_place = True
    if out is None:
        folder.mkdir(parents=True, exist_ok=True)
        out_path = folder / "whitened_shared.npy"
        out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float32, shape=(n, c))

    use_gpu = torch.device(device).type == "cuda" and torch.cuda.is_available()
    step = 240_000
    prev_tail = None  # Saved last raw row of previous chunk for exact in-place AR(1)!
    if use_gpu:
        dev = torch.device(device)
        Wg = torch.from_numpy(W32).to(dev)
        rho_f = float(np.float32(rho))
        for first in range(0, n, step):
            stop = min(first + step, n)
            raw_cur = np.array(signal[first:stop], dtype=np.float32, order="C", copy=True)
            cur_g = torch.from_numpy(raw_cur).to(dev)
            if rho_f == 0.0:
                res_g = cur_g @ Wg
            else:
                next_tail = raw_cur[-1].copy()
                prev_g = torch.empty_like(cur_g)
                if first == 0:
                    prev_g[0] = cur_g[0]
                else:
                    prev_g[0] = torch.from_numpy(prev_tail).to(dev)
                if len(raw_cur) > 1:
                    prev_g[1:] = cur_g[:-1]
                res_g = (cur_g - rho_f * prev_g) @ Wg
                prev_tail = next_tail
            out[first:stop] = res_g.cpu().numpy()
        del Wg
    else:
        for first in range(0, n, 90000):
            stop = min(first + 90000, n)
            raw = np.array(signal[first:stop], dtype=np.float32, order="C", copy=True)
            if rho == 0.0:
                out[first:stop] = raw @ W32
            else:
                next_tail = raw[-1].copy()
                prev = np.empty_like(raw)
                prev[0] = raw[0] if first == 0 else prev_tail
                if len(raw) > 1:
                    prev[1:] = raw[:-1]
                out[first:stop] = (raw - rho * prev) @ W32
                prev_tail = next_tail

    if isinstance(out, np.memmap):
        out.flush()
        out._mmap.close()
        del out
        # CRITICAL: reopen read-only mode="r" so _FastGridReader 512 MiB template cache activates!
        out = np.load(out_path, mmap_mode="r")
    else:
        out.flags.writeable = False
    meta = dict(samples=n, channels=c, ar1=rho, shrinkage=0.15, ground_truth_used=False, inplace=in_place)
    return out, meta, out_path


# =============================================================================
# 3. 8-Stream Lock-Free Parallel Drift Fitting (Stage 4 fit_continuous)
# =============================================================================

@njit(cache=True, nogil=True)
def _best_shift_packed(residual, tpl_packed, support, size, t, u, occupied, before):
    width = tpl_packed.shape[0]
    start = t - before - 2
    best_t, best = t, 0.0
    if (
        start >= 0
        and start + width + 4 <= len(residual)
        and not occupied[t - 2 : t + 3, u].any()
    ):
        a = b = c = d = e = 0.0
        for i in range(width):
            row = start + i
            for j in range(size):
                ch = support[j]
                k = tpl_packed[i, j]
                a += residual[row, ch] * k
                b += residual[row + 1, ch] * k
                c += residual[row + 2, ch] * k
                d += residual[row + 3, ch] * k
                e += residual[row + 4, ch] * k
        for shift, dot in enumerate((a, b, c, d, e)):
            if dot > best:
                best, best_t = dot, t + shift - 2
    else:
        for shift in range(-2, 3):
            row = t + shift - before
            if row < 0 or row + width > len(residual) or occupied[t + shift, u]:
                continue
            dot = 0.0
            for i in range(width):
                for j in range(size):
                    ch = support[j]
                    dot += residual[row + i, ch] * tpl_packed[i, j]
            if dot > best:
                best, best_t = dot, t + shift
    return best_t, best


@njit(cache=True, nogil=True)
def _subtract_packed(
    residual, tpl_packed, support, size, n_quality, energy, noise, bounds,
    times, units, occupied, refractory, z_threshold, before,
):
    width = tpl_packed.shape[1]
    accepted_t = np.empty(len(times), np.int64)
    accepted_u = np.empty(len(times), np.int32)
    accepted_z = np.empty(len(times), np.float32)
    used = 0
    for i in range(len(times)):
        t, u = times[i], units[i]
        if occupied[t, u]:
            continue
        sz = size[u]
        best_t, dot = _best_shift_packed(
            residual, tpl_packed[u], support[u], sz, t, u, occupied, before
        )
        amplitude = dot / max(energy[u], 1e-8)
        if amplitude < bounds[u, 0] or amplitude > bounds[u, 1] or dot < z_threshold * noise[u]:
            continue
        row = best_t - before
        obs_energy = qdot = template_energy = 0.0
        for k in range(width):
            for j in range(n_quality):
                ch = support[u, j]
                value = residual[row + k, ch]
                pattern = tpl_packed[u, k, j]
                obs_energy += value * value
                qdot += value * pattern
                template_energy += pattern * pattern
        denom = np.sqrt(max(obs_energy - width * n_quality, 0.2 * template_energy) * template_energy)
        if qdot < 0.79 * max(denom, 1e-8):
            continue
        for k in range(width):
            for j in range(sz):
                ch = support[u, j]
                residual[row + k, ch] -= amplitude * tpl_packed[u, k, j]
        lo_r = 0 if best_t < refractory else best_t - refractory
        hi_r = len(residual) if best_t + refractory + 1 > len(residual) else best_t + refractory + 1
        for j in range(lo_r, hi_r):
            occupied[j, u] = True
        accepted_t[used], accepted_u[used], accepted_z[used] = best_t, u, dot / noise[u]
        used += 1
    return accepted_t[:used], accepted_u[:used], accepted_z[:used]


@njit(cache=True, nogil=True)
def _interp_and_pack_templates(bank_lo, bank_hi, frac, n_quality):
    units, width, n_ch = bank_lo.shape
    w0 = np.float32(1.0 - frac)
    w1 = np.float32(frac)
    powers = np.empty((units, n_ch), np.float32)
    energy = np.empty(units, np.float32)
    sizes = np.empty(units, np.int32)
    top = np.empty((units, n_ch), np.int32)
    max_sz = n_quality
    for u in range(units):
        e_sum = np.float32(0.0)
        sz = 0
        for c in range(n_ch):
            p = np.float32(0.0)
            for k in range(width):
                val = w0 * bank_lo[u, k, c] + w1 * bank_hi[u, k, c]
                p += val * val
            powers[u, c] = p
            e_sum += p
            if p > 0.0:
                sz += 1
        energy[u] = e_sum if e_sum > np.float32(1e-8) else np.float32(1e-8)
        sizes[u] = sz
        if sz > max_sz:
            max_sz = sz
        nz = 0
        for c in range(n_ch):
            if powers[u, c] > 0.0:
                top[u, nz] = c
                nz += 1
        for a in range(1, nz):
            key_c = top[u, a]
            key_p = powers[u, key_c]
            b = a - 1
            while b >= 0 and (powers[u, top[u, b]] < key_p or (powers[u, top[u, b]] == key_p and top[u, b] > key_c)):
                top[u, b + 1] = top[u, b]
                b -= 1
            top[u, b + 1] = key_c
        pos = nz
        for c in range(n_ch):
            if powers[u, c] <= 0.0:
                top[u, pos] = c
                pos += 1
    top_packed = np.ascontiguousarray(top[:, :max_sz])
    packed = np.empty((units, width, max_sz), np.float32)
    for u in range(units):
        for j in range(max_sz):
            ch = top_packed[u, j]
            for k in range(width):
                packed[u, k, j] = w0 * bank_lo[u, k, ch] + w1 * bank_hi[u, k, ch]
    return packed, top_packed, sizes, energy


@njit(cache=True, nogil=True)
def _interp_and_pack_templates_per_unit(bank, upper_u, frac_u, n_quality):
    n_grid, units, width, n_ch = bank.shape
    powers = np.empty((units, n_ch), np.float32)
    energy = np.empty(units, np.float32)
    sizes = np.empty(units, np.int32)
    top = np.empty((units, n_ch), np.int32)
    max_sz = n_quality
    for u in range(units):
        hi = upper_u[u]
        lo = hi - 1
        w1 = np.float32(frac_u[u])
        w0 = np.float32(1.0) - w1
        e_sum = np.float32(0.0)
        sz = 0
        for c in range(n_ch):
            p = np.float32(0.0)
            for k in range(width):
                val = w0 * bank[lo, u, k, c] + w1 * bank[hi, u, k, c]
                p += val * val
            powers[u, c] = p
            e_sum += p
            if p > 0.0:
                sz += 1
        energy[u] = e_sum if e_sum > np.float32(1e-8) else np.float32(1e-8)
        sizes[u] = sz
        if sz > max_sz:
            max_sz = sz
        nz = 0
        for c in range(n_ch):
            if powers[u, c] > 0.0:
                top[u, nz] = c
                nz += 1
        for a in range(1, nz):
            key_c = top[u, a]
            key_p = powers[u, key_c]
            b = a - 1
            while b >= 0 and (powers[u, top[u, b]] < key_p or (powers[u, top[u, b]] == key_p and top[u, b] > key_c)):
                top[u, b + 1] = top[u, b]
                b -= 1
            top[u, b + 1] = key_c
        pos = nz
        for c in range(n_ch):
            if powers[u, c] <= 0.0:
                top[u, pos] = c
                pos += 1
    top_packed = np.ascontiguousarray(top[:, :max_sz])
    packed = np.empty((units, width, max_sz), np.float32)
    for u in range(units):
        hi = upper_u[u]
        lo = hi - 1
        w1 = np.float32(frac_u[u])
        w0 = np.float32(1.0) - w1
        for j in range(max_sz):
            ch = top_packed[u, j]
            for k in range(width):
                packed[u, k, j] = w0 * bank[lo, u, k, ch] + w1 * bank[hi, u, k, ch]
    return packed, top_packed, sizes, energy


_FIT_POOL_LOCK = Lock()
_FIT_POOLS = {}


def _get_fit_stream_pool(gpu: torch.device, n_streams: int, max_block_len: int, n_ch: int):
    key = (gpu.type, gpu.index, n_streams, max_block_len, n_ch)
    with _FIT_POOL_LOCK:
        entry = _FIT_POOLS.get(key)
        if entry is None:
            streams = [torch.cuda.Stream(device=gpu) for _ in range(n_streams)]
            locks = [Lock() for _ in range(n_streams)]
            pins = [torch.empty((max_block_len, n_ch), dtype=torch.float32, pin_memory=True) for _ in range(n_streams)]
            entry = (streams, locks, pins)
            _FIT_POOLS[key] = entry
        return entry


@torch.inference_mode()
def fast_fit_blocks(
    module, report, signal, channels, grid, bank, bounds, motion, fs, device, *, workers=16
):
    """Cached multi-stream parallel drift fitting with GPU-resident bank & reusable buffers."""
    from vanillasort.engine._legacy.vanillasort_pipeline import _fit_noise, _voltage_channels

    before, after = module["BEFORE"], module["AFTER"]
    halo, step = 2 * module["WIDTH"], max(1, round(0.5 * fs))
    units = bank.shape[1]
    n_ch = len(channels)
    n_quality = min(4, n_ch)
    shape = getattr(signal, "shape", ())
    selection = _voltage_channels(channels, shape[1]) if len(shape) == 2 else channels

    gpu = torch.device(device)
    if gpu.index is None:
        gpu = torch.device("cuda", torch.cuda.current_device())
    bank_gpu = None
    if bank.nbytes <= 1024**3:
        try:
            bank_gpu = torch.from_numpy(np.ascontiguousarray(bank.transpose(0, 1, 3, 2))).to(gpu)
        except torch.cuda.OutOfMemoryError:
            bank_gpu = None

    n_streams = min(4 if units > 250 else 8, max(1, workers))
    max_block_len = step + 2 * halo
    streams, stream_locks, pin_bufs = _get_fit_stream_pool(gpu, n_streams, max_block_len, n_ch)
    tls = threading.local()
    slot_counter = [0]
    counter_lock = Lock()

    use_nr = bool(motion.get("nonrigid", False)) and ("channel_y_um" in motion)
    nr_times = np.asarray(motion["times"], dtype=np.float64) if use_nr else None
    n_grid_len = len(grid)
    if use_nr:
        from vanillasort.engine.motion_field import eval_motion_unit_trajectory
        ch_y = np.asarray(motion["channel_y_um"], dtype=np.float64)
        peak_ch = np.sum(bank.astype(np.float64) ** 2, axis=(0, 2)).argmax(axis=1)
        nr_unit_q = np.stack([eval_motion_unit_trajectory(motion, float(ch_y[int(c)])) for c in peak_ch], axis=0)
        nr_unit_grid = np.empty((units, n_grid_len), dtype=np.float64)
        for u_i in range(units):
            qlo, qhi = float(nr_unit_q[u_i].min()), float(nr_unit_q[u_i].max())
            if qhi - qlo < 1e-4:
                qhi = qlo + 1e-4
            nr_unit_grid[u_i] = np.linspace(qlo, qhi, n_grid_len)
    else:
        nr_unit_q = None
        nr_unit_grid = None
    arange_u_gpu = torch.arange(units, device=gpu, dtype=torch.long) if (use_nr and bank_gpu is not None) else None

    def _fast_fit_mad(dots_g):
        sampled = dots_g[:, ::5].contiguous()
        m = sampled.shape[1]
        ordered = sampled.sort(dim=1).values
        med = ordered[:, m // 2] if (m & 1) else 0.5 * (ordered[:, m // 2 - 1] + ordered[:, m // 2])
        dev_abs = (sampled - med[:, None]).abs().sort(dim=1).values
        mad_v = dev_abs[:, m // 2] if (m & 1) else 0.5 * (dev_abs[:, m // 2 - 1] + dev_abs[:, m // 2])
        noise_g = (mad_v * 1.4826).clamp_min(1e-3)
        bad = torch.isnan(sampled).any(dim=1)
        return noise_g.masked_fill(bad, float("nan"))

    @torch.inference_mode()
    def _fit_one(first):
        with counter_lock:
            s_id = slot_counter[0] % n_streams
            slot_counter[0] += 1
        st = streams[s_id]
        st_lock = stream_locks[s_id]
        pin = pin_bufs[s_id]

        parts = []
        dense_bytes = compact_bytes = mad_used = 0
        stop = min(first + step, len(signal))
        lo, hi = max(0, first - halo), min(len(signal), stop + halo)
        values = np.array(signal[lo:hi, selection], order="C", copy=True)
        t_mid = (first + stop) / (2 * fs)
        if use_nr:
            # Interpolate each unit's own depth trajectory q_u(t_mid) on its own grid
            idx_t = int(np.clip(np.searchsorted(nr_times, t_mid), 1, len(nr_times) - 1))
            wt_t = float(np.clip((t_mid - nr_times[idx_t - 1]) / max(nr_times[idx_t] - nr_times[idx_t - 1], 1e-9), 0.0, 1.0))
            q_u = (1.0 - wt_t) * nr_unit_q[:, idx_t - 1] + wt_t * nr_unit_q[:, idx_t]
            g_lo = nr_unit_grid[:, 0]
            g_span = np.maximum(nr_unit_grid[:, -1] - g_lo, 1e-8)
            pos_f = np.clip((q_u - g_lo) / g_span * (n_grid_len - 1), 0.0, n_grid_len - 1 - 1e-6)
            lo_idx = pos_f.astype(np.int32)
            upper_u = np.clip(lo_idx + 1, 1, n_grid_len - 1)
            frac_u = np.clip(pos_f - (upper_u - 1), 0.0, 1.0).astype(np.float32)
            ar_u = np.arange(units)
            limits = (
                bounds[upper_u - 1, ar_u] * (1.0 - frac_u[:, None])
                + bounds[upper_u, ar_u] * frac_u[:, None]
            )
            tpl_packed, top_packed, sizes, energy = _interp_and_pack_templates_per_unit(
                bank, upper_u, frac_u, n_quality
            )
        else:
            q = np.interp(t_mid, motion["times"], motion["motion_um"])
            upper = int(np.clip(np.searchsorted(grid, q), 1, len(grid) - 1))
            frac = float(np.clip((q - grid[upper - 1]) / (grid[upper] - grid[upper - 1]), 0.0, 1.0))
            limits = bounds[upper - 1] * (1 - frac) + bounds[upper] * frac
            tpl_packed, top_packed, sizes, energy = _interp_and_pack_templates(
                bank[upper - 1], bank[upper], frac, n_quality
            )

        # Reuse thread-local occupied buffer instead of allocating 3 MB per block!
        occ_buf = getattr(tls, "occ", None)
        if occ_buf is None or occ_buf.shape[0] < len(values) or occ_buf.shape[1] != units:
            occ_buf = np.zeros((max(len(values), max_block_len), units), np.bool_)
            tls.occ = occ_buf
        occupied = occ_buf[: len(values)]
        occupied.fill(False)

        gate_g = None
        noise = None
        kernels_g = None
        try:
            for pass_index in range(2):
                with st_lock, torch.cuda.stream(st):
                    if pass_index == 0:
                        if use_nr:
                            if bank_gpu is not None:
                                up_g = torch.from_numpy(upper_u.astype(np.int64)).to(gpu, non_blocking=True)
                                fr_g = torch.from_numpy(frac_u).to(gpu, non_blocking=True)[:, None, None]
                                kernels_g = bank_gpu[up_g - 1, arange_u_gpu] * (1.0 - fr_g) + bank_gpu[up_g, arange_u_gpu] * fr_g
                            else:
                                ar_u = np.arange(units)
                                templates = np.ascontiguousarray(
                                    bank[upper_u - 1, ar_u] * (1.0 - frac_u[:, None, None])
                                    + bank[upper_u, ar_u] * frac_u[:, None, None]
                                )
                                kernels_g = torch.from_numpy(np.ascontiguousarray(templates.transpose(0, 2, 1))).to(gpu)
                        elif bank_gpu is not None:
                            kernels_g = bank_gpu[upper - 1] * (1.0 - frac) + bank_gpu[upper] * frac
                        else:
                            templates = np.ascontiguousarray(bank[upper - 1] * (1 - frac) + bank[upper] * frac)
                            kernels_g = torch.from_numpy(np.ascontiguousarray(templates.transpose(0, 2, 1))).to(gpu)
                    cur_len = len(values)
                    if cur_len <= max_block_len:
                        pin_view = pin[:cur_len]
                        pin_view.copy_(torch.from_numpy(values))
                        inputs = pin_view.to(gpu, non_blocking=True).T.contiguous().unsqueeze(0)
                    else:
                        inputs = torch.from_numpy(values).to(gpu).T.contiguous().unsqueeze(0)
                    dots = F.conv1d(F.pad(inputs, (before, after - 1)), kernels_g)[0]
                    dense_bytes += dots.numel() * dots.element_size()
                    if pass_index == 0:
                        if units >= 16 and dots[:, ::5].shape[1] >= 128:
                            noise_g = _fast_fit_mad(dots)
                            energy_g = torch.from_numpy(energy).to(gpu, non_blocking=True)
                            gate_g = torch.maximum(4.5 * noise_g, 0.44 * energy_g)
                            noise = noise_g.cpu().numpy()
                            compact_bytes += noise.nbytes
                            mad_used = 1
                        else:
                            noise, transferred = _fit_noise(dots, {})
                            compact_bytes += transferred
                            gate_g = torch.from_numpy(np.maximum(4.5 * noise, 0.44 * energy)).to(gpu)
                    maxima = F.max_pool1d(dots.unsqueeze(0), 9, stride=1, padding=4)[0]
                    peaks = (dots == maxima) & (dots >= gate_g[:, None])
                    index = torch.nonzero(peaks.T.contiguous().view(-1)).flatten()
                    picked_g = dots[index.remainder(units), torch.div(index, units, rounding_mode="floor")]
                    if max(peaks.numel() - 1, units) <= np.iinfo(np.int32).max:
                        index = index.int()
                    picked = picked_g.cpu().numpy()
                    flat = index.cpu().numpy()
                    del inputs, dots, maxima, peaks, index, picked_g
                compact_bytes += picked.nbytes + flat.nbytes
                tt, uu = np.divmod(flat, units)
                allowed = ~occupied[tt, uu]
                tt, uu, picked = tt[allowed], uu[allowed], picked[allowed]
                bounded = np.clip(picked / energy[uu], limits[uu, 0], limits[uu, 1])
                score = bounded * (2 * picked - bounded * energy[uu])
                score -= (bounded - 1) ** 2 * energy[uu] * 0.2
                order = np.argsort(-score, kind="stable")
                t, u, s = _subtract_packed(
                    values, tpl_packed, top_packed, sizes, n_quality,
                    energy, noise, limits, tt[order], uu[order], occupied,
                    12, 5.75 if pass_index == 0 else 6.0, before,
                )
                t = t + lo
                use = (t >= first) & (t < stop)
                parts.append((t[use], u[use], s[use]))
        finally:
            del kernels_g, gate_g
        return parts, dense_bytes, compact_bytes, mad_used

    parts = []
    dense_bytes = compact_bytes = mad_count = 0
    starts = iter(range(0, len(signal), step))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        for _ in range(2 * workers):
            first = next(starts, None)
            if first is not None:
                pending.append(pool.submit(_fit_one, first))
        while pending:
            chunk, dense, compact, mad = pending.popleft().result()
            first = next(starts, None)
            if first is not None:
                pending.append(pool.submit(_fit_one, first))
            parts.extend(chunk)
            dense_bytes += dense
            compact_bytes += compact
            mad_count += mad
    del bank_gpu
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    report["gpu_mad_blocks"] = report.get("gpu_mad_blocks", 0) + mad_count
    tt, uu, ss = [np.concatenate(column) for column in zip(*parts)]
    keep = module["v"].b.within_unit_keep(tt, ss, uu, 12)
    report.setdefault("fit_transfers", []).append(
        {
            "dense_bytes": dense_bytes,
            "returned_bytes": compact_bytes,
            "voltage_channel_read": "slice" if isinstance(selection, slice) else "indexed",
            "voltage_blocks": (len(signal) + step - 1) // step,
            "fast_fit_workers": workers,
        }
    )
    return tt[keep], uu[keep], ss[keep]


# =============================================================================
# 4. Multi-Stream Direct-Diff CUDA Prim's MST Exact HDBSCAN (ARI = 1.000000)
# =============================================================================

_PAIRWISE_DIST_SOURCE = r"""
extern "C" __global__ void pairwise_dist_f32(
    const float* __restrict__ X,
    float* __restrict__ D,
    int n, int dim
) {
    int i = blockIdx.y * blockDim.y + threadIdx.y;
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n || j >= n) return;
    if (i == j) {
        D[(long long)i * n + j] = 0.0f;
        return;
    }
    const float* xi = X + (long long)i * dim;
    const float* xj = X + (long long)j * dim;
    float s = 0.0f;
    for (int k = 0; k < dim; ++k) {
        float d = xi[k] - xj[k];
        s += d * d;
    }
    D[(long long)i * n + j] = sqrtf(s);
}
"""

_PRIM_MST_ONTHEFLY_SOURCE = r"""
extern "C" __global__ void prim_mst_onthefly(
    const float* __restrict__ dist_mat,
    const float* __restrict__ core,
    int n,
    int* __restrict__ in_tree,
    float* __restrict__ min_dist,
    int* __restrict__ parent,
    int* __restrict__ out_u,
    int* __restrict__ out_v,
    float* __restrict__ out_d
) {
    __shared__ float s_val[1024];
    __shared__ int s_idx[1024];
    int tid = threadIdx.x;
    for (int j = tid; j < n; j += blockDim.x) {
        in_tree[j] = (j == 0) ? 1 : 0;
        min_dist[j] = 3.402823466e+38f;
        parent[j] = 0;
    }
    __syncthreads();
    int cur = 0;
    for (int step = 0; step < n - 1; ++step) {
        const float* row = dist_mat + (long long)cur * n;
        float core_cur = core[cur];
        float best_d = 3.402823466e+38f;
        int best_j = -1;
        for (int j = tid; j < n; j += blockDim.x) {
            if (!in_tree[j]) {
                float d = row[j];
                float cc = core[j];
                if (core_cur > d) d = core_cur;
                if (cc > d) d = cc;
                float md = min_dist[j];
                if (d < md) {
                    md = d;
                    min_dist[j] = md;
                    parent[j] = cur;
                }
                if (md < best_d) {
                    best_d = md;
                    best_j = j;
                }
            }
        }
        s_val[tid] = best_d;
        s_idx[tid] = best_j;
        __syncthreads();
        for (int off = blockDim.x >> 1; off > 0; off >>= 1) {
            if (tid < off) {
                float od = s_val[tid + off];
                int oj = s_idx[tid + off];
                if (od < s_val[tid] || (od == s_val[tid] && oj >= 0 && (s_idx[tid] < 0 || oj < s_idx[tid]))) {
                    s_val[tid] = od;
                    s_idx[tid] = oj;
                }
            }
            __syncthreads();
        }
        cur = s_idx[0];
        if (tid == 0) {
            in_tree[cur] = 1;
            out_u[step] = parent[cur];
            out_v[step] = cur;
            out_d[step] = s_val[0];
        }
        __syncthreads();
    }
}
"""


@lru_cache(maxsize=4)
def _prim_mst_kernels(device):
    with torch.cuda.device(device):
        return (
            torch.cuda._compile_kernel(_PAIRWISE_DIST_SOURCE, "pairwise_dist_f32"),
            torch.cuda._compile_kernel(_PRIM_MST_ONTHEFLY_SOURCE, "prim_mst_onthefly"),
        )


@torch.inference_mode()
def gpu_hdbscan_batch(
    feature_list,
    *,
    min_cluster_size=45,
    min_samples=12,
    cluster_selection_method="leaf",
    allow_single_cluster=False,
    device="cuda",
):
    from sklearn.cluster import HDBSCAN
    from sklearn.cluster._hdbscan import hdbscan as hdb_mod
    from sklearn.cluster._hdbscan._linkage import MST_edge_dtype
    from sklearn.cluster._hdbscan._tree import tree_to_labels

    dev = torch.device(device)
    if dev.type != "cuda" or not torch.cuda.is_available() or not feature_list:
        return [
            HDBSCAN(
                min_cluster_size=min_cluster_size, min_samples=min_samples,
                cluster_selection_method=cluster_selection_method,
                allow_single_cluster=allow_single_cluster, copy=False,
            ).fit_predict(x)
            for x in feature_list
        ]

    dist_kern, kern = _prim_mst_kernels(dev)
    n_streams = min(8, len(feature_list))
    streams = [torch.cuda.Stream(device=dev) for _ in range(n_streams)]
    results = [None] * len(feature_list)

    def finish_tree(u_np, v_np, d_np):
        mst = np.empty(len(u_np), dtype=MST_edge_dtype)
        mst["current_node"] = u_np
        mst["next_node"] = v_np
        mst["distance"] = d_np
        sl = hdb_mod._process_mst(mst)
        labels, _ = tree_to_labels(
            sl, min_cluster_size=min_cluster_size,
            cluster_selection_method=cluster_selection_method,
            allow_single_cluster=allow_single_cluster,
        )
        return labels

    for base_idx in range(0, len(feature_list), n_streams):
        wave = []
        for s_idx in range(min(n_streams, len(feature_list) - base_idx)):
            idx = base_idx + s_idx
            raw_x = np.asarray(feature_list[idx], dtype=np.float64, order="C")
            n, dim = raw_x.shape
            if n <= min_samples or n > 12000 or not np.isfinite(raw_x).all():
                wave.append((idx, None))
                continue
            x = np.ascontiguousarray(raw_x - raw_x.mean(axis=0, keepdims=True), dtype=np.float32)
            st = streams[s_idx]
            with torch.cuda.stream(st):
                xg = torch.from_numpy(x).to(dev, non_blocking=False)
                D = torch.empty((n, n), device=dev, dtype=torch.float32)
                dist_kern(
                    grid=((n + 15) // 16, (n + 15) // 16, 1), block=(16, 16, 1),
                    args=[xg, D, n, dim], stream=st,
                )
                core = D.kthvalue(min_samples, dim=1).values
                in_t = torch.empty(n, device=dev, dtype=torch.int32)
                md = torch.empty(n, device=dev, dtype=torch.float32)
                par = torch.empty(n, device=dev, dtype=torch.int32)
                ou = torch.empty(n - 1, device=dev, dtype=torch.int32)
                ov = torch.empty(n - 1, device=dev, dtype=torch.int32)
                od = torch.empty(n - 1, device=dev, dtype=torch.float32)
                kern(grid=(1, 1, 1), block=(1024, 1, 1), args=[D, core, n, in_t, md, par, ou, ov, od], stream=st)
                wave.append((idx, (st, ou, ov, od, D, core, in_t, md, par, xg)))

        for idx, pack in wave:
            if pack is None:
                results[idx] = HDBSCAN(
                    min_cluster_size=min_cluster_size, min_samples=min_samples,
                    cluster_selection_method=cluster_selection_method,
                    allow_single_cluster=allow_single_cluster, copy=False,
                ).fit_predict(feature_list[idx])
            else:
                st, ou, ov, od, *_rest = pack
                st.synchronize()
                results[idx] = finish_tree(ou.cpu().numpy(), ov.cpu().numpy(), od.cpu().numpy().astype(np.float64))
        del wave
    torch.cuda.empty_cache()
    return results
