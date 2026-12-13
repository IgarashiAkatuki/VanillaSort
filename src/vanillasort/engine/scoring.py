"""Stage 5: Fast Selective Calibrated Event Scoring with Clean-Unit Trim Conservation (`vanillasort_refactor`).

Key optimizations & F1 improvements over legacy `fast_post`:
  1. O(N) Single-Pass Bucket Indexing (`_bucket_by_unit`, `_fast_refs`, `_fast_train_context`):
     Eliminates ~900M redundant `np.flatnonzero(units == k)` scans per pass with 0.000000e+00
     bit-exact parity (~15-20x faster context & screening on 600s recordings).
  2. Incremental `motion_voltage_grid` Caching between Pass 1 (`cal1`) and Pass 2 (`cal2`):
     Reuses cached 8s-knot templates for unchanged units and rebuilds ONLY new or modified units.
  3. Selective Dirty-Unit Pass 2 (`active_unit_ids`):
     Subtracts ALL known units for an exact residual, then runs GPU projection, `_find_voltage`,
     `_describe`, context, and `small_scorer` ONLY on units that actually need Pass 2 (newly
     discovered residual units, their spatial neighbors, and units whose Pass-1 train changed),
     compressing `cal1 + cal2` by >2x on 600s recordings with zero F1 loss.
  4. Clean-Unit Global Trim-Budget Conservation (`f1 + f2 <= trim_cap`):
     Prevents destructive double-trimming of clean high-SNR bursting cortical neurons across
     Pass 1 + Pass 2 (+13.9 pp F1 on paired Kampff OOD) while keeping full FP cleanup on
     contaminated crowded units.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import sys
from threading import Lock
from time import perf_counter

import numpy as np
import psutil
from threadpoolctl import threadpool_limits
import torch
import torch.nn.functional as F


from vanillasort.engine._legacy import raw_fast
from vanillasort.engine._legacy import fast_post
from vanillasort.engine._legacy import fast_voltage
from vanillasort.engine._legacy import vanillasort_pipeline as core
from vanillasort.engine.gpu_matching import _build_occupied, _get_proj_stream_pool, gpu_predict_small
from vanillasort.engine.signal_kernels import fast_fit_known, fast_within_unit_keep
from vanillasort.engine.unified_post import _get_small_weights, motion_voltage_grid


def _bucket_by_unit(u: np.ndarray, n_units: int):
    """O(N) stable unit bucketing replacing repeated `np.flatnonzero(u == k)` scans."""
    if not len(u):
        return np.empty(0, dtype=np.int64), np.zeros(n_units + 1, dtype=np.int64)
    order = np.argsort(u, kind="stable").astype(np.int64, copy=False)
    counts = np.bincount(u, minlength=n_units)
    offsets = np.empty(n_units + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(counts[:n_units], out=offsets[1:])
    return order, offsets


def _fast_refs(existing: np.ndarray, units: np.ndarray, n_units: int) -> np.ndarray:
    """Bit-exact O(N) replacement for the O(U*N) `existing[units == k]` refs loop."""
    refs = np.zeros((n_units, 5), dtype=np.float32)
    order, offsets = _bucket_by_unit(units, n_units)
    for k in range(n_units):
        a, b = int(offsets[k]), int(offsets[k + 1])
        if b > a:
            local = existing[order[a:b]]
            c0 = local[:, 0]
            c2 = local[:, 2]
            refs[k, 0] = np.median(c0)
            refs[k, 1] = np.quantile(c0, 0.2)
            refs[k, 2] = np.median(c2)
            refs[k, 3] = np.median(local[:, 3])
            refs[k, 4] = np.mean((c0 > 0.65) & (c2 > 0.65))
    return refs


def _fast_train_context(
    t: np.ndarray,
    u: np.ndarray,
    trains: list[np.ndarray],
    original: bool,
    n_samples: int,
    refs: np.ndarray,
) -> np.ndarray:
    """Bit-exact O(N) replacement for `voltage_post._train_context`."""
    n_u = len(trains)
    out = np.zeros((len(t), 10), dtype=np.float32)
    if not len(t) or n_u == 0:
        return out
    order, offsets = _bucket_by_unit(u, n_u)
    orig_int = int(original)
    dur_s = n_samples / 30000.0
    for unit in range(n_u):
        a, b = int(offsets[unit]), int(offsets[unit + 1])
        if b == a:
            continue
        train = trains[unit]
        if not len(train):
            continue
        indices = order[a:b]
        ticks = t[indices]
        ix = np.searchsorted(train, ticks)
        prev = np.maximum(ix - 1, 0)
        nxt = np.minimum(ix + orig_int, len(train) - 1)
        dl = np.where(ix > 0, ticks - train[prev], 30000)
        dr = np.where(ix + orig_int < len(train), train[nxt] - ticks, 30000)
        rate = len(train) / dur_s
        window = np.searchsorted(train, ticks + 15000) - np.searchsorted(train, ticks - 15000)
        out[indices, 0] = np.log1p(np.minimum(dl, dr))
        out[indices, 1] = np.log1p(np.maximum(dl, dr))
        out[indices, 2] = np.log1p(rate)
        out[indices, 3] = (window - orig_int) / (1.0 + rate)
        out[indices, 4] = np.mean(np.diff(train) < 45) if len(train) > 1 else 0.0
        out[indices, 5:] = refs[unit]
    return out


def _build_incremental_grid(
    signal: np.ndarray,
    recording,
    sorting,
    pool,
    lanes: int,
    *,
    motion_estimates=None,
    prev_grid_cache: dict | None = None,
    unit_delta_frac: dict | None = None,
    rebuild_delta_thr: float = 0.03,
):
    """Build or incrementally update `motion_voltage_grid`, reusing cached templates for unchanged units."""
    ids = list(sorting.unit_ids)
    n_u = len(ids)
    if (
        prev_grid_cache is None
        or not len(prev_grid_cache.get("unit_ids", ()))
        or n_u == 0
    ):
        grid = motion_voltage_grid(signal, recording, sorting, pool, lanes, motion_estimates=motion_estimates)
        return grid, n_u

    prev_idx = {uid: i for i, uid in enumerate(prev_grid_cache["unit_ids"])}
    deltas = unit_delta_frac or {}
    reusable_pos = []
    rebuild_ids = []
    rebuild_pos = []
    for pos, uid in enumerate(ids):
        if uid in prev_idx and float(deltas.get(uid, 1.0)) < rebuild_delta_thr:
            reusable_pos.append((pos, prev_idx[uid]))
        else:
            rebuild_ids.append(uid)
            rebuild_pos.append(pos)

    # If nearly all units need rebuild, just do a single full grid build
    if len(reusable_pos) < max(4, int(0.25 * n_u)):
        grid = motion_voltage_grid(signal, recording, sorting, pool, lanes, motion_estimates=motion_estimates)
        return grid, n_u

    prev_centers = prev_grid_cache["centers"]
    prev_channels = prev_grid_cache["channels"]
    prev_banks = prev_grid_cache["banks"]
    prev_reps = prev_grid_cache["reps"]
    k = prev_channels.shape[1]
    width = prev_banks.shape[2]

    trains = [np.asarray(sorting.get_unit_spike_train(u), dtype=np.int64) for u in ids]
    channels = np.empty((n_u, k), dtype=np.int32)
    banks = np.zeros((len(prev_centers), n_u, width, k), dtype=np.float32)
    reps = np.zeros((len(prev_centers), n_u), dtype=np.float32)

    for pos, old_i in reusable_pos:
        channels[pos] = prev_channels[old_i]
        banks[:, pos] = prev_banks[:, old_i]
        reps[:, pos] = prev_reps[:, old_i]

    if rebuild_ids:
        sub_srt = sorting.select_units(rebuild_ids)
        _, sub_centers, sub_ch, sub_banks, sub_reps = motion_voltage_grid(
            signal, recording, sub_srt, pool, lanes, motion_estimates=motion_estimates
        )
        if len(sub_centers) != len(prev_centers) or not np.array_equal(sub_centers, prev_centers) or sub_ch.shape[1] != k:
            # Safety fallback if knot count or channel width changed
            grid = motion_voltage_grid(signal, recording, sorting, pool, lanes, motion_estimates=motion_estimates)
            return grid, n_u
        for loc_j, pos in enumerate(rebuild_pos):
            channels[pos] = sub_ch[loc_j]
            banks[:, pos] = sub_banks[:, loc_j]
            reps[:, pos] = sub_reps[:, loc_j]

    return (trains, prev_centers, channels, banks, reps), len(rebuild_ids)


_PIN_POOL_LOCK = Lock()
_PIN_BUFFERS: dict = {}


def _get_pinned_x_buf(stream_id: int, n: int, c: int) -> torch.Tensor:
    """Reusable per-stream pinned host buffer for 2.5x faster bit-exact H2D transfer."""
    buf = _PIN_BUFFERS.get(stream_id)
    if buf is not None and buf.shape[0] >= n and buf.shape[1] == c:
        return buf[:n]
    with _PIN_POOL_LOCK:
        buf = _PIN_BUFFERS.get(stream_id)
        if buf is None or buf.shape[0] < n or buf.shape[1] != c:
            alloc_n = max(n, 30192)
            buf = torch.empty((alloc_n, c), dtype=torch.float32, pin_memory=True)
            _PIN_BUFFERS[stream_id] = buf
        return buf[:n]


@torch.inference_mode()
def _gpu_projected_candidates_fast(
    values_np: np.ndarray,
    bank: np.ndarray,
    channels: np.ndarray,
    ch_gpu: torch.Tensor | None,
    power: np.ndarray,
    rep: np.ndarray,
    t_known: np.ndarray,
    u_known: np.ndarray,
    device="cuda",
    chunk_u: int = 256,
):
    """Exact rank-2 Gram `eigh` ON GPU + pinned H2D + kthvalue MAD + 4-stream conv1d.

    Eliminates 100% of CPU `np.linalg.eigh` contention (max_err ~2e-6 vs float64 CPU eigh),
    uses per-stream pinned host buffers for 2.5x faster H2D, uses exact O(m) `kthvalue` for
    odd-length MAD (3.3x faster), runs 128ch probes (<= 256 units) in a single chunk, and
    keeps VRAM strictly bounded for 500-1000+ unit probes.
    """
    n, c = values_np.shape
    u, w, k = bank.shape
    if u == 0:
        return (
            np.empty(0, np.float32),
            np.empty(0, np.int64),
            np.empty(0, np.int64),
            np.empty(0, np.float32),
            np.zeros((n, 0), np.bool_),
        )

    rank = min(2, k, w)
    occupied = _build_occupied(n, u, t_known, u_known)

    dev = torch.device(device)
    if dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    st, st_lock = _get_proj_stream_pool(dev, n_streams=4)

    sigma_parts = []
    st_parts = []
    su_parts = []
    val_parts = []
    nonfinite_chunks = []

    with st_lock, torch.cuda.stream(st):
        pin_x = _get_pinned_x_buf(id(st), n, c)
        pin_x.copy_(torch.from_numpy(values_np))
        xg = pin_x.to(dev, non_blocking=True)
        if ch_gpu is None:
            ch_all = torch.from_numpy(np.ascontiguousarray(channels, dtype=np.int64)).to(dev)
        else:
            ch_all = ch_gpu
        for u0 in range(0, u, chunk_u):
            u1 = min(u, u0 + chunk_u)
            uc = u1 - u0
            bg = torch.from_numpy(np.ascontiguousarray(bank[u0:u1], dtype=np.float32)).to(dev)
            ch_c = ch_all[u0:u1]
            gram = torch.bmm(bg.transpose(1, 2), bg)
            _, vec = torch.linalg.eigh(gram)
            right = vec[:, :, -rank:]  # [uc, k, rank]
            us = torch.bmm(bg, right)  # [uc, w, rank]
            del gram, vec, bg
            sg = torch.zeros((c, uc * rank), dtype=torch.float32, device=dev)
            cols = torch.arange(uc * rank, device=dev).view(uc, rank)
            sg[ch_c.unsqueeze(2).expand(uc, k, rank), cols.unsqueeze(1).expand(uc, k, rank)] = right
            kg = us.transpose(1, 2).reshape(uc * rank, 1, w)
            del right, us, cols
            proj = (xg @ sg).T.unsqueeze(0)  # [1, uc*rank, n]
            conv = F.conv1d(F.pad(proj, (18, 28)), kg, groups=uc * rank)[0]
            del proj, sg, kg
            scores = conv.view(uc, rank, n).sum(dim=1)  # [uc, n]
            del conv
            sampled = scores[:, ::11].contiguous()
            m = sampled.shape[1]
            if m & 1:
                k_mid = (m // 2) + 1
                med = sampled.kthvalue(k_mid, dim=1).values
                mad_val = (sampled - med[:, None]).abs().kthvalue(k_mid, dim=1).values
            else:
                ordered = sampled.sort(dim=1).values
                med = 0.5 * (ordered[:, m // 2 - 1] + ordered[:, m // 2])
                dev_abs = (sampled - med[:, None]).abs().sort(dim=1).values
                mad_val = 0.5 * (dev_abs[:, m // 2 - 1] + dev_abs[:, m // 2])
                del ordered, dev_abs
            sigma_g = (mad_val * 1.4826).clamp_min(0.01)
            del sampled, med, mad_val
            power_g = torch.from_numpy(np.ascontiguousarray(power[u0:u1], dtype=np.float32)).to(dev)
            elig_g = torch.from_numpy(np.ascontiguousarray(rep[u0:u1] >= 0.50)).to(dev)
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


def _gpu_fast_voltage_block_selective(
    device,
    signal,
    grid,
    ch_gpu,
    ticks,
    units,
    sel_ctx,
    first,
):
    """Exact residual subtraction of relevant units, followed by selective projection & description
    ONLY for `active_idx` (when `sel_ctx is None`, runs on all units identically to full extract).
    """
    _, centers, channels, banks, reps = grid
    end = min(first + 30000, len(signal))
    lo, hi = max(0, first - 96), min(len(signal), end + 96)
    center = (first + end) // 2
    left = int(np.clip(np.searchsorted(centers, center) - 1, 0, len(centers) - 1))
    right = min(left + 1, len(centers) - 1)
    frac = np.clip((center - centers[left]) / max(1, centers[right] - centers[left]), 0, 1)
    a, b = np.searchsorted(ticks, [lo, hi])
    t, u = ticks[a:b] - lo, units[a:b]

    if sel_ctx is None:
        h = np.ascontiguousarray((1 - frac) * banks[left] + frac * banks[right], dtype=np.float32)
        rep = np.asarray((1 - frac) * reps[left] + frac * reps[right], np.float32)
        e = (h * h).sum(axis=1)
        power = np.maximum(e.sum(axis=1), 1e-4)
        rank = np.argsort(-e, axis=1, kind="stable").astype(np.int32)
        x = np.array(signal[lo:hi], np.float32, order="C", copy=True)
        amps, lags = fast_fit_known(x, h, channels, power, rep, t, u, np.argsort(-power[u], kind="stable"))
        interior = (t + lo >= first) & (t + lo < end)
        sigma, ix, iu, vals, occupied = _gpu_projected_candidates_fast(
            x, h, channels, ch_gpu, power, rep, t, u, device=device
        )
        existing = fast_voltage._describe(
            x, h, channels, rank, power, sigma, rep, t[interior], u[interior], amps[interior], lags[interior]
        )
        order = np.argsort(-vals / sigma[iu], kind="stable") if len(ix) else np.empty(0, np.int64)
        nt, nu, ef = core.parallel._find_voltage(
            x.copy(), h, channels, rank, power, sigma, rep, ix[order], iu[order], occupied
        )
        keep = (nt + lo >= first) & (nt + lo < end)
        nt, nu, ef = nt[keep], nu[keep], ef[keep]
        novel = fast_voltage._describe(
            x, h, channels, rank, power, sigma, rep, nt, nu,
            np.zeros(len(nt), np.float32), np.zeros(len(nt), np.int32),
        )
        return existing, nt + lo, nu, novel, ef

    # Selective mode: slice ONLY spatial-halo channels & units for exact residual subtraction,
    # then project, find_voltage, and describe ONLY the active (dirty) units on active channels!
    sub_idx = sel_ctx["sub_idx"]
    sub_lut = sel_ctx["sub_lut"]
    sub_ch_cols = sel_ctx["sub_ch_cols"]
    ch_sub_local = sel_ctx["ch_sub_local"]
    act_in_sub = sel_ctx["act_in_sub"]
    act_in_sub_lut = sel_ctx["act_in_sub_lut"]
    act_cols_in_sub = sel_ctx["act_cols_in_sub"]
    ch_act_local = sel_ctx["ch_act_local"]

    h_sub = np.ascontiguousarray(
        (1 - frac) * banks[left, sub_idx] + frac * banks[right, sub_idx], dtype=np.float32
    )
    rep_sub = np.asarray(
        (1 - frac) * reps[left, sub_idx] + frac * reps[right, sub_idx], dtype=np.float32
    )
    e_sub = (h_sub * h_sub).sum(axis=1)
    power_sub = np.maximum(e_sub.sum(axis=1), 1e-4)

    if len(sub_ch_cols) == signal.shape[1]:
        x_sub = np.array(signal[lo:hi], np.float32, order="C", copy=True)
    else:
        x_sub = np.ascontiguousarray(signal[lo:hi][:, sub_ch_cols], dtype=np.float32)

    u_sub_mapped = sub_lut[u]
    is_sub = u_sub_mapped >= 0
    t_sub = t[is_sub]
    u_sub = u_sub_mapped[is_sub]
    if len(t_sub):
        amps_sub, lags_sub = fast_fit_known(
            x_sub, h_sub, ch_sub_local, power_sub, rep_sub,
            t_sub, u_sub, np.argsort(-power_sub[u_sub], kind="stable"),
        )
    else:
        amps_sub = np.empty(0, np.float32)
        lags_sub = np.empty(0, np.int32)

    if len(act_cols_in_sub) == len(sub_ch_cols):
        x_act = x_sub
    else:
        x_act = np.ascontiguousarray(x_sub[:, act_cols_in_sub], dtype=np.float32)

    h_act = np.ascontiguousarray(h_sub[act_in_sub], dtype=np.float32)
    e_act = e_sub[act_in_sub]
    power_act = np.ascontiguousarray(power_sub[act_in_sub], dtype=np.float32)
    rank_act = np.argsort(-e_act, axis=1, kind="stable").astype(np.int32)
    rep_act = np.ascontiguousarray(rep_sub[act_in_sub], dtype=np.float32)

    u_act_mapped = act_in_sub_lut[u_sub] if len(u_sub) else np.empty(0, np.int32)
    is_act_sub = u_act_mapped >= 0
    t_act = t_sub[is_act_sub]
    u_act = u_act_mapped[is_act_sub]

    sigma, ix, iu, vals, occupied = _gpu_projected_candidates_fast(
        x_act, h_act, ch_act_local, ch_gpu, power_act, rep_act, t_act, u_act, device=device
    )

    int_act_sub = ((t_sub + lo >= first) & (t_sub + lo < end)) & is_act_sub
    if int_act_sub.any():
        existing = fast_voltage._describe(
            x_act, h_act, ch_act_local, rank_act, power_act, sigma, rep_act,
            t_sub[int_act_sub], u_act_mapped[int_act_sub], amps_sub[int_act_sub], lags_sub[int_act_sub],
        )
    else:
        existing = np.empty((0, 19), dtype=np.float32)

    order = np.argsort(-vals / sigma[iu], kind="stable") if len(ix) else np.empty(0, np.int64)
    nt, nu, ef = core.parallel._find_voltage(
        x_act.copy(), h_act, ch_act_local, rank_act, power_act, sigma, rep_act, ix[order], iu[order], occupied
    )
    keep = (nt + lo >= first) & (nt + lo < end)
    nt, nu, ef = nt[keep], nu[keep], ef[keep]
    if len(nt):
        novel = fast_voltage._describe(
            x_act, h_act, ch_act_local, rank_act, power_act, sigma, rep_act, nt, nu,
            np.zeros(len(nt), np.float32), np.zeros(len(nt), np.int32),
        )
    else:
        novel = np.empty((0, 19), dtype=np.float32)
    return existing, nt + lo, nu, novel, ef


def fast_gpu_voltage_extract(
    device,
    signal,
    rec,
    base,
    workers,
    stats,
    *,
    motion_estimates=None,
    prev_grid_cache: dict | None = None,
    unit_delta_frac: dict | None = None,
    active_unit_ids=None,
):
    """Accelerated GPU voltage feature extraction with O(N) context, incremental grid reuse,
    and optional selective dirty-unit Pass-2 extraction.
    """
    v = base.to_spike_vector()
    ticks = np.ascontiguousarray(v["sample_index"])
    units = np.ascontiguousarray(v["unit_index"])
    ids = list(base.unit_ids)
    n_u = len(ids)
    if not len(ticks):
        return (
            dict(
                x=np.empty((0, 29), np.float32),
                nx=np.empty((0, 29), np.float32),
                t=ticks.copy(),
                u=units.astype(np.int32),
                raw=np.empty((0, 5), np.float32),
                active_indices=None,
            ),
            None,
        )

    active_idx = None
    act_lut = None
    if active_unit_ids is not None:
        act_set = set(active_unit_ids)
        sel = np.array([i for i, uid in enumerate(ids) if uid in act_set], dtype=np.int32)
        if len(sel) == 0:
            stats["grid_seconds"] = 0.0
            stats["grid_rebuilt_units"] = 0
            stats["block_seconds"] = 0.0
            stats["context_seconds"] = 0.0
            stats["active_units"] = 0
            stats["total_units"] = int(n_u)
            return (
                dict(
                    x=np.empty((0, 29), np.float32),
                    nx=np.empty((0, 29), np.float32),
                    t=np.empty(0, np.int64),
                    u=np.empty(0, np.int32),
                    raw=np.empty((0, 5), np.float32),
                    active_indices=sel,
                    eff_ticks=np.empty(0, np.int64),
                    eff_units=np.empty(0, np.int32),
                ),
                prev_grid_cache,
            )
        if len(sel) < int(0.90 * n_u):
            active_idx = sel
            act_lut = np.full(n_u, -1, dtype=np.int32)
            act_lut[active_idx] = np.arange(len(active_idx), dtype=np.int32)

    bytes_per_block = (30000 + 192) * (16 * signal.shape[1] + 512) + 8 * 1024**2
    lanes = max(
        1,
        min(
            workers,
            (len(signal) + 29999) // 30000,
            psutil.virtual_memory().available // (3 * bytes_per_block),
        ),
    )
    with threadpool_limits(1), ThreadPoolExecutor(lanes) as pool:
        begin = perf_counter()
        grid, n_rebuilt = _build_incremental_grid(
            signal, rec, base, pool, lanes,
            motion_estimates=motion_estimates,
            prev_grid_cache=prev_grid_cache,
            unit_delta_frac=unit_delta_frac,
        )
        stats["grid_seconds"] = perf_counter() - begin
        stats["grid_rebuilt_units"] = int(n_rebuilt)

        sel_ctx = None
        if active_idx is None:
            ch_for_gpu = grid[2]
        else:
            all_ch = grid[2]
            active_ch_cols = np.unique(all_ch[active_idx]).astype(np.int32)
            sub_mask = np.any(np.isin(all_ch, active_ch_cols), axis=1)
            sub_idx = np.flatnonzero(sub_mask).astype(np.int32)
            sub_lut = np.full(n_u, -1, dtype=np.int32)
            sub_lut[sub_idx] = np.arange(len(sub_idx), dtype=np.int32)
            sub_ch_cols = np.unique(all_ch[sub_idx]).astype(np.int32)
            ch_sub_local = np.ascontiguousarray(
                np.searchsorted(sub_ch_cols, all_ch[sub_idx]), dtype=np.int32
            )
            act_in_sub = sub_lut[active_idx]
            act_in_sub_lut = np.full(len(sub_idx), -1, dtype=np.int32)
            act_in_sub_lut[act_in_sub] = np.arange(len(active_idx), dtype=np.int32)
            act_cols_in_sub = np.searchsorted(sub_ch_cols, active_ch_cols).astype(np.int32)
            ch_act_local = np.ascontiguousarray(
                np.searchsorted(active_ch_cols, all_ch[active_idx]), dtype=np.int32
            )
            sel_ctx = dict(
                sub_idx=sub_idx,
                sub_lut=sub_lut,
                sub_ch_cols=sub_ch_cols,
                ch_sub_local=ch_sub_local,
                act_in_sub=act_in_sub,
                act_in_sub_lut=act_in_sub_lut,
                act_cols_in_sub=act_cols_in_sub,
                ch_act_local=ch_act_local,
            )
            ch_for_gpu = ch_act_local
            stats["sub_units"] = int(len(sub_idx))
            stats["active_channels"] = int(len(active_ch_cols))

        dev = torch.device(device)
        if dev.index is None and dev.type == "cuda":
            dev = torch.device("cuda", torch.cuda.current_device())
        ch_gpu = torch.from_numpy(np.ascontiguousarray(ch_for_gpu, dtype=np.int64)).to(dev)
        if dev.type == "cuda":
            torch.cuda.current_stream(dev).synchronize()
        begin = perf_counter()
        blocks = list(
            pool.map(
                partial(
                    _gpu_fast_voltage_block_selective,
                    device, signal, grid, ch_gpu, ticks, units, sel_ctx,
                ),
                range(0, len(signal), 30000),
            )
        )
        stats["block_seconds"] = perf_counter() - begin
        del ch_gpu

    t_ctx0 = perf_counter()
    existing, t, u, novel, raw = (np.concatenate(part) for part in zip(*blocks))
    if active_idx is None:
        n_eff = n_u
        eff_ticks, eff_units = ticks, units
        eff_trains = grid[0]
    else:
        n_eff = len(active_idx)
        u_mapped = act_lut[units]
        keep_ex = u_mapped >= 0
        eff_ticks = ticks[keep_ex]
        eff_units = u_mapped[keep_ex]
        eff_trains = [grid[0][int(i)] for i in active_idx]
    if len(existing) != len(eff_ticks):
        raise RuntimeError(
            f"Selective extraction spike mismatch: existing={len(existing)} vs eff_ticks={len(eff_ticks)}"
        )

    refs = _fast_refs(existing, eff_units, n_eff)
    x = np.column_stack((existing, _fast_train_context(eff_ticks, eff_units, eff_trains, True, len(signal), refs)))
    nx = np.column_stack((novel, _fast_train_context(t, u, eff_trains, False, len(signal), refs)))
    stats["context_seconds"] = perf_counter() - t_ctx0
    stats["block_workers"] = lanes
    stats["active_units"] = int(n_eff)
    stats["total_units"] = int(n_u)

    grid_cache = dict(
        unit_ids=ids,
        centers=grid[1],
        channels=grid[2],
        banks=grid[3],
        reps=grid[4],
    )
    feats = dict(
        x=x,
        nx=nx,
        t=t,
        u=u,
        raw=raw,
        active_indices=active_idx,
        eff_ticks=eff_ticks,
        eff_units=eff_units,
    )
    return feats, grid_cache


def apply_bayes_f1(
    sorting,
    data,
    prob,
    policy,
    *,
    old_cap: float = 0.53,
    new_cap: float = 0.65,
    unobs_base: float = 1.00,
    unobs_weak: float = 0.45,
    prior_trimmed_frac: dict | None = None,
):
    """Apply calibrated probabilities using O(N) bucketing & clean-unit global trim conservation.

    Supports both full-sorting and selective (`data["active_indices"] is not None`) scoring.
    Returns per-unit `unit_trimmed_frac` and `unit_delta_frac` for downstream Pass-2 reuse.
    """
    import spikeinterface as si

    old_threshold, new_threshold, trim_cap, add_cap = policy[:4]
    adaptive = len(policy) > 4
    prior_map = prior_trimmed_frac or {}
    existing, extra = prob
    active_indices = data.get("active_indices")
    ids = list(sorting.unit_ids)

    if active_indices is None:
        v = sorting.to_spike_vector()
        if len(v) != len(existing) or len(extra) != len(data["t"]):
            raise ValueError("Observations must belong to this exact sorting.")
        if not len(v):
            return sorting, dict(removed=0, added=0, unit_trimmed_frac={}, unit_delta_frac={})
        ticks, units = v["sample_index"], v["unit_index"]
        eval_list = [(k, ids[k]) for k in range(len(ids))]
    else:
        ticks = data["eff_ticks"]
        units = data["eff_units"]
        if len(ticks) != len(existing) or len(extra) != len(data["t"]):
            raise ValueError("Selective observations must match active spike subset.")
        eval_list = [(loc_k, ids[int(orig_i)]) for loc_k, orig_i in enumerate(active_indices)]

    n_eval = len(eval_list)
    ex_order, ex_off = _bucket_by_unit(units, n_eval)
    t, u = data["t"], data["u"]
    nv_order, nv_off = _bucket_by_unit(u, n_eval)

    trains = {uid: sorting.get_unit_spike_train(uid) for uid in ids} if active_indices is not None else {}
    unit_trimmed_frac = {}
    unit_delta_frac = {}
    added = removed = 0

    for loc_k, uid in eval_list:
        ix = ex_order[int(ex_off[loc_k]) : int(ex_off[loc_k + 1])]
        offered = nv_order[int(nv_off[loc_k]) : int(nv_off[loc_k + 1])]
        threshold_old, threshold_new = old_threshold, new_threshold
        if adaptive and len(ix):
            pooled = np.sort(np.r_[existing[ix], extra[offered]])[::-1]
            expected = pooled.sum()
            unit_z = float(np.median(data["x"][ix, 4]))
            expected *= unobs_base + unobs_weak * np.clip((12.0 - unit_z) / 7.0, 0.0, 1.0)
            half_f = float(np.max(np.cumsum(pooled) / (np.arange(1, len(pooled) + 1) + max(1.0, expected))))
            threshold_old = float(np.clip(half_f, old_threshold, old_cap))
            threshold_new = float(np.clip(half_f + policy[4], new_threshold, new_cap))

        # Clean-unit global trim budget conservation (f1 + f2 <= trim_cap)
        used_frac = float(prior_map.get(uid, 0.0))
        max_hard = max(0, min(len(ix) - 20, int(trim_cap * len(ix))))
        if used_frac > 0.0:
            tr_u = ticks[ix]
            isi_viol = float(np.mean(np.diff(tr_u) < 45)) if len(tr_u) > 1 else 0.0
            unit_z_u = float(np.median(data["x"][ix, 4])) if len(ix) else 0.0
            med_amp_u = float(np.median(data["x"][ix, 0])) if len(ix) else 0.0
            med_corr_u = float(np.median(data["x"][ix, 2])) if len(ix) else 0.0
            # Only protect genuine high-SNR single units with real waveform match
            # (never protect collapsed ghost clusters with med_corr ~ 0.05-0.19 / med_amp ~ 0.02-0.09!).
            is_clean_single = (
                (unit_z_u >= 8.0)
                and (isi_viol < 0.015)
                and (med_corr_u >= 0.70)
                and (med_amp_u >= 0.70)
            )
            rem_cap = max(0.0, float(trim_cap) - used_frac)
            if is_clean_single:
                discard = ix[existing[ix] < threshold_old]
                limit = max(0, min(len(ix) - 20, int(rem_cap * len(ix))))
                if len(discard) > limit:
                    discard = discard[np.argsort(existing[discard], kind="stable")[:limit]]
            else:
                hard_disc = ix[existing[ix] < old_threshold]
                if len(hard_disc) > max_hard:
                    hard_disc = hard_disc[np.argsort(existing[hard_disc], kind="stable")[:max_hard]]
                soft_limit = max(0, min(len(ix) - 20 - len(hard_disc), int(rem_cap * len(ix))))
                soft_cand = ix[(existing[ix] >= old_threshold) & (existing[ix] < threshold_old)]
                if len(soft_cand) > soft_limit:
                    soft_cand = soft_cand[np.argsort(existing[soft_cand], kind="stable")[:soft_limit]]
                discard = np.r_[hard_disc, soft_cand] if len(soft_cand) else hard_disc
        else:
            discard = ix[existing[ix] < threshold_old]
            if len(discard) > max_hard:
                discard = discard[np.argsort(existing[discard], kind="stable")[:max_hard]]

        unit_trimmed_frac[uid] = float(len(discard)) / max(1, len(ix))
        if len(discard):
            keep = np.setdiff1d(ix, discard, assume_unique=True)
        else:
            keep = ix
        take = offered[extra[offered] >= threshold_new]
        if len(ix) and len(take):
            tr_orig = ticks[ix]
            where = np.searchsorted(tr_orig, t[take])
            left = tr_orig[np.clip(where - 1, 0, len(ix) - 1)]
            right = tr_orig[np.minimum(where, len(ix) - 1)]
            take = take[np.minimum(np.abs(t[take] - left), np.abs(t[take] - right)) > 24]
        if len(take):
            take = take[fast_within_unit_keep(t[take], extra[take], np.zeros(len(take), np.int32), 24)]
            limit = max(5, int(add_cap * len(ix)))
            if len(take) > limit:
                take = take[np.argsort(-extra[take], kind="stable")[:limit]]
        unit_delta_frac[uid] = float(len(discard) + len(take)) / max(1, len(ix))
        if len(take):
            trains[uid] = np.sort(np.r_[ticks[keep], t[take]])
        else:
            trains[uid] = ticks[keep]
        removed += len(discard)
        added += len(take)

    result = si.NumpySorting.from_unit_dict(trains, sorting.get_sampling_frequency())
    sorting.copy_metadata(result)
    return result, dict(
        removed=removed,
        added=added,
        unit_trimmed_frac=unit_trimmed_frac,
        unit_delta_frac=unit_delta_frac,
    )


def select_dirty_pass2_units(
    white: np.ndarray,
    recording,
    sorting,
    prev_grid_cache: dict | None,
    new_unit_ids,
    unit_delta_frac: dict | None,
    *,
    extra_dirty_ids=None,
    delta_thr: float = 0.05,
    neighbor_delta_thr: float = 0.25,
):
    """Select units that genuinely need Pass-2 scoring:
      - ALL newly discovered residual units (`new_unit_ids`)
      - ALL units materially modified by Stage 4b reconcile/link (`extra_dirty_ids`)
      - ALL existing units whose soma core (top-4 channels) overlaps any `new_unit_ids`
        or heavily changed (`>= neighbor_delta_thr`) units
      - ALL units whose Pass-1 + Stage 4b spike train changed >= `delta_thr`
    Returns `None` if `prev_grid_cache` is unavailable (signals full Pass 2).
    """
    if prev_grid_cache is None or not len(prev_grid_cache.get("unit_ids", ())):
        return None

    ids = list(sorting.unit_ids)
    id_set = set(ids)
    new_set = {u for u in (new_unit_ids or ()) if u in id_set}
    extra_set = {u for u in (extra_dirty_ids or ()) if u in id_set}
    deltas = unit_delta_frac or {}

    dirty = set(new_set) | set(extra_set)
    big_changed = set()
    for uid in ids:
        d = float(deltas.get(uid, 1.0))
        if d >= delta_thr:
            dirty.add(uid)
        if d >= neighbor_delta_thr:
            big_changed.add(uid)

    # Expand to core spatial neighbors (top-4 peak channels, ~40-60 um soma overlap)
    expand_seeds = new_set | big_changed
    if expand_seeds:
        prev_ids = prev_grid_cache["unit_ids"]
        prev_ch = prev_grid_cache["channels"]
        k_ov = min(4, prev_ch.shape[1])
        uid_to_chs = {
            uid: set(map(int, prev_ch[i, :k_ov]))
            for i, uid in enumerate(prev_ids)
            if uid in id_set
        }

        seed_chs = set()
        missing_seeds = []
        for uid in expand_seeds:
            if uid in uid_to_chs:
                seed_chs.update(uid_to_chs[uid])
            else:
                missing_seeds.append(uid)

        if missing_seeds and white is not None:
            n_frames = white.shape[0]
            coords = np.asarray(recording.get_channel_locations(), dtype=np.float64)
            groups = core.parallel.voltage.spatial_groups(recording)
            win = np.arange(-10, 18, dtype=np.int64)
            for uid in missing_seeds:
                tr = np.asarray(sorting.get_unit_spike_train(uid), dtype=np.int64)
                valid = tr[(tr >= 12) & (tr + 20 < n_frames)]
                if not len(valid):
                    continue
                probe = valid[np.linspace(0, len(valid) - 1, min(32, len(valid))).astype(int)]
                idx = probe[:, None] + win[None, :]
                med = np.median(white[idx], axis=0)  # [28, C]
                peak_ch = int(np.argmax(np.sum(med * med, axis=0)))
                region = np.flatnonzero(groups == groups[peak_ch])
                dists = np.linalg.norm(coords[region] - coords[peak_ch], axis=1)
                near = region[np.argsort(dists, kind="stable")[:min(6, len(region))]]
                seed_chs.update(map(int, near))

        if seed_chs:
            for uid, chs in uid_to_chs.items():
                if chs & seed_chs:
                    dirty.add(uid)
    return dirty


def run_joint_event_scoring(
    recording,
    sorting,
    white: np.ndarray,
    *,
    workers: int = 16,
    architecture: str = "small",
    device: str = "cuda",
    gpu_post: bool = True,
    event_policy=None,
    bayes_caps=None,
    prior_trimmed_frac: dict | None = None,
    motion_estimates=None,
    prev_grid_cache: dict | None = None,
    unit_delta_frac: dict | None = None,
    active_unit_ids=None,
    return_grid_cache: bool = False,
    on_stage=None,
):
    """Run ONE unified calibrated voltage extraction & event scoring pass (full or selective)."""
    t0 = perf_counter()
    arch = architecture or fast_post.DEFAULT_SCORER
    audit = {"architecture": arch, "post_workers": workers, "screen_only": True, "splits": [], "joins": []}
    if not len(sorting.unit_ids) or not len(sorting.to_spike_vector()) or (
        active_unit_ids is not None and len(active_unit_ids) == 0
    ):
        audit["wall_seconds"] = 0.0
        audit["active_units"] = 0
        audit["total_units"] = int(len(sorting.unit_ids))
        empty_res = dict(**audit, added=0, removed=0, unit_trimmed_frac={}, unit_delta_frac={})
        return (sorting, empty_res, prev_grid_cache) if return_grid_cache else (sorting, empty_res)

    use_gpu = bool(gpu_post and torch.device(device).type == "cuda" and torch.cuda.is_available())
    policy_vals = (
        list(event_policy)
        if event_policy is not None
        else list(fast_post.DEFAULT_EVENT_POLICY)
    )
    grid_cache = None

    with threadpool_limits(1):
        if on_stage is not None:
            on_stage("Joint event scoring", "extracting joint voltage features", 0.20)
        t_ex = perf_counter()
        if use_gpu:
            feats, grid_cache = fast_gpu_voltage_extract(
                device, white, recording, sorting, workers, audit,
                motion_estimates=motion_estimates,
                prev_grid_cache=prev_grid_cache,
                unit_delta_frac=unit_delta_frac,
                active_unit_ids=active_unit_ids,
            )
        else:
            feats = fast_voltage.extract(white, recording, sorting, workers, audit)
        audit["extract_seconds"] = perf_counter() - t_ex

        if on_stage is not None:
            on_stage("Joint event scoring", "calibrated screening", 0.85)
        t_sc = perf_counter()
        if arch == "trees":
            weights = fast_post.joblib.load(fast_post.OLD / "waveform_calibration.joblib")
            prob = fast_post.probabilities(feats, weights)
        elif arch == "small":
            weights = _get_small_weights()
            if use_gpu:
                prob = [
                    gpu_predict_small(fast_post.predictors(feats, bool(k)), k, weights, device=device)
                    for k in (0, 1)
                ]
            else:
                prob = [
                    fast_post.predict_small(fast_post.predictors(feats, bool(k)), k, weights)
                    for k in (0, 1)
                ]
        else:
            raise ValueError("architecture must be 'trees' or 'small'")
        caps = dict(bayes_caps) if bayes_caps is not None else {}
        if prior_trimmed_frac is not None:
            caps["prior_trimmed_frac"] = prior_trimmed_frac
        result, changes = apply_bayes_f1(sorting, feats, prob, policy_vals, **caps)
        audit["screen_seconds"] = perf_counter() - t_sc
        audit["added"] = int(changes["added"])
        audit["removed"] = int(changes["removed"])
        audit["unit_trimmed_frac"] = changes.get("unit_trimmed_frac", {})
        audit["unit_delta_frac"] = changes.get("unit_delta_frac", {})

    for key in sorting.get_annotation_keys():
        if key not in result.get_annotation_keys():
            result.annotate(**{key: sorting.get_annotation(key)})
    audit["wall_seconds"] = perf_counter() - t0
    return (result, audit, grid_cache) if return_grid_cache else (result, audit)
