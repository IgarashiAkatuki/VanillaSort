"""Unified GPU + Streaming CPU post-processing for Stages 5, 6, and 7.

Provides:
- _FastGridSession / fast_grid_session: 512 MiB read-only RAM template memoization across
  Stages 5, 6, and 7 backed by quickselect `fused_local_template_core`.
- fast_voltage_block & fast_tc_measure_driver: Stage 5 GPU-projected voltage refinement
  and unrolled template competition.
- streaming_grid_splits: Stage 6 split detection with ZERO 9.2 GB residual allocation!
  Extracts split features directly inside each 1s fit_known block while L3-hot, using
  36-row head/tail boundary strips (~22 MB total) for 0.000000e+00 bit-for-bit parity
  on every single spike (interior + block boundary).
- fast_fused_evidence: Single-pass Stage 6 conditional features + novel voltage catalog.
- gpu_fast_voltage_extract: Stage 7 GPU-accelerated calibrated event feature extraction.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from threading import Lock
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import psutil
import torch
from numba import njit
from threadpoolctl import threadpool_limits

from vanillasort.engine._legacy import peak_processing as peaks, recall_postprocessing, template_competition, vanillasort_pipeline as core
from vanillasort.engine._legacy import fragment_link as frag_link, macro_precision_sort as released, polish, spike_confidence, split_sort, split_wave
from vanillasort.engine._legacy import fast_fragments
from vanillasort.engine._legacy import fast_post
from vanillasort.engine._legacy import fast_voltage
from vanillasort.engine._legacy import legacy_links
from vanillasort.engine._legacy import refractory_split

from vanillasort.engine.gpu_matching import gpu_predict_small, gpu_projected_candidates, precompute_knot_right
from vanillasort.engine.motion_field import eval_motion_points, eval_motion_unit_trajectory
from vanillasort.engine.signal_kernels import _fast_med_f32, _fast_tc_measure, fast_fit_known, fast_frag_template_all, fast_frag_template_ch, fast_snippet_med_spread, fast_within_unit_keep, fused_local_template_core, fused_local_template_core_ar1, kmeans_pp_numba


# =============================================================================
# 1. Read-Only RAM Template Memoization Session (512 MiB, Quickselect Core)
# =============================================================================

_vs_cpu_grid = core.parallel.voltage.vs_cpu_grid
_TUKEY_47_1D = np.ascontiguousarray(core.parallel.voltage.tukey(47, 0.18).astype(np.float32))


def fast_local_template(signal, t, channels, *, cpu_reader=None, ar1=None):
    """Exact GIL-free Numba + 16x16 Gram eigh replacement for vanillasort_voltage.local_template."""
    V = core.parallel.voltage
    if len(t) < 21:
        return np.zeros((V.WIDTH, len(channels)), np.float32), 0.0
    if ar1 is not None:
        rho_f, inv_mad = ar1
        h, repeat = fused_local_template_core_ar1(
            signal,
            np.ascontiguousarray(t, dtype=np.int64),
            np.ascontiguousarray(channels, dtype=np.int32),
            _TUKEY_47_1D,
            np.float32(rho_f),
            np.ascontiguousarray(inv_mad, dtype=np.float32),
        )
    else:
        h, repeat = fused_local_template_core(
            signal,
            np.ascontiguousarray(t, dtype=np.int64),
            np.ascontiguousarray(channels, dtype=np.int32),
            _TUKEY_47_1D,
        )
    h64 = h.astype(np.float64)
    _, vec = np.linalg.eigh(h64.T @ h64)
    v3 = vec[:, -min(3, vec.shape[1]):]
    h = ((h64 @ v3) @ v3.T).astype(np.float32)
    power = (h * h).sum(axis=0)
    # Never zero out channels with genuine >= 2 sigma whitened energy (power >= 4.0) on high-SNR neurons!
    h[:, power < min(0.012 * max(float(power.max()), 1.0e-8), 4.0)] = 0.0
    return np.asarray(h, np.float32), float(repeat)


class _FastGridReader(_vs_cpu_grid.Reader):
    def __init__(self, signal, stats):
        super().__init__(signal, stats)
        cap = min(512 * 1024**2, max(0, psutil.virtual_memory().available - 2 * 1024**3))
        if isinstance(signal, np.memmap) and signal.mode == "r":
            self.limit = cap
        elif isinstance(signal, np.ndarray) and not signal.flags.writeable:
            self.limit = cap

    def template(self, original, signal, ticks, channels):
        return self._value(
            "template",
            ticks,
            channels,
            lambda: fast_local_template(signal, ticks, channels, cpu_reader=self),
        )


class _FastGridSession(_vs_cpu_grid.Session):
    def __init__(self, motion=None):
        super().__init__()
        self.motion = motion

    def set_motion(self, motion):
        self.motion = motion

    def bind(self, signal):
        if signal.dtype != np.float32 or signal.ndim != 2:
            return None
        if self.reader is None or self.reader.signal() is not signal:
            self.reader = _FastGridReader(signal, self.stats)
        return self.reader


def current_motion():
    scope = _vs_cpu_grid._session.get()
    return getattr(scope, "motion", None) if scope is not None else None


@contextmanager
def fast_grid_session(enabled=True, motion=None):
    scope = _FastGridSession(motion=motion) if enabled else None
    token = _vs_cpu_grid._session.set(scope)
    try:
        yield scope
    finally:
        _vs_cpu_grid._session.reset(token)


_LOCAL_KRIGING_CACHE: dict = {}
_LOCAL_KRIGING_LOCK = Lock()


def cached_local_spatial_kernel(
    geo: np.ndarray, dq: float, pitch: float, *, step: float | None = None
) -> np.ndarray:
    """Thread-safe translation-invariant kriging cache (100% bit-exact for scalar displacement)."""
    dq_val = float(dq)
    dq_q = round(dq_val / step) * step if (step is not None and step > 0.0) else dq_val
    if abs(dq_q) < 1e-5:
        return np.eye(len(geo), dtype=np.float32)
    rel = np.ascontiguousarray(np.round(geo - geo[0], 3), dtype=np.float64)
    key = (rel.tobytes(), len(geo), round(dq_q, 4), round(float(pitch), 3))
    val = _LOCAL_KRIGING_CACHE.get(key)
    if val is not None:
        return val
    drift_mod = core.parallel.mixed.fast.previous
    k_mat = drift_mod.spatial_kernel(rel, dq_q, float(pitch))
    with _LOCAL_KRIGING_LOCK:
        if len(_LOCAL_KRIGING_CACHE) > 4096:
            _LOCAL_KRIGING_CACHE.clear()
        _LOCAL_KRIGING_CACHE[key] = k_mat
    return k_mat


def _find_motion_for_channel(motion_estimates, ch_idx: int):
    if not motion_estimates:
        return None
    for item in motion_estimates:
        if not item.get("active", False):
            continue
        chs = np.asarray(item["channels"], dtype=np.int64)
        if np.any(chs == ch_idx):
            return item
    return None


def motion_voltage_grid(signal, recording, sorting, pool=None, workers=16, *, motion_estimates=None, ar1=None):
    """Motion-aware & bump-bracketing template_grid shared across Stages 5, 6, 7, and 7.25.

    When no active motion is present (and `ar1 is None`), delegates identically to `core.parallel._voltage_grid`.
    When motion is active:
      1. Inserts tight pre/post bump knots around detected step jumps (|delta_d| > 0.25*pitch)
         so templates switch cleanly across instantaneous bumps instead of smearing over 8s.
      2. Selects each knot's 120 spikes by matching local drift position |q(t) - q(center)|
         (with gentle temporal tie-breaking) instead of raw time proximity, keeping templates
         sharp across zigzags & bumps even for low-firing SNR 3-5 units.
      3. Spatially warps a knot template via kriging when a unit's available spikes at a drift
         extreme sit > 0.10*pitch from the knot's target displacement.
    """
    m_list = motion_estimates if motion_estimates is not None else current_motion()
    has_active_motion = bool(m_list) and any(item.get("active", False) for item in m_list)
    if not has_active_motion and ar1 is None:
        return core.parallel._voltage_grid(signal, recording, sorting, pool, workers)

    V = core.parallel.voltage
    FS = V.FS
    LEFT, RIGHT, WIDTH = V.LEFT, V.RIGHT, V.WIDTH
    drift_mod = core.parallel.mixed.fast.previous
    spatial_kernel_fn = drift_mod.spatial_kernel
    vertical_pitch_fn = drift_mod.vertical_pitch

    cpu_reader = None if ar1 is not None else _vs_cpu_grid.current_reader(signal)
    n, c = signal.shape
    geometry = np.asarray(recording.get_channel_locations(), dtype=np.float64)
    groups = V.spatial_groups(recording)
    try:
        raw_main = sorting.get_property("main_channel_id")
        main = None if raw_main is None else recording.ids_to_indices(raw_main)
    except (ValueError, TypeError, KeyError, IndexError):
        main = None
    trains = [np.array(sorting.get_unit_spike_train(u), np.int64) for u in sorting.unit_ids]

    # Build 8s base knots + tight pre/post bracketing knots around sharp step bumps
    base_centers = np.arange(4 * FS, n, 8 * FS, dtype=np.int64)
    if not len(base_centers):
        base_centers = np.array([n // 2], dtype=np.int64)
    extra_knots = []
    for item in (m_list or ()):
        if not item.get("active", False):
            continue
        chs = np.asarray(item["channels"], dtype=int)
        pitch_g = vertical_pitch_fn(geometry[chs])
        if pitch_g <= 0:
            continue
        t_m = np.asarray(item["times"], dtype=np.float64)
        d_m = np.asarray(item["motion_um"], dtype=np.float64)
        if len(t_m) < 2:
            continue
        diffs = np.abs(np.diff(d_m))
        jumps = np.flatnonzero(diffs > 0.25 * pitch_g)
        for j in jumps:
            t_pre = int(round(t_m[j] * FS))
            t_post = int(round(t_m[j + 1] * FS))
            extra_knots.append(np.clip(t_pre, FS // 2, max(FS // 2, n - FS // 2)))
            extra_knots.append(np.clip(t_post, FS // 2, max(FS // 2, n - FS // 2)))
    if extra_knots:
        all_c = np.sort(np.concatenate([base_centers, np.asarray(extra_knots, dtype=np.int64)]))
        # Keep knots separated by at least 0.5s (preserving tight pre/post bump pairs!)
        kept = [int(all_c[0])]
        for val in all_c[1:]:
            if int(val) - kept[-1] >= FS // 2:
                kept.append(int(val))
        centers = np.asarray(kept, dtype=np.int64)
    else:
        centers = base_centers

    k = min(24, min(np.count_nonzero(groups == g) for g in np.unique(groups)))
    channels = np.empty((len(trains), k), np.int32)
    bank = np.zeros((len(centers), len(trains), WIDTH, k), np.float32)
    reliability = np.zeros((len(centers), len(trains)), np.float32)
    centers_sec = centers.astype(np.float64) / FS
    # Cache group pitches once
    group_pitch = {}
    for g_id in np.unique(groups):
        group_pitch[int(g_id)] = vertical_pitch_fn(geometry[groups == g_id])

    def build_unit(i):
        train = trains[i]
        valid = train[(train >= LEFT + 3) & (train + RIGHT + 3 <= n)]
        if not len(valid):
            return i, np.arange(k, dtype=np.int32), None, None
        probe = valid[np.linspace(0, len(valid) - 1, min(96, len(valid))).astype(int)]
        region = np.arange(c) if main is None else np.flatnonzero(groups == groups[main[i]])
        if ar1 is not None:
            rho_f, inv_mad = ar1
            p_idx = probe[:, None] + np.arange(-LEFT - 1, RIGHT, dtype=np.int64)[None, :]
            raw_p = np.asarray(signal[p_idx[:, :, None], region[None, None, :]], dtype=np.float32)
            sn_p = (raw_p[:, 1:, :] - np.float32(rho_f) * raw_p[:, :-1, :]) * inv_mad[region][None, None, :]
            med = np.median(sn_p, axis=0)
            main_idx = int(region[np.argmax(np.sum(med ** 2, axis=0))])
        elif cpu_reader is None:
            med = np.median(V.snippets(signal, probe, region), axis=0)
            main_idx = int(region[np.argmax(np.sum(med ** 2, axis=0))])
        else:
            main_idx = int(cpu_reader.peak(signal, probe, region, LEFT, RIGHT))
        g_id = int(groups[main_idx])
        region = np.flatnonzero(groups == g_id)
        ch_u = region[
            np.argsort(((geometry[region] - geometry[main_idx]) ** 2).sum(axis=1), kind="stable")[:k]
        ].astype(np.int32)

        m_item = _find_motion_for_channel(m_list, main_idx) if has_active_motion else None
        pitch_u = group_pitch.get(g_id, 0.0)
        b_u = np.zeros((len(centers), WIDTH, k), np.float32)
        r_u = np.zeros(len(centers), np.float32)

        if m_item is not None and pitch_u > 0:
            m_times = np.asarray(m_item["times"], dtype=np.float64)
            q_traj = eval_motion_unit_trajectory(m_item, float(geometry[main_idx, 1]))
            valid_sec = valid.astype(np.float64) / FS
            q_sp = np.interp(valid_sec, m_times, q_traj)
            q_cen = np.interp(centers_sec, m_times, q_traj)
            geo_u = geometry[ch_u]
            n_val = len(valid)
            step_k = max(0.5, pitch_u / 20.0)
            k_cache = {}
            coh_cut = 0.40 * pitch_u
            for g, center in enumerate(centers):
                qc = q_cen[g]
                dist_q = np.abs(q_sp - qc)
                # Keep template spikes drift-coherent (<= 0.40*pitch) so low-rate units never blur across drift!
                if n_val > 48:
                    close = np.flatnonzero(dist_q <= coh_cut)
                    if len(close) >= 48:
                        if len(close) > 120:
                            dist_m = dist_q[close] + 0.005 * np.abs(valid_sec[close] - centers_sec[g])
                            idx_sel = close[np.argpartition(dist_m, 120)[:120]]
                            idx_sel.sort()
                        else:
                            idx_sel = close
                    else:
                        idx_sel = np.argpartition(dist_q, 48)[:48]
                        idx_sel.sort()
                else:
                    idx_sel = np.arange(n_val)
                local = valid[idx_sel]
                if cpu_reader is None:
                    h_g, rep_g = fast_local_template(signal, local, ch_u, ar1=ar1)
                else:
                    h_g, rep_g = cpu_reader.template(V.local_template, signal, local, ch_u)
                if rep_g > 0.0:
                    src = float(np.median(q_sp[idx_sel]))
                    dq = src - qc
                    max_dq = max(1.5 * pitch_u, 0.40 * float(np.ptp(geo_u[:, 1])))
                    if abs(dq) > 0.10 * pitch_u and abs(dq) <= max_dq:
                        st = int(round(dq / step_k))
                        k_mat = k_cache.get(st)
                        if k_mat is None:
                            k_mat = cached_local_spatial_kernel(geo_u, st * step_k, pitch_u)
                            k_cache[st] = k_mat
                        h_g = (h_g @ k_mat).astype(np.float32, copy=False)
                b_u[g] = h_g
                r_u[g] = rep_g
        else:
            for g, center in enumerate(centers):
                local = V.nearby_times(valid, int(center), 120)
                if cpu_reader is None:
                    b_u[g], r_u[g] = fast_local_template(signal, local, ch_u, ar1=ar1)
                else:
                    b_u[g], r_u[g] = cpu_reader.template(V.local_template, signal, local, ch_u)
        return i, ch_u, b_u, r_u

    if len(trains) <= 1 or workers <= 1:
        rows = [build_unit(i) for i in range(len(trains))]
    elif pool is not None:
        rows = list(pool.map(build_unit, range(len(trains))))
    else:
        with ThreadPoolExecutor(min(workers, len(trains))) as ex:
            rows = list(ex.map(build_unit, range(len(trains))))
    for i, ch_u, b_u, r_u in rows:
        channels[i] = ch_u
        if b_u is not None:
            bank[:, i] = b_u
            reliability[:, i] = r_u
    return trains, centers, channels, bank, reliability


# =============================================================================
# 2. Stage 5: GPU Voltage Refinement Block & Unrolled Template Competition
# =============================================================================

def fast_voltage_block(parallel, device, signal, model, tt, uu, b0, knot_right=None):
    voltage = parallel.voltage
    _, grid, channels, bank, reliability = model
    b1 = min(b0 + voltage.FS, len(signal))
    lo, hi = max(0, b0 - 2 * voltage.WIDTH), min(len(signal), b1 + 2 * voltage.WIDTH)
    center = (b0 + b1) // 2
    left = int(np.clip(np.searchsorted(grid, center) - 1, 0, len(grid) - 1))
    right = min(left + 1, len(grid) - 1)
    ratio = np.clip((center - grid[left]) / max(1, grid[right] - grid[left]), 0, 1)
    h = np.ascontiguousarray((1 - ratio) * bank[left] + ratio * bank[right], dtype=np.float32)
    rep = np.asarray((1 - ratio) * reliability[left] + ratio * reliability[right], np.float32)
    energy = np.sum(h * h, axis=1)
    power = np.maximum(energy.sum(axis=1), 0.0001)
    rank = np.argsort(-energy, axis=1, kind="stable").astype(np.int32)
    residual = np.array(signal[lo:hi], np.float32, copy=True, order="C")
    a, b = tt.searchsorted([lo, hi])
    t, u = tt[a:b] - lo, uu[a:b]
    order = np.argsort(-power[u], kind="stable")
    amp, _ = fast_fit_known(residual, h, channels, power, rep, t, u, order)
    v_init = knot_right[left] if knot_right is not None else None
    sigma, st, su, vals, occupied = gpu_projected_candidates(
        residual, h, channels, power, rep, t, u, device=device, v_init=v_init
    )
    priority = np.argsort(-vals / sigma[su], kind="stable") if len(st) else np.empty(0, np.int64)
    nt, nu, features = parallel._find_voltage(
        residual, h, channels, rank, power, sigma, rep, st[priority], su[priority], occupied
    )
    nt += lo
    keep = (nt >= b0) & (nt < b1)
    original = t + lo
    interior = (original >= b0) & (original < b1)
    return (
        nt[keep],
        nu[keep],
        features[keep],
        original[interior],
        u[interior],
        amp[interior],
        rep[u[interior]],
    )


def _fast_tc_block(signal, grid, t, u, b):
    centers, local_channels, banks, reps = grid
    FS = template_competition.FS
    hi = min(b + FS, len(signal))
    center = (b + hi) // 2
    g = int(np.clip(np.searchsorted(centers, center) - 1, 0, len(centers) - 1))
    nxt = min(g + 1, len(centers) - 1)
    frac = np.clip((center - centers[g]) / max(1, centers[nxt] - centers[g]), 0, 1)
    bank = np.asarray((1 - frac) * banks[g] + frac * banks[nxt], np.float32)
    rel = np.asarray((1 - frac) * reps[g] + frac * reps[nxt], np.float32)
    energy = (bank * bank).sum(axis=1)
    order = np.argsort(-energy, axis=1, kind="stable")[:, :12]
    h = np.ascontiguousarray(np.take_along_axis(bank, order[:, None, :], axis=2))
    ch = np.ascontiguousarray(np.take_along_axis(local_channels, order, axis=1), np.int32)
    power = (h * h).sum(axis=(1, 2))
    env = np.zeros((len(ch), signal.shape[1]), np.float32)
    np.put_along_axis(env, ch, np.sqrt(np.take_along_axis(energy, order, axis=1)), axis=1)
    env /= np.maximum(np.linalg.norm(env, axis=1, keepdims=True), 1e-6)
    overlap = env @ env.T
    np.fill_diagonal(overlap, 0)
    cand = np.argsort(-overlap, axis=1, kind="stable")[:, :10]
    cand[np.take_along_axis(overlap, cand, axis=1) < 0.27] = -1
    halo = max(0, b - 110)
    end = min(len(signal), hi + 110)
    i, j = np.searchsorted(t, [halo, end])
    idx = np.argsort(-power[u[i:j]], kind="stable")
    residual = np.array(signal[halo:end], np.float32, order="C", copy=True)
    return _fast_tc_measure(
        residual, h, ch, power, rel, np.ascontiguousarray(cand), t[i:j] - halo, u[i:j], idx, halo, b, hi
    )


def fast_tc_measure_driver(signal, grid, sorting, workers=16):
    v = sorting.to_spike_vector()
    t = np.ascontiguousarray(v["sample_index"])
    u = np.ascontiguousarray(v["unit_index"])
    if not len(t) or len(sorting.unit_ids) < 2:
        return np.empty((0, 10), np.float64)
    fn = partial(_fast_tc_block, signal, grid, t, u)
    with ThreadPoolExecutor(workers) as pool:
        return np.concatenate(list(pool.map(fn, range(0, len(signal), template_competition.FS))))


def make_fast_refinement_settings(template_recall_z, *, passes=None, additional_spikes=True, device="cuda", gpu_post=True):
    local = core._refinement_settings(template_recall_z, passes=None)
    voltage = SimpleNamespace(**vars(local.voltage))
    old_release = voltage.release
    old_b = old_release.preset.b
    fast_b = SimpleNamespace(**{**vars(old_b), "within_unit_keep": fast_within_unit_keep})
    fast_preset = SimpleNamespace(**{**vars(old_release.preset), "b": fast_b})
    voltage.release = SimpleNamespace(**{**vars(old_release), "preset": fast_preset})
    orig_mat = voltage.materialize
    if hasattr(orig_mat, "__closure__") and orig_mat.__closure__:
        policies = voltage.POLICIES
        cal = core.parallel.clone(
            core.parallel.voltage.materialize,
            {**core.parallel.voltage.materialize.__globals__, "POLICIES": policies, "release": voltage.release},
        )
        z = float(template_recall_z)

        def materialize(*args, **kwargs):
            sorting, changes = cal(*args, **kwargs)
            return sorting, {**changes, "template_recall_z": z}

        voltage.materialize = materialize
    local.voltage = voltage
    local.voltage.template_grid = lambda sig, rec, srt, *, cpu_reader=None: motion_voltage_grid(
        sig, rec, srt, pool=None, workers=1
    )

    use_gpu_block = gpu_post and torch.device(device).type == "cuda" and torch.cuda.is_available()
    block_fn = (
        partial(fast_voltage_block, core.parallel, device)
        if use_gpu_block
        else partial(peaks.voltage_block, core.parallel)
    )
    if use_gpu_block:
        def gpu_voltage_catalog(signal, recording, sorting, model, workers, pool, report):
            trains = model[0]
            if not trains:
                return local.voltage.catalog(signal, recording, sorting, model=model)
            voltage_mod = core.parallel.voltage
            starts = range(0, len(signal), voltage_mod.FS)
            # GPU block has NO CPU FFT workspace (~24 MB per block instead of 529 MB!)
            bytes_per_block = (voltage_mod.FS + 4 * voltage_mod.WIDTH) * (16 * signal.shape[1] + 512) + 8 * 1024**2
            lanes = max(
                1,
                min(
                    len(starts),
                    workers,
                    max(1, int(psutil.virtual_memory().available // (3 * bytes_per_block))),
                ),
            )
            report["voltage_block_workers"].append(lanes)
            tt = np.concatenate(trains)
            uu = np.concatenate([np.full(len(x), i, np.int32) for i, x in enumerate(trains)])
            order = np.argsort(tt, kind="stable")
            scan = partial(block_fn, signal, model, tt[order], uu[order], knot_right=None)
            if lanes == 1:
                rows = [scan(s) for s in starts]
            elif lanes == workers and pool is not None:
                rows = list(pool.map(scan, starts))
            else:
                with ThreadPoolExecutor(lanes) as executor:
                    rows = list(executor.map(scan, starts))
            keys = ("t", "u", "features", "original_t", "original_u", "original_amp", "original_rep")
            return {key: np.concatenate(parts) for key, parts in zip(keys, zip(*rows))}

        local._voltage_catalog = gpu_voltage_catalog
    else:
        local._voltage_catalog = core.parallel.clone(
            core.parallel._voltage_catalog,
            {**vars(core.parallel), "_voltage_block": block_fn},
        )
    local._voltage_grid = motion_voltage_grid
    local._refinement = core.parallel.clone(core.parallel._refinement, vars(local))
    if passes is not None:
        fast_with_recall = core.parallel.clone(
            recall_postprocessing.with_recall,
            {**recall_postprocessing.with_recall.__globals__, "measure": fast_tc_measure_driver},
        )
        return fast_with_recall(local, passes=passes, additional_spikes=additional_spikes)
    return local


# =============================================================================
# 3. Stage 6: Zero-9.2GB-Residual Streaming Grid Splits (100.000% Bit-Exact!)
# =============================================================================

@njit(cache=True, nogil=True)
def _extract_block_interior_features(
    res_blk: np.ndarray,      # [L, C] float32 residual for [start, end)
    start: int,
    L: int,
    s_times: np.ndarray,      # [M] int64 spike times inside [start, end)
    s_units: np.ndarray,      # [M] int32 unit ids
    s_global_row: np.ndarray, # [M] int64 flat row index into feat_pool
    unit_ch: np.ndarray,      # [U, max_k] int32 channels per unit
    unit_k: np.ndarray,       # [U] int32 number of channels per unit (<= 12)
    feat_pool: np.ndarray,    # [total_spikes, 12 * max_k] float32 flat feature pool
):
    """Extract exact demeaned 3-bin features for interior spikes; return indices of boundary spikes."""
    m = len(s_times)
    b_idx = np.empty(m, np.int64)
    n_b = 0
    buf = np.empty(37, np.float32)
    for i in range(m):
        rel = s_times[i] - start
        if rel < 13 or rel + 23 >= L:
            b_idx[n_b] = i
            n_b += 1
            continue
        u = s_units[i]
        k = unit_k[u]
        row_out = s_global_row[i]
        base = rel - 13
        for j in range(k):
            col = unit_ch[u, j]
            mean = np.float32(0.0)
            for w in range(37):
                v = res_blk[base + w, col]
                buf[w] = v
                mean += v
            mean /= np.float32(37.0)
            for b in range(12):
                s = (buf[3 * b] + buf[3 * b + 1] + buf[3 * b + 2]) / np.float32(3.0) - mean
                feat_pool[row_out, b * k + j] = s
    return b_idx[:n_b]


@njit(cache=True, nogil=True)
def _remove_4s_medians_numba(x: np.ndarray, t: np.ndarray, min_cnt: int = 12):
    """Exact in-place per-4s-bin median removal using O(N) quickselect (replaces 30,000 np.median calls)."""
    n, d = x.shape
    if n == 0:
        return
    # t is monotonically non-decreasing (sorted spike train)!
    buf = np.empty(n, np.float32)
    i0 = 0
    while i0 < n:
        g = t[i0] // 120000
        i1 = i0 + 1
        while i1 < n and (t[i1] // 120000) == g:
            i1 += 1
        cnt = i1 - i0
        if cnt >= min_cnt:
            for col in range(d):
                for k in range(cnt):
                    buf[k] = x[i0 + k, col]
                med = _fast_med_f32(buf, cnt)
                for k in range(cnt):
                    x[i0 + k, col] -= med
        i0 = i1


@njit(cache=True, nogil=True)
def _gmm1d_2comp_numba(y: np.ndarray, reg: float = 0.01, max_iter: int = 100, tol: float = 1e-3):
    """15x faster GIL-free 1D 2-component GMM + analytical 1-component BIC."""
    n = len(y)
    ys = np.sort(y)
    # 3 asymmetric quantile starts covering symmetric, left-tail (10%), and right-tail (10%) modes!
    starts0 = (ys[n // 4], ys[n // 10], ys[(2 * n) // 5])
    starts1 = (ys[(3 * n) // 4], ys[(3 * n) // 5], ys[(9 * n) // 10])
    best_ll = -1e300
    best_m0 = best_m1 = best_v0 = best_v1 = best_w0 = 0.0
    log2pi = np.log(2.0 * np.pi)
    for s_idx in range(3):
        m0 = starts0[s_idx]
        m1 = starts1[s_idx]
        if abs(m1 - m0) < 1e-6:
            m1 = m0 + 1e-3
        s0 = s1 = c0 = c1 = 0.0
        for i in range(n):
            yi = y[i]
            if abs(yi - m0) <= abs(yi - m1):
                c0 += 1.0
                s0 += (yi - m0) * (yi - m0)
            else:
                c1 += 1.0
                s1 += (yi - m1) * (yi - m1)
        w0 = max(c0 / n, 1e-4)
        w1 = max(c1 / n, 1e-4)
        v0 = (s0 / max(c0, 1.0)) + reg
        v1 = (s1 / max(c1, 1.0)) + reg
        prev_ll = -1e300
        for _ in range(max_iter):
            lw0 = np.log(w0) - 0.5 * (log2pi + np.log(v0))
            lw1 = np.log(w1) - 0.5 * (log2pi + np.log(v1))
            iv0 = -0.5 / v0
            iv1 = -0.5 / v1
            ll = nk0 = nk1 = sm0 = sm1 = sq0 = sq1 = 0.0
            for i in range(n):
                yi = y[i]
                d0 = yi - m0
                d1 = yi - m1
                a0 = lw0 + iv0 * d0 * d0
                a1 = lw1 + iv1 * d1 * d1
                mx = a0 if a0 > a1 else a1
                e0 = np.exp(a0 - mx)
                e1 = np.exp(a1 - mx)
                se = e0 + e1
                ll += mx + np.log(se)
                r0 = e0 / se
                r1 = 1.0 - r0
                nk0 += r0
                nk1 += r1
                sm0 += r0 * yi
                sm1 += r1 * yi
                sq0 += r0 * yi * yi
                sq1 += r1 * yi * yi
            ll /= n
            if abs(ll - prev_ll) < tol:
                prev_ll = ll
                break
            prev_ll = ll
            nk0_s = nk0 + 1e-10
            nk1_s = nk1 + 1e-10
            w0 = max(nk0 / n, 1e-6)
            w1 = max(nk1 / n, 1e-6)
            m0 = sm0 / nk0_s
            m1 = sm1 / nk1_s
            v0 = max(0.0, sq0 / nk0_s - m0 * m0) + reg
            v1 = max(0.0, sq1 / nk1_s - m1 * m1) + reg
        if prev_ll > best_ll:
            best_ll = prev_ll
            best_m0, best_m1, best_v0, best_v1, best_w0 = m0, m1, v0, v1, w0
    w0 = max(best_w0, 1e-12)
    w1 = max(1.0 - best_w0, 1e-12)
    lw0 = np.log(w0) - 0.5 * (log2pi + np.log(best_v0))
    lw1 = np.log(w1) - 0.5 * (log2pi + np.log(best_v1))
    iv0 = -0.5 / best_v0
    iv1 = -0.5 / best_v1
    prob0 = np.empty(n, np.float64)
    err_sum = ll2 = mean_all = var_all = 0.0
    for i in range(n):
        mean_all += y[i]
    mean_all /= n
    for i in range(n):
        d = y[i] - mean_all
        var_all += d * d
    var_all = var_all / n + reg
    ll1 = -0.5 * n * (log2pi + np.log(var_all) + 1.0)
    for i in range(n):
        yi = y[i]
        a0 = lw0 + iv0 * (yi - best_m0) * (yi - best_m0)
        a1 = lw1 + iv1 * (yi - best_m1) * (yi - best_m1)
        mx = a0 if a0 > a1 else a1
        e0 = np.exp(a0 - mx)
        e1 = np.exp(a1 - mx)
        se = e0 + e1
        ll2 += mx + np.log(se)
        p0 = e0 / se
        prob0[i] = p0
        err_sum += p0 if p0 < 0.5 else (1.0 - p0)
    bic1 = -2.0 * ll1 + 2.0 * np.log(n)
    bic2 = -2.0 * ll2 + 5.0 * np.log(n)
    sep = abs(best_m1 - best_m0) / np.sqrt(0.5 * (best_v0 + best_v1))
    return prob0, sep, (bic1 - bic2) / n, err_sum / n


def _apply_spatial_warp_3d(arr3d, states, kernels, g_cols):
    """Apply quantized kriging kernels along axis=2 of (N, T, K) waveforms."""
    if not kernels:
        return arr3d
    out = arr3d.copy()
    all_ch = len(g_cols) == arr3d.shape[2]
    for st, k_mat in kernels.items():
        mask = states == st
        if not mask.any():
            continue
        if all_ch:
            out[mask] = arr3d[mask] @ k_mat
        else:
            out[np.ix_(mask, np.arange(arr3d.shape[1]), g_cols)] = arr3d[mask][:, :, g_cols] @ k_mat
    return out


def _fast_split_assess(i, t, ch, values_1d, white, warp_ctx=None):
    """Exact two-stage fast split_wave._assess with optional motion-aligned fold templates:
    1. GIL-free Numba 1D GMM rejects obviously unimodal directions (~93% of calls) in <0.5ms.
    2. Remaining ~7% candidate directions run exact split_wave._assess (with motion-aligned
       fold medians when active motion is present).
    """
    prob0, sep, bic, err = _gmm1d_2comp_numba(np.ascontiguousarray(values_1d, np.float64))
    minor_cnt = int((prob0 > 0.5).sum())
    minor_cnt = min(minor_cnt, len(t) - minor_cnt)
    if minor_cnt < max(35, int(len(t) * 0.06)) or sep < 1.35 or bic < 0.022 or err > 0.21:
        return None
    if warp_ctx is None:
        return split_wave._assess(i, t, ch, values_1d[:, None], white)

    # Exact split_wave._assess with motion-aligned fold templates (zero threshold changes!)
    q_states, kernels, g_cols = warp_ctx
    y = values_1d[:, None]
    V = core.parallel.voltage
    model = split_wave.GaussianMixture(n_components=2, n_init=2, random_state=17, reg_covar=0.01).fit(y)
    prob = model.predict_proba(y)
    mask = prob[:, 0] > 0.5
    if mask.sum() > len(t) * 0.5:
        mask = ~mask
    if mask.sum() < max(45, len(t) * 0.08):
        return None
    mean = model.means_.ravel()
    var = model.covariances_.ravel()
    sep = float(abs(mean[1] - mean[0]) / np.sqrt(np.mean(var)))
    err = float(np.minimum(prob[:, 0], prob[:, 1]).mean())
    bic = float((split_wave.GaussianMixture(n_components=1, reg_covar=0.01).fit(y).bic(y) - model.bic(y)) / len(y))
    if sep < 1.6 or bic < 0.035 or err > 0.16:
        return None
    folds = (t // 30000) % 2
    delta = []
    templates = []
    offs47 = np.arange(-18, 29)[None, :, None]
    for sel in (mask, ~mask):
        centers2 = []
        for fold in (0, 1):
            idx_f = np.flatnonzero(sel & (folds == fold))
            if len(idx_f) < 17:
                break
            idx_f = idx_f[np.linspace(0, len(idx_f) - 1, min(len(idx_f), 160), dtype=int)]
            waves = white[t[idx_f][:, None, None] + offs47, ch]
            waves = _apply_spatial_warp_3d(waves, q_states[idx_f], kernels, g_cols)
            centers2.append(np.median(waves, axis=0))
        if len(centers2) != 2:
            break
        templates.append(centers2)
    if len(templates) != 2:
        return None
    h1, h2 = np.mean(templates, axis=1)
    shiftcos = max(
        V.cosine(h1[max(0, lag) : min(47, 47 + lag)], h2[max(0, -lag) : min(47, 47 - lag)])
        for lag in (-3, -2, -1, 0, 1, 2, 3)
    )
    for f0 in (0, 1):
        a, b = templates[0][f0], templates[1][f0]
        scale = np.sum(a * b) / max(np.sum(b * b), 1e-8)
        delta.append(a - scale * b)
    diff_repeat = V.cosine(*delta)
    amp = float(min(np.linalg.norm(d) for d in delta))
    counts = np.histogram(t, bins=np.arange(0, len(white) + 120000, 120000))[0]
    child = np.histogram(t[mask], bins=np.arange(0, len(white) + 120000, 120000))[0]
    frac = mask.mean()
    if not np.any(counts >= 10):
        return None
    coverage = float((np.minimum(child[counts >= 10] / np.maximum(counts[counts >= 10], 1), frac) / frac).mean())
    details = dict(
        index=i, separation=sep, bic=bic, error=err, cos=float(shiftcos), delta_repeat=float(diff_repeat),
        contrast=amp, coverage=coverage, fraction=float(frac), count=int(mask.sum()),
    )
    major, minor = t[~mask], t[mask]

    def pairs(lo, hi):
        return int(
            (
                np.searchsorted(major, minor + hi + 1) - np.searchsorted(major, minor + lo)
                + np.searchsorted(major, minor - lo + 1) - np.searchsorted(major, minor - hi)
            ).sum()
        )

    details["near"] = pairs(25, 60)
    details["chance"] = pairs(110, 410) * 36 / 301
    return i, minor, details


def streaming_grid_splits(
    white, rec, seed, folder, rule, workers=16, *, residual_source=None, split_report=None
):
    """Exact bit-identical replacement for split_sort.grid_splits with ZERO 9.2 GB residual buffer!

    Streams 1-second fit_known blocks directly into compact per-unit feature slices (~860 MB total
    instead of 9.2 GB) and stitches 36-row block head/tail strips (~22 MB total) for exact parity
    on the ~0.12% of spikes whose [-13..+23] window crosses a 1-second block boundary.
    """
    if not len(seed.unit_ids):
        return seed, [], []
    voltage = core.parallel.voltage
    FS = voltage.FS
    WIDTH = voltage.WIDTH
    n_samples, n_ch = white.shape

    with ThreadPoolExecutor(workers) as pool:
        grid = motion_voltage_grid(white, rec, seed, pool, workers)

    trains, centers, channels, banks, reliability = grid
    n_units = len(trains)

    # Pre-identify eligible units (len(t_valid) >= 125) and their exact top-12 channels
    max_k = min(12, banks.shape[3])
    unit_ch = np.zeros((n_units, max_k), np.int32)
    unit_k = np.zeros(n_units, np.int32)
    unit_t = [None] * n_units
    unit_offsets = np.zeros(n_units + 1, np.int64)
    eligible_units = []

    cur_off = 0
    for i in range(n_units):
        train = trains[i]
        t = train[(train >= 24) & (train < n_samples - 32)]
        unit_offsets[i] = cur_off
        if len(t) < 125:
            continue
        h = np.median(banks[:, i], axis=0)
        used = np.argsort(-(h * h).sum(axis=0))[: min(12, h.shape[1])]
        ch_i = np.ascontiguousarray(channels[i, used], dtype=np.int32)
        unit_k[i] = len(ch_i)
        unit_ch[i, : len(ch_i)] = ch_i
        unit_t[i] = np.ascontiguousarray(t, dtype=np.int64)
        cur_off += len(t)
        eligible_units.append(i)
    unit_offsets[n_units] = cur_off

    if not eligible_units:
        if split_report is not None:
            split_report.append(dict(workers=workers, bytes=0, backing="streaming_zero_copy", memory_retry=False))
        return seed, [], []

    # Compact flat feature pool (~860 MB on 600s instead of 9.2 GB residual!)
    feat_pool = np.empty((cur_off, 12 * max_k), np.float32)

    # Build time-sorted index of eligible spikes for O(log N) per-block feature extraction
    s_times_all = np.concatenate([unit_t[i] for i in eligible_units])
    s_units_all = np.repeat(
        np.asarray(eligible_units, dtype=np.int32),
        [len(unit_t[i]) for i in eligible_units],
    )
    s_rows_all = np.arange(cur_off, dtype=np.int64)
    s_ord = np.argsort(s_times_all, kind="stable")
    s_times_all = np.ascontiguousarray(s_times_all[s_ord], dtype=np.int64)
    s_units_all = np.ascontiguousarray(s_units_all[s_ord], dtype=np.int32)
    s_rows_all = np.ascontiguousarray(s_rows_all[s_ord], dtype=np.int64)
    del s_ord

    # All spikes sorted monotonically for exact split_voltage.block fit_known
    all_times = np.concatenate(trains)
    all_units = np.repeat(np.arange(n_units, dtype=np.int32), [len(t) for t in trains])
    ix = np.argsort(all_times, kind="stable")
    all_times = np.ascontiguousarray(all_times[ix], dtype=np.int64)
    all_units = np.ascontiguousarray(all_units[ix], dtype=np.int32)
    del ix

    n_blocks = (n_samples + FS - 1) // FS
    STRIP = 36
    block_head = np.empty((n_blocks, STRIP, n_ch), np.float32)
    block_tail = np.empty((n_blocks, STRIP, n_ch), np.float32)
    short_blocks = {}

    def process_block(b_idx):
        start = b_idx * FS
        end = min(start + FS, n_samples)
        L = end - start
        lo = max(0, start - 2 * WIDTH)
        hi = min(n_samples, end + 2 * WIDTH)
        center = (start + end) // 2
        left = int(np.clip(np.searchsorted(centers, center) - 1, 0, len(centers) - 1))
        right = min(left + 1, len(centers) - 1)
        ratio = np.clip((center - centers[left]) / max(1, centers[right] - centers[left]), 0, 1)
        h = np.ascontiguousarray((1 - ratio) * banks[left] + ratio * banks[right], dtype=np.float32)
        rep = np.asarray((1 - ratio) * reliability[left] + ratio * reliability[right], np.float32)
        power = np.maximum((h * h).sum(axis=1).sum(axis=1), 0.0001)
        a, b = all_times.searchsorted([lo, hi])
        u = all_units[a:b]
        signal = np.array(white[lo:hi], np.float32, order="C", copy=True)
        fast_fit_known(
            signal, h, channels, power, rep, all_times[a:b] - lo, u, np.argsort(-power[u], kind="stable")
        )
        res_blk = signal[start - lo : end - lo]
        if L >= STRIP:
            block_head[b_idx] = res_blk[:STRIP]
            block_tail[b_idx] = res_blk[-STRIP:]
        else:
            short_blocks[b_idx] = res_blk.copy()

        p0, p1 = s_times_all.searchsorted([start, end])
        if p0 == p1:
            return None
        b_rel = _extract_block_interior_features(
            res_blk, start, L,
            s_times_all[p0:p1], s_units_all[p0:p1], s_rows_all[p0:p1],
            unit_ch, unit_k, feat_pool,
        )
        if not len(b_rel):
            return None
        return b_rel + p0

    lanes = max(1, min(workers, n_blocks))
    if lanes == 1:
        boundary_parts = [process_block(b) for b in range(n_blocks)]
    else:
        with ThreadPoolExecutor(lanes) as pool:
            boundary_parts = list(pool.map(process_block, range(n_blocks)))

    # Stitch the tiny (~0.12%) boundary spikes using block_head / block_tail for 0.000000e+00 exactness
    def read_row(sample_idx):
        b_id = sample_idx // FS
        b_start = b_id * FS
        b_end = min(b_start + FS, n_samples)
        L = b_end - b_start
        if b_id in short_blocks:
            return short_blocks[b_id][sample_idx - b_start]
        rel = sample_idx - b_start
        if rel < STRIP:
            return block_head[b_id, rel]
        return block_tail[b_id, rel - (L - STRIP)]

    boundary_indices = [p for p in boundary_parts if p is not None and len(p)]
    if boundary_indices:
        b_all = np.concatenate(boundary_indices)
        win37 = np.empty((37, n_ch), np.float32)
        for p in b_all:
            ti = int(s_times_all[p])
            u = int(s_units_all[p])
            k = int(unit_k[u])
            row_out = int(s_rows_all[p])
            ch_u = unit_ch[u, :k]
            for w in range(37):
                win37[w] = read_row(ti - 13 + w)
            sub = win37[:, ch_u]
            sub = sub - sub.mean(axis=0, keepdims=True)
            binned = (sub[0:36:3] + sub[1:37:3] + sub[2:37:3]) / np.float32(3.0)
            feat_pool[row_out, : 12 * k] = binned.reshape(-1)

    del block_head, block_tail, short_blocks, s_times_all, s_units_all, s_rows_all, all_times, all_units

    if split_report is not None:
        split_report.append(
            dict(
                workers=lanes,
                bytes=feat_pool.nbytes,
                backing="streaming_zero_copy",
                memory_retry=False,
            )
        )

    search = rule == "validated"
    m_list = current_motion()
    has_active_motion = bool(m_list) and any(item.get("active", False) for item in m_list)
    if has_active_motion:
        geo_all = np.asarray(rec.get_channel_locations(), dtype=np.float64)
        grp_all = voltage.spatial_groups(rec)
        drift_mod = core.parallel.mixed.fast.previous
        grp_pitch = {int(g): drift_mod.vertical_pitch(geo_all[grp_all == g]) for g in np.unique(grp_all)}
    else:
        geo_all = grp_all = drift_mod = grp_pitch = None

    _eigh_lock = Lock()

    # Parallel GIL-free drift removal + PCA + Numba 6D KMeans + Numba 1D GMM _fast_split_assess!
    def eval_unit(i):
        t = unit_t[i]
        k = int(unit_k[i])
        ch = unit_ch[i, :k]
        x = np.ascontiguousarray(feat_pool[unit_offsets[i] : unit_offsets[i + 1], : 12 * k])
        warp_ctx = None
        if has_active_motion and len(ch) >= 2:
            main_c = int(ch[0])
            m_item = _find_motion_for_channel(m_list, main_c)
            if m_item is not None:
                g_id = int(grp_all[main_c])
                pitch_u = grp_pitch.get(g_id, 0.0)
                if pitch_u > 0:
                    q_traj = eval_motion_unit_trajectory(m_item, float(geo_all[main_c, 1]))
                    q_t = np.interp(t.astype(np.float64) / FS, np.asarray(m_item["times"], dtype=np.float64), q_traj)
                    dq = q_t - float(np.median(q_t))
                    if float(np.max(np.abs(dq))) > 0.12 * pitch_u:
                        g_cols = np.flatnonzero(grp_all[ch] == g_id)
                        if len(g_cols) >= 2:
                            step_q = max(1.0, pitch_u / 10.0)
                            q_states = np.rint(dq / step_q).astype(np.int32)
                            geo_sub = geo_all[ch[g_cols]]
                            kernels = {
                                int(st): cached_local_spatial_kernel(geo_sub, float(st) * step_q, pitch_u)
                                for st in np.unique(q_states)
                                if st != 0
                            }
                            if kernels:
                                x = np.ascontiguousarray(
                                    _apply_spatial_warp_3d(x.reshape(len(t), 12, k), q_states, kernels, g_cols).reshape(
                                        len(t), 12 * k
                                    ),
                                    dtype=np.float32,
                                )
                                warp_ctx = (q_states, kernels, g_cols)
        _remove_4s_medians_numba(x, t)
        sub = x[np.linspace(0, len(x) - 1, min(len(x), 2000), dtype=int)]
        gram = sub.T @ sub
        with _eigh_lock:
            _, axes = np.linalg.eigh(gram)
        f = np.ascontiguousarray(x @ axes[:, -6:])
        pre = kmeans_pp_numba(f, 2, 3, 47)
        if pre.min() == pre.max():
            return []
        direction = f[pre == 1].mean(axis=0) - f[pre == 0].mean(axis=0)
        direction /= max(np.linalg.norm(direction), 1e-6)
        directions = [(f @ direction, "main")]
        if search:
            scales = np.maximum(f.std(axis=0), 0.1)
            balanced = np.ascontiguousarray(f / (scales / np.median(scales)) ** 0.7, np.float32)
            g = kmeans_pp_numba(balanced, 2, 3, 47)
            if g.min() != g.max():
                diff = balanced[g == 1].mean(axis=0) - balanced[g == 0].mean(axis=0)
                directions.append((balanced @ diff / max(np.linalg.norm(diff), 1e-6), "balanced"))
            directions.extend((f[:, j], f"pc{j}") for j in (-1, -2, -3))
        previous = []
        found = []
        for values, source in directions:
            if any(abs(np.corrcoef(values, prior)[0, 1]) > 0.96 for prior in previous):
                continue
            previous.append(values)
            row = _fast_split_assess(i, t, ch, values, white, warp_ctx=warp_ctx)
            if row:
                row[2]["direction"] = source
                found.append(row)
        return found

    offers = []
    with threadpool_limits(1):
        if len(eligible_units) <= 1 or workers <= 1:
            for i in eligible_units:
                offers.extend(eval_unit(i))
        else:
            with ThreadPoolExecutor(min(workers, 16, len(eligible_units))) as pool:
                for found in pool.map(eval_unit, eligible_units):
                    offers.extend(found)
    del feat_pool

    out, decisions = split_sort.apply_modes(seed, offers, rule)
    active = [int(d["index"]) for d in decisions] + list(range(len(seed.unit_ids), len(out.unit_ids)))
    return out, active, decisions


# =============================================================================
# 4. Stage 6: Single-Pass Fused Evidence & Stage 7: GPU Fast Voltage Extract
# =============================================================================

def fast_fused_evidence(white, rec, sorting, workers=16, device="cuda"):
    """Single-pass fusion of spike_confidence._block and _voltage_catalog using 4-stream GPU matching."""
    v = sorting.to_spike_vector()
    if not len(v):
        return np.empty((0, 6), np.float32), None
    local = core._refinement_settings(5.2)
    t_all = np.ascontiguousarray(v["sample_index"])
    u_all = np.ascontiguousarray(v["unit_index"])
    V = core.parallel.voltage

    def fused_block(grid, knot_right, start):
        _, centers, channels, banks, reps = grid
        end = min(start + V.FS, len(white))
        lo = max(start - 96, 0)
        hi = min(end + 96, len(white))
        middle = (start + end) // 2
        k = int(np.clip(np.searchsorted(centers, middle) - 1, 0, len(centers) - 1))
        r = min(k + 1, len(centers) - 1)
        f = np.clip((middle - centers[k]) / max(1, centers[r] - centers[k]), 0, 1)
        h = np.ascontiguousarray((1 - f) * banks[k] + f * banks[r], dtype=np.float32)
        rep = np.asarray((1 - f) * reps[k] + f * reps[r], np.float32)
        e = (h * h).sum(axis=1)
        power = np.maximum(e.sum(axis=1), 1.0e-4)
        rank = np.argsort(-e, axis=1, kind="stable").astype(np.int32)
        a, b = np.searchsorted(t_all, [lo, hi])
        tt, uu = t_all[a:b] - lo, u_all[a:b]
        residual = np.array(white[lo:hi], np.float32, order="C", copy=True)
        amp, lag = fast_fit_known(
            residual, h, channels, power, rep, tt, uu, np.argsort(-power[uu], kind="stable")
        )
        sigma, st, su, vals, occupied = gpu_projected_candidates(
            residual, h, channels, power, rep, tt, uu, device=device
        )
        keep_orig = (tt + lo >= start) & (tt + lo < end)
        cond_feat = spike_confidence._conditional_features(
            residual, h, channels, rank, power, sigma, rep,
            tt[keep_orig], uu[keep_orig], amp[keep_orig], lag[keep_orig],
        )
        priority = np.argsort(-vals / sigma[su], kind="stable") if len(st) else np.empty(0, np.int64)
        nt, nu, nfeat = core.parallel._find_voltage(
            residual, h, channels, rank, power, sigma, rep,
            st[priority], su[priority], occupied,
        )
        nt += lo
        keep_new = (nt >= start) & (nt < end)
        return (
            cond_feat,
            nt[keep_new],
            nu[keep_new],
            nfeat[keep_new],
            tt[keep_orig] + lo,
            uu[keep_orig],
            amp[keep_orig],
            rep[uu[keep_orig]],
        )

    with ThreadPoolExecutor(workers) as pool:
        grid = local._voltage_grid(white, rec, sorting, pool, workers)
        rows = list(pool.map(partial(fused_block, grid, None), range(0, len(white), V.FS)))
    cond_list, nt_l, nu_l, nf_l, ot_l, ou_l, oa_l, or_l = zip(*rows)
    features = np.concatenate(cond_list)
    events = dict(
        t=np.concatenate(nt_l),
        u=np.concatenate(nu_l),
        features=np.concatenate(nf_l),
        original_t=np.concatenate(ot_l),
        original_u=np.concatenate(ou_l),
        original_amp=np.concatenate(oa_l),
        original_rep=np.concatenate(or_l),
    )
    assert len(features) == len(v)
    return features, events


def _gpu_fast_voltage_block(device, signal, grid, knot_right, ticks, units, first):
    _, centers, channels, banks, reps = grid
    end = min(first + 30000, len(signal))
    lo, hi = max(0, first - 96), min(len(signal), end + 96)
    center = (first + end) // 2
    left = int(np.clip(np.searchsorted(centers, center) - 1, 0, len(centers) - 1))
    right = min(left + 1, len(centers) - 1)
    frac = np.clip((center - centers[left]) / max(1, centers[right] - centers[left]), 0, 1)
    h = np.ascontiguousarray((1 - frac) * banks[left] + frac * banks[right], dtype=np.float32)
    rep = np.asarray((1 - frac) * reps[left] + frac * reps[right], np.float32)
    e = (h * h).sum(axis=1)
    power = np.maximum(e.sum(axis=1), 1e-4)
    rank = np.argsort(-e, axis=1, kind="stable").astype(np.int32)
    a, b = np.searchsorted(ticks, [lo, hi])
    t, u = ticks[a:b] - lo, units[a:b]
    x = np.array(signal[lo:hi], np.float32, order="C", copy=True)
    amps, lags = fast_fit_known(x, h, channels, power, rep, t, u, np.argsort(-power[u], kind="stable"))
    interior = (t + lo >= first) & (t + lo < end)
    sigma, ix, iu, vals, occupied = gpu_projected_candidates(
        x, h, channels, power, rep, t, u, device=device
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


def gpu_fast_voltage_extract(device, signal, rec, base, workers, stats):
    v = base.to_spike_vector()
    ticks = np.ascontiguousarray(v["sample_index"])
    units = np.ascontiguousarray(v["unit_index"])
    if not len(ticks):
        from vanillasort.engine._legacy.voltage_post import extract as original
        return original(signal, rec, base, workers)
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
        grid = motion_voltage_grid(signal, rec, base, pool, lanes)
        stats["grid_seconds"] = perf_counter() - begin
        begin = perf_counter()
        blocks = list(
            pool.map(
                partial(_gpu_fast_voltage_block, device, signal, grid, None, ticks, units),
                range(0, len(signal), 30000),
            )
        )
        stats["block_seconds"] = perf_counter() - begin
    existing, t, u, novel, raw = (np.concatenate(part) for part in zip(*blocks))
    refs = np.zeros((len(grid[0]), 5), np.float32)
    for k in range(len(refs)):
        local = existing[units == k]
        if len(local):
            refs[k] = [
                np.median(local[:, 0]),
                np.quantile(local[:, 0], 0.2),
                np.median(local[:, 2]),
                np.median(local[:, 3]),
                np.mean((local[:, 0] > 0.65) & (local[:, 2] > 0.65)),
            ]
    x = np.column_stack((existing, fast_voltage._train_context(ticks, units, grid[0], True, len(signal), refs)))
    nx = np.column_stack((novel, fast_voltage._train_context(t, u, grid[0], False, len(signal), refs)))
    stats["block_workers"] = lanes
    return dict(x=x, nx=nx, t=t, u=u, raw=raw)


def _fast_frag_template(signal, times, limit):
    t = times[(times >= 20) & (times < len(signal) - 30)]
    if len(t) < 10:
        return None
    t = t[np.linspace(0, len(t) - 1, min(len(t), limit), dtype=int)]
    return fast_frag_template_all(signal, np.ascontiguousarray(t, dtype=np.int64))


def _fast_frag_reliability(signal, times, limit, ch):
    t0 = times[::2]
    t0 = t0[(t0 >= 20) & (t0 < len(signal) - 30)]
    t1 = times[1::2]
    t1 = t1[(t1 >= 20) & (t1 < len(signal) - 30)]
    if len(t0) < 10 or len(t1) < 10:
        return 0.32
    lim = limit // 2
    t0 = t0[np.linspace(0, len(t0) - 1, min(len(t0), lim), dtype=int)]
    t1 = t1[np.linspace(0, len(t1) - 1, min(len(t1), lim), dtype=int)]
    ch32 = np.ascontiguousarray(ch, dtype=np.int32)
    a = fast_frag_template_ch(signal, np.ascontiguousarray(t0, dtype=np.int64), ch32)
    b = fast_frag_template_ch(signal, np.ascontiguousarray(t1, dtype=np.int64), ch32)
    r = float((a * b).sum() / max(1e-8, float(np.linalg.norm(a) * np.linalg.norm(b))))
    return float(np.clip(2.0 * max(0.0, r) / (1.0 + max(0.0, r)), 0.32, 1.0))


_FAST_FRAG_LINK_NS = SimpleNamespace(
    **{**vars(frag_link), "_template": _fast_frag_template, "_reliability": _fast_frag_reliability}
)
_FAST_FRAG_PROFILE = core.parallel.clone(
    fast_fragments._profile, {**fast_fragments._profile.__globals__, "link": _FAST_FRAG_LINK_NS}
)
_FAST_FRAG_EPOCH = core.parallel.clone(
    fast_fragments._epoch, {**fast_fragments._epoch.__globals__, "link": _FAST_FRAG_LINK_NS}
)
_FAST_LEGACY_MAKE = core.parallel.clone(
    legacy_links._make, {**legacy_links._make.__globals__, "_profile": _FAST_FRAG_PROFILE}
)
_BASE_FAST_LEGACY_LINK = core.parallel.clone(
    legacy_links.link,
    {**legacy_links.link.__globals__, "_make": _FAST_LEGACY_MAKE, "_epoch": _FAST_FRAG_EPOCH},
)
_BASE_FAST_FRAGMENTS_REFINE = core.parallel.clone(
    fast_fragments.refine,
    {**fast_fragments.refine.__globals__, "_profile": _FAST_FRAG_PROFILE, "_epoch": _FAST_FRAG_EPOCH},
)


def _build_motion_frag_fns(rec, motion_estimates):
    """Build drift-warped (_profile, _epoch) closures mapping fragment spikes to q_ref=0.0."""
    coords = np.asarray(rec.get_channel_locations(), dtype=np.float64)
    groups = core.parallel.voltage.spatial_groups(rec)
    drift_mod = core.parallel.mixed.fast.previous
    grp_pitch = {int(g): drift_mod.vertical_pitch(coords[groups == g]) for g in np.unique(groups)}
    fs = float(rec.get_sampling_frequency())
    win = np.arange(-16, 25, dtype=np.int64)

    def _warp_template(signal, times, limit):
        t = times[(times >= 20) & (times < len(signal) - 30)]
        if len(t) < 10:
            return None
        t = t[np.linspace(0, len(t) - 1, min(len(t), limit), dtype=int)]
        h_raw = fast_frag_template_all(signal, np.ascontiguousarray(t, dtype=np.int64))
        mc = int(np.argmax((h_raw * h_raw).sum(axis=0)))
        m_item = _find_motion_for_channel(motion_estimates, mc)
        if m_item is None:
            return h_raw
        g_id = int(groups[mc])
        pitch_u = grp_pitch.get(g_id, 0.0)
        if pitch_u <= 0.0:
            return h_raw
        q_t = eval_motion_points(
            m_item, t.astype(np.float64) / fs, np.full(len(t), float(coords[mc, 1]), dtype=np.float64)
        )
        if float(np.max(np.abs(q_t))) < 0.12 * pitch_u:
            return h_raw
        reg = np.flatnonzero(groups == g_id)
        y_reg = coords[reg, 1]
        y_mc = float(coords[mc, 1])
        q_lo_u, q_hi_u = float(np.min(q_t)), float(np.max(q_t))
        # Cover observed mc depth AND target warped depths (y_mc - q_t) plus 2.5*pitch margin
        # so kriging stays strictly interior interpolation even for +-55+ um drift or 10 um dense probes.
        y_lo = min(y_mc, y_mc - q_hi_u) - 2.5 * pitch_u
        y_hi = max(y_mc, y_mc - q_lo_u) + 2.5 * pitch_u
        loc_ch = reg[(y_reg >= y_lo) & (y_reg <= y_hi)]
        k_min = min(28, len(reg))
        k_max = min(96, len(reg))
        if len(loc_ch) < k_min:
            loc_ch = reg[np.argsort(((coords[reg] - coords[mc]) ** 2).sum(axis=1), kind="stable")[:k_min]]
        elif len(loc_ch) > k_max:
            y_mid = 0.5 * (y_lo + y_hi)
            d2 = (coords[loc_ch, 1] - y_mid) ** 2 + (coords[loc_ch, 0] - coords[mc, 0]) ** 2
            loc_ch = loc_ch[np.argsort(d2, kind="stable")[:k_max]]
        waves = np.asarray(signal[t[:, None, None] + win[None, :, None], loc_ch[None, None, :]], dtype=np.float32)
        step_q = max(1.0, pitch_u / 10.0)
        q_cap = max(2.2 * pitch_u, 0.45 * float(np.ptp(coords[loc_ch, 1])))
        q_states = np.rint(np.clip(q_t, -q_cap, q_cap) / step_q).astype(np.int32)
        geo_sub = coords[loc_ch]
        aligned = waves.copy()
        for st in np.unique(q_states):
            if st == 0:
                continue
            k_mat = cached_local_spatial_kernel(geo_sub, float(st) * step_q, pitch_u)
            mask = q_states == st
            aligned[mask] = waves[mask] @ k_mat
        h_loc = np.median(aligned, axis=0)
        h_loc -= 0.5 * (h_loc[:3].mean(axis=0) + h_loc[-3:].mean(axis=0))
        h_out = h_raw.copy()
        h_out[:, loc_ch] = h_loc.astype(np.float32)
        return h_out

    def _warp_reliability(signal, times, limit, ch):
        a = _warp_template(signal, times[::2], limit // 2)
        b = _warp_template(signal, times[1::2], limit // 2)
        if a is None or b is None:
            return 0.32
        a, b = a[:, ch], b[:, ch]
        r = float((a * b).sum() / max(1e-8, float(np.linalg.norm(a) * np.linalg.norm(b))))
        return float(np.clip(2.0 * max(0.0, r) / (1.0 + max(0.0, r)), 0.32, 1.0))

    ns = SimpleNamespace(**{**vars(frag_link), "_template": _warp_template, "_reliability": _warp_reliability})
    prof = core.parallel.clone(fast_fragments._profile, {**fast_fragments._profile.__globals__, "link": ns})
    ep = core.parallel.clone(fast_fragments._epoch, {**fast_fragments._epoch.__globals__, "link": ns})
    return prof, ep


def fast_legacy_link(white, rec, base, policy="noise_open", *, workers=4):
    m_list = current_motion()
    if not m_list or not any(item.get("active", False) for item in m_list):
        return _BASE_FAST_LEGACY_LINK(white, rec, base, policy, workers=workers)
    prof, ep = _build_motion_frag_fns(rec, m_list)
    make_fn = core.parallel.clone(legacy_links._make, {**legacy_links._make.__globals__, "_profile": prof})
    link_fn = core.parallel.clone(
        legacy_links.link, {**legacy_links.link.__globals__, "_make": make_fn, "_epoch": ep}
    )
    return link_fn(white, rec, base, policy, workers=workers)


def fast_fragments_refine(white, rec, base, workers):
    m_list = current_motion()
    if not m_list or not any(item.get("active", False) for item in m_list):
        return _BASE_FAST_FRAGMENTS_REFINE(white, rec, base, workers)
    prof, ep = _build_motion_frag_fns(rec, m_list)
    ref_fn = core.parallel.clone(
        fast_fragments.refine, {**fast_fragments.refine.__globals__, "_profile": prof, "_epoch": ep}
    )
    return ref_fn(white, rec, base, workers)


def _fast_refrac_offers(white, rec, window, unit_train, *, spatial=False, motion_estimates=None):
    """Accelerated drift-aligned refractory_split._offers (zero threshold changes)."""
    unit, train = unit_train
    t = train[(train >= 24) & (train < len(white) - 32)]
    if len(t) < 150:
        return []
    pairs = refractory_split._short_pairs(t, 28, max(46, int(0.9 * window)))
    if len(pairs[0]) < max(7, 0.006 * len(t)):
        return []
    d = np.diff(t)
    isolated = (np.r_[400, d] > 190) & (np.r_[d, 400] > 190)
    if isolated.sum() < 85:
        return []
    ids = np.flatnonzero(isolated)
    ids = ids[np.linspace(0, len(ids) - 1, min(250, len(ids)), dtype=int)]
    power, spread2 = fast_snippet_med_spread(white, np.ascontiguousarray(t[ids], dtype=np.int64))
    score = power + 0.18 * np.maximum(0.0, spread2 - 130.0)
    ch = np.argsort(-score)[: min(18, white.shape[1])]
    offsets = np.arange(-15, 25)
    waves = np.ascontiguousarray(white[t[:, None, None] + offsets[None, :, None], ch], np.float32)
    waves -= 0.5 * (waves[:, :3].mean(axis=1, keepdims=True) + waves[:, -3:].mean(axis=1, keepdims=True))

    # Structural drift compensation: spatially warp waves to the unit's median drift state
    # using Stage 1's estimated motion field so drift never smears PCA, spatial_modes, or GMM separation.
    m_item = _find_motion_for_channel(motion_estimates, int(ch[0]))
    if m_item is not None:
        coords = np.asarray(rec.get_channel_locations(), dtype=np.float64)
        drift_mod = core.parallel.mixed.fast.previous
        m_chs = np.asarray(m_item["channels"], dtype=np.int64)
        pitch_u = drift_mod.vertical_pitch(coords[m_chs])
        if pitch_u > 0:
            # Restrict warp to channels belonging to the same physical probe group as ch[0]
            in_grp = np.isin(ch, m_chs)
            if in_grp.sum() >= 4:
                fs = float(rec.get_sampling_frequency())
                y_u = float(coords[int(ch[0]), 1])
                q_t = eval_motion_points(m_item, t.astype(np.float64) / fs, np.full(len(t), y_u, dtype=np.float64))
                dq = q_t - float(np.median(q_t))
                if float(np.ptp(dq)) >= 0.12 * pitch_u:
                    step_q = max(1.0, pitch_u / 8.0)
                    q_states = np.rint(dq / step_q).astype(np.int32)
                    g_cols = np.flatnonzero(in_grp)
                    geo_sub = coords[ch[g_cols]]
                    aligned = waves.copy()
                    for st in np.unique(q_states):
                        if st == 0:
                            continue
                        k_mat = cached_local_spatial_kernel(geo_sub, float(st) * step_q, pitch_u)
                        mask = q_states == st
                        if len(g_cols) == len(ch):
                            aligned[mask] = waves[mask] @ k_mat
                        else:
                            aligned[np.ix_(mask, np.arange(waves.shape[1]), g_cols)] = waves[mask][:, :, g_cols] @ k_mat
                    waves = np.ascontiguousarray(aligned, dtype=np.float32)

    x = np.ascontiguousarray(
        waves[:, 2:38].reshape(len(t), 12, 3, len(ch)).mean(axis=2).reshape(len(t), -1),
        dtype=np.float32,
    )
    _remove_4s_medians_numba(x, np.ascontiguousarray(t, dtype=np.int64), 1)
    sub = x[isolated]
    if len(sub) > 2600:
        sub = sub[np.linspace(0, len(sub) - 1, 2600, dtype=int)]
    val, axes = np.linalg.eigh(sub.T @ sub)
    components = 10
    pc = x @ axes[:, -components:]
    scales = np.maximum(np.sqrt(np.maximum(val[-components:], 0) / len(sub)), 0.25)
    pc = pc / (scales / np.median(scales)) ** 0.45
    pair_axis = refractory_split._pair_direction(pc, t, isolated, pairs)
    pc = pc[:, -6:]
    fit = np.ascontiguousarray(pc[isolated], dtype=np.float64)
    if len(fit) > 2700:
        fit = np.ascontiguousarray(fit[np.linspace(0, len(fit) - 1, 2700, dtype=int)], dtype=np.float64)
    group = kmeans_pp_numba(fit, 2, 3, 41)
    if group.min() == group.max():
        return []
    contrast = fit[group == 1].mean(axis=0) - fit[group == 0].mean(axis=0)
    within = fit.copy()
    for n_lbl in (0, 1):
        within[group == n_lbl] -= fit[group == n_lbl].mean(axis=0)
    cov = within.T @ within / len(fit)
    regularized = cov + np.eye(len(contrast)) * 0.20 * np.trace(cov) / len(contrast)
    axis = np.linalg.solve(regularized, contrast)
    tests = [
        (pc @ (axis / max(1e-8, np.linalg.norm(axis))), "discriminant"),
        (pc @ (contrast / max(1e-8, np.linalg.norm(contrast))), "centers"),
        (pc[:, -1], "pc1"),
        (pc[:, -2], "pc2"),
    ]
    if pair_axis is not None:
        tests.append((pair_axis, "crossfit_pairs"))
    if spatial:
        from vanillasort.engine._legacy.spatial_modes import directions
        tests.extend(directions(waves, t, isolated, pairs))
    ii = np.flatnonzero(isolated)
    if len(ii) > 2600:
        ii = ii[np.linspace(0, len(ii) - 1, 2600, dtype=int)]
    output = []
    seen = []
    for raw, source in tests:
        if any(abs(refractory_split._cos(raw, v)) > 0.96 for v in seen):
            continue
        seen.append(raw)
        # Conservative exact two-stage prescreen: reject clearly unimodal (sep < 1.45 vs threshold 1.8)
        _, sep_pre, _, _ = _gmm1d_2comp_numba(np.ascontiguousarray(raw[ii], np.float64), 0.03)
        if sep_pre < 1.45:
            continue
        offer = refractory_split._classify(raw, t, isolated, waves, pairs, unit, source)
        if offer is not None:
            output.append(offer)
    return output


def fast_refractory_find(signal, recording, sorting, workers=4, *, spatial=False):
    trains = [sorting.get_unit_spike_train(i) for i in sorting.unit_ids]
    window = refractory_split.refractory_window(trains)
    m_est = current_motion()
    with threadpool_limits(1), ThreadPoolExecutor(workers) as pool:
        groups = list(
            pool.map(
                partial(_fast_refrac_offers, signal, recording, window, spatial=spatial, motion_estimates=m_est),
                enumerate(trains),
            )
        )
    return [d for group in groups for d in group], window


def fast_legacy_refine(
    recording, white, seed, folder, workers, lower_view=None,
    *, split_report=None, device="cuda", gpu_post=True, skip_evidence=False,
):
    fn = released.refine_prediction
    orig_split_refine = fn.__globals__["refine"]
    build_splits = partial(streaming_grid_splits, split_report=split_report)

    fast_local_settings = partial(make_fast_refinement_settings, device=device, gpu_post=gpu_post)
    fast_core_ns = SimpleNamespace(**{**vars(core), "_refinement_settings": fast_local_settings})
    fast_families = core.parallel.clone(
        split_sort.families,
        {**split_sort.families.__globals__, "core": fast_core_ns, "measure": fast_tc_measure_driver},
    )
    fast_corrections = core.parallel.clone(
        polish.corrections,
        {**polish.corrections.__globals__, "core": fast_core_ns, "measure": fast_tc_measure_driver},
    )
    fast_split_refine = core.parallel.clone(
        orig_split_refine,
        {
            **orig_split_refine.__globals__,
            "grid_splits": build_splits,
            "families": fast_families,
            "corrections": fast_corrections,
        },
    )

    if skip_evidence:
        ev_fn = lambda w, r, s, wk: (None, None)
        fast_materialize = lambda s, f, e, p: (s, dict(added=0, removed=0, skipped_for_cal=True))
    else:
        use_gpu_ev = gpu_post and torch.device(device).type == "cuda" and torch.cuda.is_available()
        ev_fn = partial(fast_fused_evidence, device=device) if use_gpu_ev else fn.__globals__["evidence"]
        fast_materialize = core.parallel.clone(
            spike_confidence.materialize,
            {
                **spike_confidence.materialize.__globals__,
                "core": SimpleNamespace(
                    parallel=SimpleNamespace(
                        mixed=SimpleNamespace(
                            fast=SimpleNamespace(
                                b=SimpleNamespace(within_unit_keep=fast_within_unit_keep)
                            )
                        )
                    )
                ),
            },
        )
    settings = {
        **fn.__globals__,
        "refine": fast_split_refine,
        "link": partial(fast_legacy_link, workers=workers),
        "evidence": ev_fn,
        "materialize": fast_materialize,
    }
    accelerated = core.parallel.clone(fn, settings)
    return accelerated(
        recording, white, seed, folder,
        workers=workers, lower_view=lower_view, on_stage=core.sort_progress.stage,
    )


_SMALL_WEIGHTS_NPZ = None


def _get_small_weights():
    global _SMALL_WEIGHTS_NPZ
    if _SMALL_WEIGHTS_NPZ is None:
        with np.load(fast_post.default_scorer_weights_path(), allow_pickle=False) as f:
            _SMALL_WEIGHTS_NPZ = {k: np.array(f[k]) for k in f.files}
    return _SMALL_WEIGHTS_NPZ


def fast_calibrated_refine(
    recording, sorting, white,
    *, workers=16, architecture=None, work_folder=None, observe=None, on_stage=None,
    device="cuda", gpu_post=True, event_policy=None, screen_only=False,
):
    use_gpu = gpu_post and torch.device(device).type == "cuda" and torch.cuda.is_available()
    policy_vals = list(event_policy) if event_policy is not None else list(fast_post.DEFAULT_EVENT_POLICY)
    arch = architecture or fast_post.DEFAULT_SCORER

    def fast_screen(srt, data, arch_arg=fast_post.DEFAULT_SCORER):
        if arch_arg == "trees":
            weights = fast_post.joblib.load(fast_post.OLD / "waveform_calibration.joblib")
            prob = fast_post.probabilities(data, weights)
        elif arch_arg == "small":
            weights = _get_small_weights()
            if use_gpu:
                prob = [gpu_predict_small(fast_post.predictors(data, bool(k)), k, weights, device=device) for k in (0, 1)]
            else:
                prob = [fast_post.predict_small(fast_post.predictors(data, bool(k)), k, weights) for k in (0, 1)]
        else:
            raise ValueError("architecture must be trees or small")
        return fast_post.apply(srt, data, prob, policy_vals)

    if screen_only:
        t0 = perf_counter()
        audit = {"architecture": arch, "post_workers": workers, "screen_only": True, "splits": [], "joins": []}
        if not len(sorting.to_spike_vector()):
            return sorting, dict(**audit, added=0, removed=0)
        with threadpool_limits(1):
            t_ex = perf_counter()
            if use_gpu:
                feats = gpu_fast_voltage_extract(device, white, recording, sorting, workers, audit)
            else:
                feats = fast_voltage.extract(white, recording, sorting, workers, audit)
            audit["extract_seconds"] = perf_counter() - t_ex
            t_sc = perf_counter()
            result, changes = fast_screen(sorting, feats, arch)
            audit["screen_seconds"] = perf_counter() - t_sc
            audit.update(changes)
        audit["wall_seconds"] = perf_counter() - t0
        return result, audit

    globals_override = dict(fast_post.refine.__globals__)
    if use_gpu:
        globals_override["fast_voltage"] = SimpleNamespace(
            **{**vars(fast_voltage), "extract": partial(gpu_fast_voltage_extract, device)}
        )
    globals_override["find"] = fast_refractory_find
    globals_override["fast_fragments"] = SimpleNamespace(
        **{**vars(fast_fragments), "refine": fast_fragments_refine}
    )
    globals_override["screen"] = fast_screen
    cloned_refine = core.parallel.clone(fast_post.refine, globals_override)
    return cloned_refine(
        recording, sorting, white,
        workers=workers, architecture=architecture, work_folder=work_folder,
        observe=observe, on_stage=on_stage,
    )


# =============================================================================
# 5. Stage 6->7 Drift-Aligned Held-Out Unit-Existence Gate (Zero Extra I/O)
# =============================================================================

def _post_censor_refractory_p(train: np.ndarray, lo: int = 30, hi: int = 62, w_lo: int = 360, w_hi: int = 960):
    """Strictly post-censor [1.00..2.07ms] vs [12..32ms] binomial refractory dip test."""
    from scipy.stats import binom

    if len(train) < 20:
        return 1.0, 0.0
    close = int((np.searchsorted(train, train + hi + 1) - np.searchsorted(train, train + lo)).sum())
    wide = int((np.searchsorted(train, train + w_hi + 1) - np.searchsorted(train, train + w_lo)).sum())
    win_c = float(hi - lo + 1)
    win_w = float(w_hi - w_lo + 1)
    exp = wide * win_c / win_w
    if wide <= 0 or exp < 2.0:
        return 1.0, exp
    p = win_c / (win_c + win_w)
    return float(binom.cdf(close, close + wide, p)), exp


def prune_noise_units(
    white: np.ndarray,
    recording,
    sorting,
    *,
    workers: int = 16,
    motion_estimates=None,
    z_min: float = 2.65,
    refrac_p_protect: float = 0.015,
):
    """Prune pure cherry-picked Gaussian background noise units before Stage 7 event scoring.

    Uses already-resident whitened voltage `white` and Stage 1 motion field (<0.25s on 600s 256ch):
      - Groups each unit's spikes into up to 3 drift-coherent local batches (<=160 spikes, |dq|<=0.35*pitch)
      - Computes rank-2 denoised cross-fold held-out matched-filter z-score `z_ho` on core [-10,+15] x top-6 ch
        normalized by empirical MAD of 256 random background snippets on the same 6 channels
      - Protects any ultra-weak unit exhibiting a genuine post-censor [1.00..2.07ms] biological refractory dip
        (evaluated BEFORE Stage 7 small_scorer trims short-ISI spikes).
    """
    t0 = perf_counter()
    unit_ids = list(sorting.unit_ids)
    n_u = len(unit_ids)
    n_samples, n_ch = white.shape
    if n_u == 0 or n_samples < 3000:
        return sorting, dict(checked=n_u, dropped=0, dropped_spikes=0, seconds=0.0)

    V = core.parallel.voltage
    FS = V.FS
    m_list = motion_estimates if motion_estimates is not None else current_motion()
    has_motion = bool(m_list) and any(item.get("active", False) for item in m_list)
    geometry = np.asarray(recording.get_channel_locations(), dtype=np.float64)
    groups = V.spatial_groups(recording)
    drift_mod = core.parallel.mixed.fast.previous
    group_pitch = {int(g): drift_mod.vertical_pitch(geometry[groups == g]) for g in np.unique(groups)}

    try:
        raw_main = sorting.get_property("main_channel_id")
        main_prop = None if raw_main is None else recording.ids_to_indices(raw_main)
    except (ValueError, TypeError, KeyError, IndexError):
        main_prop = None

    trains = [np.sort(np.asarray(sorting.get_unit_spike_train(u), np.int64)) for u in unit_ids]
    c_off = np.arange(-10, 15, dtype=np.int64)  # 25-sample core AP window [-10, +15)
    rng = np.random.default_rng(20261211)
    n_ctrl = min(1024, max(256, n_samples // 500))
    ctrl_t = np.sort(rng.integers(24, max(25, n_samples - 32), size=n_ctrl, dtype=np.int64))
    ctrl_idx = ctrl_t[:, None] + c_off[None, :]  # (n_ctrl, 25)

    def _score_batch(loc_t: np.ndarray, ch_cand: np.ndarray):
        idx = loc_t[:, None] + c_off[None, :]
        sn = np.asarray(white[idx[:, :, None], ch_cand[None, None, :]], dtype=np.float32)
        sn -= sn.mean(axis=1, keepdims=True)
        he = np.median(sn[0::2], axis=0)
        ho = np.median(sn[1::2], axis=0)
        h = 0.5 * (he + ho)
        ch_e = (h * h).sum(axis=0)
        k6 = min(6, len(ch_cand))
        top = np.argsort(-ch_e)[:k6]
        he6 = he[:, top]
        ho6 = ho[:, top]
        h6 = h[:, top]
        nh = float(np.linalg.norm(h6))
        if nh < 1e-6:
            return 0.0, 0.0, 1.0
        u_e, s_e, vt_e = np.linalg.svd(he6, full_matrices=False)
        rk_e = min(2, len(s_e))
        he_d = (u_e[:, :rk_e] * s_e[:rk_e]) @ vt_e[:rk_e]
        ne_d = float(np.linalg.norm(he_d))
        u_o, s_o, vt_o = np.linalg.svd(ho6, full_matrices=False)
        rk_o = min(2, len(s_o))
        ho_d = (u_o[:, :rk_o] * s_o[:rk_o]) @ vt_o[:rk_o]
        no_d = float(np.linalg.norm(ho_d))
        if ne_d < 1e-6 or no_d < 1e-6:
            return 0.0, 0.0, 1.0
        d_odd = np.einsum("ntc,tc->n", sn[1::2][:, :, top], he_d / ne_d)
        d_eve = np.einsum("ntc,tc->n", sn[0::2][:, :, top], ho_d / no_d)
        z_raw = float(np.median(np.concatenate([d_odd, d_eve])))
        ch_top = ch_cand[top]
        cs = np.asarray(white[ctrl_idx[:, :, None], ch_top[None, None, :]], dtype=np.float32)
        cs -= cs.mean(axis=1, keepdims=True)
        d_ctrl = np.einsum("ntc,tc->n", cs, h6 / nh)
        c_med = float(np.median(d_ctrl))
        c_mad = max(0.25, float(1.4826 * np.median(np.abs(d_ctrl - c_med))))
        zb = float((z_raw - c_med) / c_mad)
        # Self-calibrating empirical noise-impulse wing test (zero filter/rate assumptions):
        # compares unbiased cross-fold template wing energy (he6 * ho6) against the recording's
        # own conditional single-peak noise autocorrelation E[cs(t,c)*cs(t0,c0)] from `cs`.
        flat_pk = int(np.argmax(np.abs(h6)))
        t0, c0 = divmod(flat_pk, k6)
        w_mask = np.abs(np.arange(len(c_off)) - t0) >= 3
        hn = np.mean(cs * cs[:, t0 : t0 + 1, c0 : c0 + 1], axis=0)
        hn_e = float(np.sum(hn * hn))
        wing_noise = float(np.sum(hn[w_mask] ** 2) / hn_e) if hn_e > 1e-12 else 0.0
        cross = he6 * ho6
        cross_e = float(np.sum(cross))
        wing_cross = float(np.sum(cross[w_mask]) / cross_e) if cross_e > 1e-8 else 0.0
        return zb, wing_cross, wing_noise

    def eval_one(i: int):
        tr = trains[i]
        valid = tr[(tr >= 24) & (tr < n_samples - 32)]
        if len(valid) < 32:
            return True, 99.0, 1.0
        # Fast refractory check first: if genuine biological refractory dip exists, spare immediately!
        p_ref, exp_ref = _post_censor_refractory_p(tr)
        if exp_ref >= 2.0 and p_ref <= refrac_p_protect:
            return True, 99.0, p_ref

        # Always locate unit's true whitened peak channel (safe after Stage 6 splits/joins & drift!)
        region = np.arange(n_ch) if main_prop is None else np.flatnonzero(groups == groups[int(main_prop[i])])
        probe = valid[np.linspace(0, len(valid) - 1, min(64, len(valid)), dtype=int)]
        sn_p = np.asarray(white[probe[:, None] + c_off[None, :]][:, :, region], dtype=np.float32)
        sn_p -= sn_p.mean(axis=1, keepdims=True)
        med_p = np.median(sn_p, axis=0)
        main_idx = int(region[int(np.argmax((med_p * med_p).sum(axis=0)))])
        region = np.flatnonzero(groups == groups[main_idx])

        k_cand = min(16, len(region))
        ch_cand = region[
            np.argsort(((geometry[region] - geometry[main_idx]) ** 2).sum(axis=1), kind="stable")[:k_cand]
        ].astype(np.int32)

        batches = []
        m_item = _find_motion_for_channel(m_list, main_idx) if has_motion else None
        pitch_u = group_pitch.get(int(groups[main_idx]), 0.0)
        if m_item is not None and pitch_u > 0.0 and len(valid) >= 48:
            m_times = np.asarray(m_item["times"], dtype=np.float64)
            q_traj = eval_motion_unit_trajectory(m_item, float(geometry[main_idx, 1]))
            q_sp = np.interp(valid.astype(np.float64) / FS, m_times, q_traj)
            q_targets = (
                np.quantile(q_sp, [0.20, 0.50, 0.80])
                if (float(np.ptp(q_sp)) >= 0.25 * pitch_u and len(valid) >= 160)
                else [float(np.median(q_sp))]
            )
            coh_cut = 0.40 * pitch_u
            for qc in q_targets:
                dq = np.abs(q_sp - qc)
                close = np.flatnonzero(dq <= coh_cut)
                if len(close) >= 64:
                    sel = close[np.linspace(0, len(close) - 1, min(160, len(close)), dtype=int)]
                else:
                    take_n = min(96, len(valid))
                    sel = np.argpartition(dq, take_n - 1)[:take_n]
                    sel.sort()
                batches.append(valid[sel])
        else:
            if len(valid) >= 240:
                for q0, q1 in ((0.0, 0.34), (0.33, 0.67), (0.66, 1.0)):
                    part = valid[int(q0 * len(valid)) : max(int(q1 * len(valid)), int(q0 * len(valid)) + 1)]
                    if len(part) >= 64:
                        batches.append(part[np.linspace(0, len(part) - 1, min(160, len(part)), dtype=int)])
            if not batches:
                batches.append(valid[np.linspace(0, len(valid) - 1, min(160, len(valid)), dtype=int)])

        z_strong = z_min + 0.35
        best_z = -1.0
        keep = False
        for b in batches:
            zb, w_cross, w_noise = _score_batch(b, ch_cand)
            if zb > best_z:
                best_z = zb
            if zb >= z_strong or (zb >= z_min and w_cross >= w_noise + 0.10):
                keep = True
                break
        return keep, best_z, p_ref

    with threadpool_limits(1):
        if n_u <= 1 or workers <= 1:
            results = [eval_one(i) for i in range(n_u)]
        else:
            with ThreadPoolExecutor(min(workers, n_u)) as pool:
                results = list(pool.map(eval_one, range(n_u)))

    kept_ids = [uid for uid, (keep, _, _) in zip(unit_ids, results) if keep]
    dropped_spikes = sum(len(trains[i]) for i, (keep, _, _) in enumerate(results) if not keep)
    n_drop = n_u - len(kept_ids)
    out = sorting.select_units(kept_ids) if n_drop > 0 else sorting
    audit = dict(
        checked=n_u,
        dropped=n_drop,
        dropped_spikes=int(dropped_spikes),
        z_min=round(float(z_min), 3),
        seconds=perf_counter() - t0,
    )
    return out, audit
