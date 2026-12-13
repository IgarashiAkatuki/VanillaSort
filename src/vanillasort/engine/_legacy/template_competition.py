"""Reconsider existing spike labels against neighboring templates on the residual voltage."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial

import numpy as np
from numba import njit

LEFT = 18
RIGHT = 29
FS = 30000


@njit(cache=True, nogil=True)
def _dot(signal, h, ch, t, jitter):
    best = -1e30
    lag = 0
    for d in range(-jitter, jitter + 1):
        dot = 0.0
        for w in range(h.shape[0]):
            for k in range(len(ch)):
                dot += signal[t + d - LEFT + w, ch[k]] * h[w, k]
        if dot > best:
            best, lag = dot, d
    return best, lag


@njit(cache=True, nogil=True)
def _subtract(signal, h, ch, t, amp):
    for w in range(h.shape[0]):
        for k in range(len(ch)):
            signal[t - LEFT + w, ch[k]] -= amp * h[w, k]


@njit(cache=True, nogil=True)
def _measure(
    signal, bank, channels, power, reliability, candidates, t, u, order, halo, lo, hi
):
    """Fit overlapping spikes first, then restore each spike before testing its label."""
    amp = np.zeros(len(t), np.float32)
    shifts = np.zeros(len(t), np.int32)
    for turn in range(2):
        for k in range(len(order)):
            i = order[k] if turn == 0 else order[len(order) - 1 - k]
            v = u[i]
            if (
                t[i] < LEFT + 5
                or t[i] + RIGHT + 5 > len(signal)
                or reliability[v] < 0.35
                or power[v] < 0.1
            ):
                continue
            if turn and amp[i] > 0:
                _subtract(signal, bank[v], channels[v], t[i] + shifts[i], -amp[i])
            raw, dt = _dot(signal, bank[v], channels[v], t[i], 3)
            a = min(1.9, max(0.0, raw / power[v]))
            amp[i] = a if a >= 0.20 else 0.0
            shifts[i] = dt
            if amp[i] > 0:
                _subtract(signal, bank[v], channels[v], t[i] + dt, amp[i])
    out = np.full((len(t), 10), -1.0, np.float64)
    for i in range(len(t)):
        v = u[i]
        if (
            not lo <= halo + t[i] < hi
            or t[i] < LEFT + 5
            or t[i] + RIGHT + 5 > len(signal)
            or power[v] < 0.1
        ):
            continue
        if amp[i] > 0:
            _subtract(signal, bank[v], channels[v], t[i] + shifts[i], -amp[i])
        raw, _ = _dot(signal, bank[v], channels[v], t[i], 4)
        own = max(0.0, raw) / np.sqrt(power[v])
        best, runner = -1.0, -1.0
        win = -1
        best_amp, best_lag = 0.0, 0
        for v2 in candidates[v]:
            if v2 < 0 or power[v2] < 1.0 or reliability[v2] < 0.65:
                continue
            # Another event already assigned to this unit retains its place.
            l = np.searchsorted(t, t[i] - 27)
            h = np.searchsorted(t, t[i] + 28)
            busy = False
            for j in range(l, h):
                if u[j] == v2:
                    busy = True
                    break
            if busy:
                continue
            alt, dt = _dot(signal, bank[v2], channels[v2], t[i], 4)
            score = alt / np.sqrt(power[v2])
            if score > best:
                runner, best, win, best_amp, best_lag = (
                    best,
                    score,
                    v2,
                    alt / power[v2],
                    dt,
                )
            elif score > runner:
                runner = score
        if amp[i] > 0:
            _subtract(signal, bank[v], channels[v], t[i] + shifts[i], amp[i])
        if win >= 0 and best > own:
            out[i] = np.array(
                [
                    t[i] + halo,
                    v,
                    win,
                    best,
                    own,
                    runner,
                    best_amp,
                    reliability[win],
                    best_lag,
                    power[win],
                ]
            )
    return out[out[:, 0] >= 0]


def _block(signal, grid, t, u, b):
    centers, local_channels, banks, reps = grid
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
    ch = np.ascontiguousarray(
        np.take_along_axis(local_channels, order, axis=1), np.int32
    )
    power = (h * h).sum(axis=(1, 2))
    env = np.zeros((len(ch), signal.shape[1]), np.float32)
    np.put_along_axis(
        env, ch, np.sqrt(np.take_along_axis(energy, order, axis=1)), axis=1
    )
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
    return _measure(
        residual,
        h,
        ch,
        power,
        rel,
        np.ascontiguousarray(cand),
        t[i:j] - halo,
        u[i:j],
        idx,
        halo,
        b,
        hi,
    )


def measure(signal, grid, sorting, workers=4):
    """Measure waveform evidence on independent one-second blocks of whitened voltage.

    The 110-sample halos retain neighboring spikes at block boundaries. Every
    observation belongs to exactly one block; the caller owns the voltage and grid.
    """
    v = sorting.to_spike_vector()
    t = np.ascontiguousarray(v["sample_index"])
    u = np.ascontiguousarray(v["unit_index"])
    if not len(t) or len(sorting.unit_ids) < 2:
        return np.empty((0, 10), np.float64)
    fn = partial(_block, signal, grid, t, u)
    with ThreadPoolExecutor(workers) as pool:
        return np.concatenate(list(pool.map(fn, range(0, len(signal), FS))))


def reassign(sorting, rows, strength="small_margin"):
    """Move a spike only if an available neighbor wins over its current and runner-up templates."""
    import spikeinterface as si

    if not len(rows):
        return sorting, []
    # Strength controls the required absolute and relative advantage over both
    # the current unit and the second-best available alternative.
    gain, ratio, margin = {
        "strict": (3.0, 1.22, 2.0),
        "medium": (2.0, 1.15, 1.4),
        "loose": (1.2, 1.10, 1.0),
        "moderate_margin": (0.8, 1.07, 0.75),
        "small_margin": (0.5, 1.04, 0.5),
    }[strength]
    ticks, current, neighbor, projection, own, runner_up, amplitude, repeat, _, _ = (
        rows.T
    )
    advantage = projection - own
    good = (
        (projection >= 7)
        & (advantage >= gain)
        & (projection >= ratio * own)
        & (projection - runner_up >= margin)
        & (amplitude >= 0.55)
        & (amplitude <= 1.65)
        & (repeat >= 0.78)
    )
    if not good.any():
        return sorting, []
    v = sorting.to_spike_vector().copy()
    times = v["sample_index"]
    new_events = {}
    moves = []
    source_units = v["unit_index"].copy()
    for ix in np.flatnonzero(good)[np.argsort(-advantage[good], kind="stable")]:
        target = int(neighbor[ix])
        tick = int(ticks[ix])
        occupied = new_events.setdefault(target, set())
        if any(other in occupied for other in range(tick - 24, tick + 25)):
            continue
        left, right = np.searchsorted(times, [tick, tick + 1])
        indices = np.flatnonzero(source_units[left:right] == int(current[ix]))
        if len(indices) != 1:
            continue
        v["unit_index"][left + indices[0]] = target
        occupied.add(tick)
        moves.append((tick, int(current[ix]), target))
    out = si.NumpySorting(v, sorting.get_sampling_frequency(), sorting.unit_ids)
    sorting.copy_metadata(out)
    return out, moves
