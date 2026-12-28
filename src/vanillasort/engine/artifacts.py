"""Filter residual tail and lag artifacts in the final spike trains."""

from __future__ import annotations

import numpy as np
from numba import njit, prange
from scipy.spatial.distance import cdist

from .settings import SortResult

LAG = 1
TAIL = 2


@njit(cache=True)
def _group(labels, n_units):
    """Stable counting sort for the final labels, which can change during D1."""
    ptr = np.zeros(n_units + 1, np.int64)
    for u in labels:
        ptr[u + 1] += 1
    for u in range(n_units):
        ptr[u + 1] += ptr[u]
    pos = ptr.copy()
    order = np.empty(len(labels), np.intp)
    for j, u in enumerate(labels):
        order[pos[u]] = j
        pos[u] += 1
    return ptr, order


@njit(cache=True)
def _tail_core_pairs(t, x, cut, samples):
    """Observed and expected pairs in the early and main refractory windows."""
    lo = hi = tail = main = early = flank = 0
    for i in range(len(t)):
        if x[i] < 0 or x[i] >= cut:
            continue
        tail += 1
        while hi < len(t) and t[hi] <= t[i] + 1500:
            hi += 1
        while lo < len(t) and t[lo] < t[i] - 1500:
            lo += 1
        for k in range(lo, hi):
            if 0 <= x[k] < cut:
                continue
            d = abs(t[k] - t[i])
            if 23 <= d <= 52:
                main += 1
            if 16 <= d <= 34:
                early += 1
            if d >= 308:
                flank += 1
    # Both sides of the histogram, including the endpoints of each interval.
    base = max(tail * (len(t) - tail) / float(samples), flank / (2 * (1500 - 308 + 1)))
    return early, main, 38 * base, 60 * base


@njit(cache=True, inline="always")
def _tied(t, j):
    return (j > 0 and t[j - 1] == t[j]) or (j + 1 < len(t) and t[j + 1] == t[j])


@njit(cache=True, parallel=True)
def _tail_cuts(t, amp, ptr, order, samples):
    cuts = np.zeros(len(ptr) - 1, np.float32)
    limits = np.array([0.80, 0.75, 0.70, 0.65, 0.60], np.float32)
    rates = (0.12, 0.06, 0.025, 0.01, 0.004)
    min_pairs = (3, 2, 1, 0, 0)
    for u in prange(len(cuts)):
        ids = order[ptr[u] : ptr[u + 1]]
        if len(ids) < 200:
            continue
        times = t[ids]
        x = amp[ids]  # local copy, never modify the fitted amplitudes
        nvalid = middle = first = below = above = 0
        low = np.zeros(5, np.int64)
        left = np.zeros(5, np.int64)
        for k in range(len(ids)):
            if _tied(t, ids[k]) or x[k] == 1.0:
                # The amplitude is ambiguous. Keep the event in the timing core.
                x[k] = -1.0
                continue
            nvalid += 1
            below += int(x[k] < np.float32(0.90))
            above += int(x[k] > np.float32(1.10))
            if times[k] < samples / 2:
                first += 1
            if 0.85 <= x[k] < 1.15:
                middle += 1
            for m in range(5):
                if x[k] >= limits[m]:
                    break
                low[m] += 1
                if times[k] < samples / 2:
                    left[m] += 1

        # Absolute cutoffs are unreliable if the unit's amplitude scale shifted.
        if max(below, above) * 2 > nvalid or middle < nvalid * 0.35:
            continue
        if nvalid < 120 or min(first, nvalid - first) < 40:
            continue
        for m in range(5):
            nl = left[m]
            nr = low[m] - nl
            if low[m] < max(15, nvalid * rates[m]) or low[m] > 0.25 * nvalid or min(nl, nr) < 5:
                continue
            if min(nl / first, nr / (nvalid - first)) < rates[m] / 2:
                continue
            early, main, eearly, emain = _tail_core_pairs(times, x, limits[m], samples)
            if (emain >= 2.5 and main < 0.35 * emain) or (eearly >= 2.5 and early < 0.35 * eearly):
                continue
            if main >= min_pairs[m]:
                cuts[u] = limits[m]
                break
    return cuts


@njit(cache=True, parallel=True)
def _mark_tail(t, labels, amplitudes, cuts):
    flags = np.zeros(len(t), np.uint8)
    for j in prange(len(t)):
        if amplitudes[j] < cuts[labels[j]] and not _tied(t, j):
            flags[j] = TAIL
    return flags


@njit(cache=True)
def _lag_histograms(t, labels, edges, n_edges):
    """Signed delays in ascending unit ID order, from -24 to +24 samples."""
    hist = np.zeros((n_edges, 49), dtype=np.int32)
    for i in range(len(t)):
        j = i + 1
        while j < len(t) and t[j] - t[i] <= 24:
            edge = edges[labels[i], labels[j]]
            if edge > 0:
                hist[edge - 1, 24 + t[j] - t[i]] += 1
            elif edge < 0:
                hist[-edge - 1, 24 + t[i] - t[j]] += 1
            j += 1
    return hist


@njit(cache=True)
def _lag_pass(t, labels, edges, lag, halfway, flags, count_only):
    first = np.zeros(len(lag), dtype=np.int64)
    for i in range(len(t)):
        j = i + 1
        while j < len(t) and t[j] - t[i] <= 12:
            edge = edges[labels[i], labels[j]]
            if edge:
                ix = abs(edge) - 1
                left, right = (i, j) if edge > 0 else (j, i)
                if abs(t[right] - t[left] - lag[ix]) <= 1:
                    if count_only:
                        if t[left] < halfway:
                            first[ix] += 1
                    else:
                        flags[left] |= LAG
            j += 1
    return first


def _mark_lag_peaks(t, labels, channels, coords, sizes, norms, samples, flags):
    neighbors = cdist(coords, coords) <= 125.0
    u, v = np.where(np.triu(neighbors[channels[:, None], channels], 1))
    # A peak needs >=25 pairs and may involve at most 25% of the weaker unit.
    weak, strong = np.minimum(sizes[u], sizes[v]), np.maximum(sizes[u], sizes[v])
    eligible = (weak >= 100) & (strong >= 1.5 * weak)
    u, v = u[eligible], v[eligible]
    if not len(u):
        return
    edges = np.zeros((len(channels), len(channels)), dtype=np.int32)
    code = np.arange(1, len(u) + 1, dtype=np.int32)
    edges[u, v], edges[v, u] = code, -code
    hist = _lag_histograms(t, labels, edges, len(u))

    # Keep the validated 21 three-sample windows (centers -11 through +9)
    # and take the first maximum. Delays are oriented by ID until the last pass.
    peaks = hist[:, 12:33] + hist[:, 13:34] + hist[:, 14:35]
    count = peaks.max(axis=1)
    lag = peaks.argmax(axis=1) - 11
    expected = sizes[u] * sizes[v] * 3.0 / samples
    flank = (hist[:, :10].sum(axis=1) + hist[:, -10:].sum(axis=1)) * 0.15
    enrichment = (count + 0.5) / (np.maximum(expected, flank) + 0.5)
    first = _lag_pass(t, labels, edges, lag, samples / 2, flags, True)
    recurrent = (count >= 25) & (enrichment >= 12) & (np.minimum(first, count - first) >= 6)

    # Mark only the weaker, less active side. Multiple matching pairs still
    # produce a single event flag.
    edges.fill(0)
    for weak, strong, sign in ((u, v, 1), (v, u, -1)):
        ok = recurrent & (norms[weak] > 0) & (norms[strong] >= 1.1 * norms[weak])
        ok &= sizes[strong] >= 1.5 * sizes[weak]
        ok &= (count >= 0.005 * sizes[weak]) & (count <= 0.25 * sizes[weak])
        lag[ok] *= sign
        edges[weak[ok], strong[ok]] = code[ok]
        edges[strong[ok], weak[ok]] = -code[ok]
    _lag_pass(t, labels, edges, lag, samples / 2, flags, False)


def filter_final_spikes(result: SortResult, coords: np.ndarray, fs: float, n_samples: int, mode: str) -> dict:
    """Apply the configured rule once to the final, chronologically sorted output."""
    t, y, a = result.spike_times, result.spike_labels, result.spike_amplitudes
    stats = dict(mode=mode, input_events=len(t), removed=0, tail=0, lag=0, both=0)
    if mode == "off" or fs != 30_000 or not len(t):
        stats["skipped"] = "disabled" if mode == "off" else ("sampling_rate" if fs != 30_000 else "empty")
        return stats
    if mode not in ("combined", "tail"):
        raise ValueError(f"Unknown post_6f_fp_filter: {mode!r}")
    channels = result.unit_channels
    if len(t) != len(y) or len(t) != len(a) or np.any(t[1:] < t[:-1]):
        raise ValueError("Final events must be aligned and in chronological order")
    if y.min() < 0 or y.max() >= len(channels):
        raise ValueError("Final event labels must index the unit templates")

    ptr, order = _group(y, len(channels))
    cuts = _tail_cuts(t, a, ptr, order, n_samples)
    del order
    flags = _mark_tail(t, y, a, cuts)
    if mode == "combined" and len(channels) > 1:
        if channels.min() < 0 or channels.max() >= len(coords):
            raise ValueError("Invalid primary channel for final event screening")
        norms = np.linalg.norm(result.templates.reshape(len(channels), -1), axis=1)
        _mark_lag_peaks(t, y, channels, coords, np.diff(ptr), norms, n_samples, flags)

    rows = np.flatnonzero(flags)
    if len(rows):
        excluded = np.empty(
            len(rows),
            dtype=[
                ("row", np.intp),
                ("time", t.dtype),
                ("label", y.dtype),
                ("amplitude", a.dtype),
                ("reason", np.uint8),
            ],
        )
        excluded["row"], excluded["time"] = rows, t[rows]
        excluded["label"], excluded["amplitude"], excluded["reason"] = y[rows], a[rows], flags[rows]
        reasons = excluded["reason"]
        stats.update(
            removed=len(rows),
            tail=int(np.count_nonzero(reasons & TAIL)),
            lag=int(np.count_nonzero(reasons & LAG)),
            both=int(np.count_nonzero(reasons == (TAIL | LAG))),
        )
        keep = flags == 0
        result.spike_times, result.spike_labels, result.spike_amplitudes = t[keep], y[keep], a[keep]
        result.excluded_spikes = excluded
    return stats
