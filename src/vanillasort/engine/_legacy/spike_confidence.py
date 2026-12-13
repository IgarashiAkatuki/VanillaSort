"""Verify spikes on whitened voltage after subtracting overlapping fitted waveforms."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
import numpy as np
import spikeinterface as si
from numba import njit
from vanillasort.engine._legacy import vanillasort_pipeline as core


@njit(cache=True, nogil=True)
def _conditional_features(residual, h, ch, rank, energy, sigma, rep, t, u, amps, lags):
    features = np.zeros((len(t), 6), np.float32)
    for i in range(len(t)):
        k = u[i]
        tick = t[i] + lags[i]
        if tick < 18 or tick + 29 > len(residual):
            continue
        x2 = 0.0
        cross = 0.0
        total = 0.0
        e0 = 0.0
        e1 = 0.0
        c0 = 0.0
        c1 = 0.0
        for j in range(ch.shape[1]):
            col = rank[k, j]
            dot = 0.0
            pw = 0.0
            for w in range(h.shape[1]):
                v = h[k, w, col]
                o = residual[tick - 18 + w, ch[k, col]] + amps[i] * v
                dot += v * o
                pw += v * v
                if j < 8:
                    x2 += o * o
            total += dot
            if j < 8:
                cross += dot
                if j % 2 == 0:
                    c0 += dot
                    e0 += pw
                else:
                    c1 += dot
                    e1 += pw
        support = cross / np.sqrt(
            max(
                1.0e-8,
                (e0 + e1)
                * max(x2 - 0.85 * h.shape[1] * min(8, ch.shape[1]), 0.20 * (e0 + e1)),
            )
        )
        half = (
            min(c0 / max(0.01, e0), c1 / max(0.01, e1))
            if e1 > 0.1 * e0
            else c0 / max(0.01, e0)
        )
        features[i, 0] = total / max(energy[k], 0.001)
        features[i, 1] = total / sigma[k]
        features[i, 2] = support
        features[i, 3] = half
        features[i, 4] = rep[k]
        features[i, 5] = energy[k] / sigma[k]
    return features


def _block(white, grid, t, u, start):
    _, centers, channels, banks, reps = grid
    end = min(start + 30000, len(white))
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
    rank = np.argsort(-e, axis=1, kind="stable")
    a, b = np.searchsorted(t, [lo, hi])
    tt, uu = t[a:b], u[a:b]
    residual = np.array(white[lo:hi], np.float32, order="C", copy=True)
    amp, lag = core.parallel._fit_voltage(
        residual,
        h,
        channels,
        power,
        rep,
        tt - lo,
        uu,
        np.argsort(-power[uu], kind="stable"),
    )
    sigma = np.maximum(
        0.01,
        core.parallel.voltage.mad(
            core.parallel.voltage.projected_scores(residual, h, channels)[::11]
        ),
    )
    keep = (tt >= start) & (tt < end)
    return _conditional_features(
        residual,
        h,
        channels,
        rank,
        power,
        sigma,
        rep,
        tt[keep] - lo,
        uu[keep],
        amp[keep],
        lag[keep],
    )


def evidence(white, rec, sorting, workers=4):
    v = sorting.to_spike_vector()
    if not len(v):
        return np.empty((0, 6), np.float32), None
    local = core._refinement_settings(5.2)
    with ThreadPoolExecutor(workers) as pool:
        grid = local._voltage_grid(white, rec, sorting, pool, workers)
        t, u = (
            np.ascontiguousarray(v["sample_index"]),
            np.ascontiguousarray(v["unit_index"]),
        )
        features = np.concatenate(
            list(
                pool.map(
                    partial(_block, white, grid, t, u), range(0, len(white), 30000)
                )
            )
        )
        events = local._voltage_catalog(
            white, rec, sorting, grid, workers, pool, {"voltage_block_workers": []}
        )
    assert len(features) == len(v)
    return features, events


def materialize(sorting, features, events, policy):
    if not len(features):
        return sorting, dict(added=0, removed=0)
    from vanillasort.engine._legacy.recall_postprocessing import novel_mask

    # Keep two measured operating points with explicit per-unit trimming limits.
    zmin, amin, smin, cap = {
        "light": (3.0, 0.38, 0.45, 0.045),
        "balanced": (3.9, 0.45, 0.51, 0.08),
        "precision": (4.9, 0.55, 0.57, 0.13),
        "strict": (6.0, 0.64, 0.65, 0.20),
    }[policy]
    a, z, s, half, r, unit_z = features.T
    weak_fit = (z < zmin) & ((a < amin + 0.20) | (s < smin + 0.10))
    unsupported = (a < amin) & (s < smin)
    one_sided = (half < amin - 0.20) & (s < smin + 0.08) & (a < amin + 0.18)
    ambiguous = (r >= 0.69) & (weak_fit | unsupported | one_sided)
    quality = (
        np.minimum(z / zmin, 1.8)
        + np.minimum(a / amin, 1.7)
        + np.minimum(s / smin, 1.6)
        + 0.4 * np.minimum(half / amin, 1.5)
    )
    v = sorting.to_spike_vector()
    u = v["unit_index"]
    tt = v["sample_index"]
    counts = np.bincount(u, minlength=len(sorting.unit_ids))
    median = np.median(counts)
    fz, fa, shape, rep, uz = events["features"].T
    stable = (fa <= 1.55) & (rep >= 0.84) & (uz >= 7)
    high = stable & (fz >= 9.0) & (fa >= 0.76) & (shape >= 0.78)
    weak = (
        stable
        & (fz >= 7.0)
        & (fa >= 0.68)
        & (shape >= 0.72)
        & (counts[events["u"]] < 0.82 * median)
    )
    if policy in ("precision", "strict"):
        high &= (fz >= 9.5) & (shape >= 0.80)
        weak &= (fz >= 7.7) & (shape >= 0.75)
    valid = high | weak
    trains = {}
    added = removed = 0
    for i, uid in enumerate(sorting.unit_ids):
        indices = np.flatnonzero(u == i)
        discard = indices[ambiguous[indices]]
        limit = min(
            max(0, len(indices) - 25),
            int(len(indices) * cap * (0.65 if len(indices) < 0.7 * median else 1.0)),
        )
        discard = discard[np.argsort(quality[discard], kind="stable")[:limit]]
        original = tt[np.setdiff1d(indices, discard, assume_unique=True)]
        m = (events["u"] == i) & valid
        t, score = events["t"][m], fz[m]
        # A rejected old spike must not re-enter through the residual path.
        free = novel_mask(t, tt[indices])
        t, score = t[free], score[free]
        if len(t):
            keep = core.parallel.mixed.fast.b.within_unit_keep(
                t, score, np.zeros(len(t), np.int32), 24
            )
            t, score = t[keep], score[keep]
            top = max(3, int(0.16 * len(indices)))
            if len(t) > top:
                t = t[np.argsort(-score, kind="stable")[:top]]
        trains[uid] = np.sort(np.r_[original, t])
        added += len(t)
        removed += len(discard)
    s = si.NumpySorting.from_unit_dict(trains, sorting.sampling_frequency)
    sorting.copy_metadata(s)
    return s, dict(removed=removed, added=added)
