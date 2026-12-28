"""Join refractory-compatible fragments and preserve the event history."""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from numba import njit
from scipy.spatial import cKDTree
from scipy.special import pdtr

from .artifacts import _group
from .metrics import _count_ref_pairs_numba, best_lag_cosine_ch
from .settings import SortResult


class _Pair(NamedTuple):
    host: int
    child: int
    shift: int
    cosine: float
    norm_ratio: float
    rate: float


@njit(cache=True)
def _cross_counts(a, b, midpoint):
    # Absolute lags, in samples. Count duplicates, early, central, broad and flank pairs.
    counts = np.zeros((2, 5), np.int64)
    left = 0
    for t in b:
        half = int(t >= midpoint)
        while left < len(a) and a[left] < t - 900:
            left += 1
        k = left
        while k < len(a) and a[k] <= t + 900:
            d = abs(t - a[k])
            counts[half, 0] += int(d <= 12)
            counts[half, 1] += int(16 <= d <= 30)
            counts[half, 2] += int(23 <= d <= 37)
            counts[half, 3] += int(23 <= d <= 52)
            counts[half, 4] += int(151 <= d <= 900)
            k += 1
    return counts


@njit(cache=True)
def _eligible(a, b, window, dedup_child=False):
    """Keep the host intact, even if a child's shifted time is slightly earlier."""
    keep = np.ones(len(b), np.bool_)
    j = 0
    last = -100
    for i, t in enumerate(b):
        while j < len(a) and a[j] < t - window:
            j += 1
        if (j < len(a) and a[j] <= t + window) or (dedup_child and t - last <= window):
            keep[i] = False
        else:
            last = t
    return keep


def _check(pair, a, b, n_samples):
    """Return dip ratio and tentative train. The statistical censor is 12, output dedup is 15."""
    counts = _cross_counts(a, b, n_samples // 2)
    # Each flank has 750 bins versus 15 in the central window.
    expected = counts[:, 4] / 50.0
    total = expected.sum()
    if total < 16 or expected.min() < 4 or np.any(counts[:, 2] > 0.40 * expected):
        return None
    dup, early, center, broad, _ = counts.sum(axis=0)
    if dup >= 0.02 * len(b) or pdtr(center, total) >= 0.001:
        return None
    dip = center / total
    if pair.rate < 15:
        if pair.rate < 8 and pair.norm_ratio > 1.50:
            return None
        if pair.cosine < 0.90 or dip > 0.18 or early / total > 0.15 or broad / (2 * total) > 0.30:
            return None
    else:
        ordinary = pair.cosine >= 0.81 and dip <= 0.32 and early / total <= 0.25
        strong_dip = pair.norm_ratio <= 1.50 and total >= 25 and dip <= 0.25 and early / total <= 0.15
        if not (ordinary or strong_dip):
            return None
    train = np.sort(np.concatenate((a, b[_eligible(a, b, 12)])))
    scale = len(train) * (len(train) - 1) / n_samples
    for window, limit in ((30, 0.05), (45, 0.20)):
        if _count_ref_pairs_numba(train, window - 1) > scale * window * limit:
            return None
    return float(dip), train


def _find_pairs(result, coords, n_samples, protected, rows):
    counts = np.bincount(result.spike_labels, minlength=len(result.unit_ids))
    seconds = n_samples / 30000.0
    tpl = result.templates
    ch = result.template_channels
    norm = np.linalg.norm(tpl.reshape(len(tpl), -1), axis=1)
    valid = (counts >= max(60, 0.12 * seconds)) & (norm > 0) & ~protected
    ids = np.flatnonzero(valid)
    if len(ids) < 2:
        return []
    coords = np.asarray(coords, dtype=np.float64)
    energy = np.sum(tpl**2, axis=1)
    centers = (coords[ch] * energy[:, :, None]).sum(1) / np.maximum(energy.sum(1, keepdims=True), 1e-8)
    pos = coords[result.unit_channels[ids]]
    neighbors = cKDTree(pos).query_pairs(40, output_type="ndarray")
    pairs = []
    medians = {}

    def amplitude(i):
        if i not in medians:
            medians[i] = np.median(result.spike_amplitudes[rows(i)])
        return medians[i]

    for i, j in ids[neighbors]:
        if counts[i] < counts[j]:
            i, j = j, i
        if counts[i] < seconds or np.linalg.norm(centers[i] - centers[j]) > 25:
            continue
        ratio = float(norm[i] / norm[j])
        relative = max(ratio, 1 / ratio)
        if relative > 1.95:
            continue
        # The child's waveform at w + shift matches the host at w.
        cosine, shift, _ = best_lag_cosine_ch(tpl[j], ch[j], tpl[i], ch[i], 4)
        rate = counts[i] / seconds
        if cosine < (0.90 if rate < 15 else 0.80):
            continue
        amp = ratio * amplitude(i) / max(0.01, amplitude(j))
        if 1 / 1.40 <= amp <= 1.40:
            pairs.append(_Pair(int(i), int(j), int(shift), float(cosine), relative, rate))
    return pairs


def _plan(result, coords, n_samples, protected, rows):
    t = result.spike_times
    ranked = []
    for pair in _find_pairs(result, coords, n_samples, protected, rows):
        a = t[rows(pair.host)]
        b = t[rows(pair.child)] + pair.shift
        test = _check(pair, a, b, n_samples)
        if test is not None:
            ranked.append((-pair.cosine, test[0], pair))
    joined, children, accepted = {}, set(), []
    for _, _, pair in sorted(ranked):
        i, j = pair.host, pair.child
        if i in children or j in children or j in joined:
            continue
        # A third fragment must also pass against the full tentative host.
        a = joined[i] if i in joined else t[rows(i)]
        b = t[rows(j)] + pair.shift
        test = _check(pair, a, b, n_samples)
        if test is not None:
            joined[i] = test[1]
            children.add(j)
            accepted.append(pair)
    return accepted, len(ranked)


def _apply(result, pairs, rows, n_samples, splits):
    t, u, amp = result.spike_times, result.spike_labels, result.spike_amplitudes
    joined, old, moved, shifted, hosts = {}, [], [], [], []
    for p in pairs:
        src = rows(p.child)
        a = joined[p.host] if p.host in joined else t[rows(p.host)]
        b = t[src] + p.shift
        keep = _eligible(a, b, 15, True) & (b >= 0) & (b < n_samples)
        joined[p.host] = np.sort(np.concatenate((a, b[keep])))
        old.append(src)
        moved.append(src[keep])
        shifted.append(b[keep])
        hosts.append(np.full(keep.sum(), p.host, dtype=u.dtype))

    # Remove child IDs from all per-unit arrays. D1's output IDs follow the same map.
    alive = np.ones(len(result.unit_ids), dtype=bool)
    alive[[p.child for p in pairs]] = False
    source_ids = np.flatnonzero(alive).astype(u.dtype)
    new_id = np.cumsum(alive, dtype=u.dtype) - 1
    for detail in splits:
        for name in ("parent", "child"):
            detail[name] = int(new_id[detail[name]])

    # Stable insertion after existing equal-time rows. Amplitudes follow source
    # row indices throughout. There is no lookup of spike identity by timestamp.
    old = np.concatenate(old)
    keep = np.ones(len(t), dtype=bool)
    keep[old] = False
    times = np.concatenate(shifted)
    order = np.argsort(times, kind="stable")
    times = times[order]
    retained = t[keep]
    added = np.searchsorted(retained, times, side="right") + np.arange(len(times))
    base = np.ones(len(retained) + len(times), dtype=bool)
    base[added] = False
    result.m8_history = dict(
        source_ids=source_ids, old_rows=old, time=t[old], label=u[old], amplitude=amp[old], added_rows=added
    )
    result.spike_times = np.empty(len(base), dtype=t.dtype)
    result.spike_times[base], result.spike_times[added] = retained, times
    result.spike_labels = np.empty(len(base), dtype=u.dtype)
    result.spike_labels[base] = new_id[u[keep]]
    result.spike_labels[added] = new_id[np.concatenate(hosts)[order]]
    result.spike_amplitudes = np.empty(len(base), dtype=amp.dtype)
    result.spike_amplitudes[base] = amp[keep]
    result.spike_amplitudes[added] = amp[np.concatenate(moved)[order]]
    result.unit_ids = np.arange(len(source_ids), dtype=result.unit_ids.dtype)
    for field in ("templates", "template_channels", "unit_channels", "template_norms"):
        setattr(result, field, getattr(result, field)[alive])
    return len(old) - len(added), len(added), new_id


def merge_final_fragments(result: SortResult, coords, fs, n_samples, enabled=True):
    """Apply the validated M8 decision and 15-sample dedup once, after FP screening."""
    info = dict(enabled=bool(enabled), proposed=0, accepted=0, moved=0, deduplicated=0, pairs=[])
    if not enabled or fs != 30000 or n_samples <= 0 or len(result.unit_ids) < 2 or not len(result.spike_times):
        info["skipped"] = "disabled" if not enabled else ("sample_rate" if fs != 30000 else "empty")
        return info
    if result.m8_history is not None:
        raise ValueError("M8_15 was already applied to this result")
    splits = result.diagnostics.get("post_6f", {}).get("static_splits", [])
    protected = np.zeros(len(result.unit_ids), dtype=bool)
    for split in splits:
        protected[[split["parent"], split["child"]]] = True
    ptr, idx = _group(result.spike_labels, len(protected))

    def rows(i):
        return idx[ptr[i] : ptr[i + 1]]

    pairs, info["proposed"] = _plan(result, coords, n_samples, protected, rows)
    if pairs:
        removed, moved, new_id = _apply(result, pairs, rows, n_samples, splits)
        info.update(accepted=len(pairs), deduplicated=removed, moved=moved)
        info["pairs"] = [dict(host=p.host, child=p.child, shift=p.shift, output=int(new_id[p.host])) for p in pairs]
    return info
