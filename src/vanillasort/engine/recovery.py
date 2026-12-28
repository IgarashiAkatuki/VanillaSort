"""Recover additional spikes with a firing-rate prior."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field

import numpy as np
from numba import njit
from scipy.spatial.distance import cdist

from .artifacts import _group
from .settings import SortResult


def _keys(templates, channels):
    # QC can remove and renumber units. Match only unchanged, unique waveforms
    # with identical channel order. An ambiguous match must never transfer spikes.
    return [
        (np.asarray(t, dtype=np.float32).tobytes(), np.asarray(c, dtype=np.int32).tobytes())
        for t, c in zip(templates, channels)
    ]


@dataclass
class LogRateCandidates:
    """One recording's small in-memory buffer. No raw signal or GPU storage."""

    source_keys: list[tuple[bytes, bytes]]
    parts: list[tuple[np.ndarray, ...]] = field(default_factory=list)
    rates: np.ndarray | None = None
    contamination: np.ndarray | None = None
    extra_scan: int = 0

    @classmethod
    def start(cls, templates, channels):
        return cls(_keys(templates, channels))

    def targets(self, rates, contamination, norms):
        self.rates = rates
        self.contamination = contamination
        return (rates >= 1.0) & (contamination <= 0.15) & (norms > 11.5)

    def remap(self, result):
        dest = _keys(result.templates, result.template_channels)
        n_src, n_dst = Counter(self.source_keys), Counter(dest)
        lookup = {k: i for i, k in enumerate(dest) if n_dst[k] == 1}
        return np.array([lookup.get(k, -1) if n_src[k] == 1 else -1 for k in self.source_keys], dtype=np.int32)

    def events(self):
        times, labels, amplitudes, probabilities = (np.concatenate(blocks) for blocks in zip(*self.parts))
        order = np.argsort(times, kind="stable")
        return times[order], labels[order], amplitudes[order], probabilities[order]


@njit(cache=True)
def _clear_of_existing(t, labels, candidates, ptr, order):
    """Both event streams are time ordered. Search only within the same unit."""
    pos = ptr.copy()
    keep = np.ones(len(candidates), np.bool_)
    for i, time in enumerate(candidates):
        u = labels[i]
        j, end = pos[u], ptr[u + 1]
        while j < end and t[order[j]] < time - 45:
            j += 1
        pos[u] = j
        if j < end and t[order[j]] <= time + 45:
            keep[i] = False
    return keep


@njit(cache=True)
def _compete(t, u, channels, near, rank):
    """NMS within 15 samples per unit and 10 samples across nearby channels."""
    keep = np.zeros(len(t), np.bool_)
    suppressed = np.zeros(len(t), np.bool_)
    for k in rank:
        if suppressed[k]:
            continue
        keep[k] = True
        for direction in (-1, 1):
            j = k + direction
            while 0 <= j < len(t) and abs(t[k] - t[j]) <= 15:
                if u[k] == u[j] or (abs(t[k] - t[j]) <= 10 and near[channels[u[k]], channels[u[j]]]):
                    suppressed[j] = True
                j += direction
    return keep


def _insert(result, times, labels, amplitudes):
    # Equivalent to a stable time sort of (existing, new). Keep sparse undo
    # indices in pre-M8 row space so unfiltered_spikes() remains reversible.
    rows = np.searchsorted(result.spike_times, times, side="right") + np.arange(len(times))
    old = np.ones(len(result.spike_times) + len(rows), dtype=bool)
    old[rows] = False
    result.log_rate_rows = rows
    for name, values in (("spike_times", times), ("spike_labels", labels), ("spike_amplitudes", amplitudes)):
        original = getattr(result, name)
        out = np.empty(len(old), dtype=original.dtype)
        out[old], out[rows] = original, values
        setattr(result, name, out)


def add_log_rate_spikes(
    result: SortResult, candidates: LogRateCandidates | None, coords: np.ndarray, seconds: float
) -> dict:
    """Apply the continuous confidence threshold and per-unit volume guard once."""
    info = dict(
        candidates=0,
        mapped=0,
        extra_scan=0,
        passing_before_budget=0,
        skipped_units=0,
        skipped_events=0,
        added=0,
        units=0,
    )
    if candidates is None:
        info["skipped"] = "inactive"
        return info
    if result.m8_history is not None or result.log_rate_rows is not None:
        raise ValueError("Log-rate recovery must run once, before M8")
    info["extra_scan"] = candidates.extra_scan
    if not candidates.parts:
        info["skipped"] = "no_candidates"
        return info
    times, source, amp, prob = candidates.events()
    info["candidates"] = len(times)
    labels = candidates.remap(result)[source]
    valid = labels >= 0
    info["mapped"] = int(valid.sum())
    if not info["mapped"]:
        info["skipped"] = "no_matching_templates"
        return info

    t, u, amp, prob, source = (x[valid] for x in (times, labels, amp, prob, source))
    rates = candidates.rates[source]
    n = len(result.templates)
    norms = np.linalg.norm(result.templates.reshape(n, -1), axis=1)
    threshold = np.clip(0.65 + 0.15 * np.log2(5.0 / np.maximum(rates, 1.0)), 0.45, 0.95)
    mask = (
        (rates >= 1.0)
        & (candidates.contamination[source] <= 0.15)
        & (norms[u] > 11.5)
        & (prob >= 0.45)
        & (amp * prob >= threshold)
    )
    ptr, order = _group(result.spike_labels, n)
    mask &= _clear_of_existing(result.spike_times, u, t, ptr, order)
    del order
    idx = np.flatnonzero(mask)
    rank = np.argsort(-prob[idx], kind="stable")
    near = cdist(coords, coords) <= 35.0
    idx = idx[_compete(t[idx], u[idx], result.unit_channels, near, rank)]
    # Count against the already screened train. Reject the entire unit's
    # additions when over the limit, without truncating or rerunning NMS.
    count = np.diff(ptr)
    peak = np.abs(result.templates).max(axis=(1, 2))
    strict = (peak >= 4.5) | (count < 3.0 * seconds)
    budget = np.where(strict, count // 10, count // 2)
    proposed = np.bincount(u[idx], minlength=n)
    over = proposed > budget
    info.update(passing_before_budget=len(idx), skipped_units=int(over.sum()), skipped_events=int(proposed[over].sum()))
    idx = idx[~over[u[idx]]]
    if len(idx):
        _insert(result, t[idx], u[idx], amp[idx])
        info.update(added=len(idx), units=int(np.count_nonzero((proposed > 0) & ~over)))
    return info
