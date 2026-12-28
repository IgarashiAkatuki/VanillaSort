"""Convert final events to the public 0.3.0 sorting and audit contract."""

from __future__ import annotations

import numpy as np


def _event_details(result):
    """Group final events once. Preserve the 0.3.0 per-unit ledger fields."""
    order = np.argsort(result.spike_labels, kind="stable")
    counts = np.bincount(result.spike_labels, minlength=len(result.unit_ids))
    boundaries = np.r_[0, counts.cumsum()]
    ledger = {}
    for unit, start, end in zip(result.unit_ids, boundaries, boundaries[1:]):
        idx = order[start:end]
        train = result.spike_times[idx]
        ledger[int(unit)] = dict(
            sample=train,
            target=np.full(len(idx), unit, dtype=np.int64),
            proposed_time=train.copy(),
            weight=result.spike_amplitudes[idx],
            scored=np.zeros(len(idx), dtype=bool),
            emitted=np.ones(len(idx), dtype=bool),
        )
    # Recovery precedes fragment consolidation. Only report recovered events
    # still present at the same sample on a surviving unit in the final train.
    additions = {}
    if result.log_rate_rows is not None and len(result.log_rate_rows):
        times, labels, _ = result.before_m8_spikes()
        rows = result.log_rate_rows
        source_ids = result.m8_history["source_ids"] if result.m8_history is not None else result.unit_ids
        for uid, source in enumerate(source_ids):
            selected = rows[labels[rows] == source]
            if len(selected):
                retained = np.intersect1d(times[selected], ledger[uid]["sample"])
                if len(retained):
                    additions[uid] = retained
    return ledger, additions


def as_sorting(result, source, config, *, details):
    from spikeinterface.core import NumpySorting

    times = result.spike_times
    labels = result.spike_labels
    if len(times) and (times.min() < 0 or times.max() >= source.samples):
        raise ValueError("Sorter produced events outside the recording")
    sorting = NumpySorting.from_samples_and_labels(
        times, labels, sampling_frequency=source.fs, unit_ids=result.unit_ids
    )
    channels = np.asarray(source.recording.channel_ids)
    sorting.set_property("main_channel_id", channels[np.asarray(result.unit_channels, dtype=np.intp)])
    sorting.annotate(curation_policy="waveform", ground_truth_used=False)
    audit = dict(
        result.diagnostics,
        engine="six_stage",
        timings=result.timings,
        end_to_end_seconds=result.timings["wall_s"],
        seed=config.seed,
        device=str(config.device),
        units=len(result.unit_ids),
        spikes=len(times),
    )
    decisions = dict(
        confirmed=audit.get("curation", {}),
        residual=audit.get("post_6f", {}),
        group_review=[],
    )
    ledger, additions = _event_details(result) if details else ({}, {})
    return sorting, audit, decisions, ledger, additions
