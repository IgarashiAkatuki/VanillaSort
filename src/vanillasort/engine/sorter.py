"""Coordinate the six-stage full engine for one segment."""

from __future__ import annotations

from .curation import curate_units
from .finishing import finalize, recover_spikes
from .fitting import first_pass, prepare_templates
from .preparation import find_units, prepare_traces
from .progress import SortProgress
from .rematching import second_pass
from .settings import SortResult
from .state import (
    Features,
    Matching,
    Motion,
    RunContext,
    Spikes,
    Templates,
    Traces,
)


def run_sorter(source, cfg, ckpt_cfg, *, teacher_batch=128, stage_cb=None) -> SortResult:
    """Sort a single recording using resolved weights and an explicit configuration."""
    with SortProgress(cfg.verbose) as log:
        ctx = RunContext(source, cfg, ckpt_cfg, log, teacher_batch, stage_cb)
        signal, motion = Traces(), Motion()
        features, units = Features(), Templates()
        fit, events = Matching(), Spikes()

        prepare_traces(ctx, signal, motion, features)
        unit_ts, unit_scores = find_units(ctx, signal, motion, features, units)
        prepare_templates(ctx, signal, motion, features, units, fit, unit_ts, unit_scores)
        del unit_ts, unit_scores
        first_pass(ctx, signal, motion, features, units, fit, events)
        curate_units(ctx, signal, motion, features, units, fit, events)
        second_pass(ctx, signal, motion, features, units, fit, events)
        recover_spikes(ctx, signal, motion, features, units, fit, events)
        return finalize(ctx, signal, motion, features, units, fit, events)
