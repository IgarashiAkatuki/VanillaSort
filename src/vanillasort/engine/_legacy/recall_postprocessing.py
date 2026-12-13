"""Final per-spike reassignment and high-confidence recall for existing units."""

from contextlib import contextmanager
from time import perf_counter
from types import SimpleNamespace

import numpy as np

from .template_competition import measure, reassign
from . import sort_progress


def novel_mask(query, known, radius=24):
    """Return candidate times farther than radius samples from every known spike."""
    if not len(known):
        return np.ones(len(query), dtype=bool)
    i = np.searchsorted(known, query)
    left = np.abs(query - known[np.maximum(i - 1, 0)])
    right = np.abs(query - known[np.minimum(i, len(known) - 1)])
    return np.minimum(left, right) > radius


def _add_supported(sorting, events, within_unit_keep):
    import spikeinterface as si

    z, amp, shape, repeat, template_z = events["features"].T
    valid = (
        (z >= 8)
        & (amp >= 0.72)
        & (amp <= 1.60)
        & (shape >= 0.75)
        & (repeat >= 0.86)
        & (template_z >= 7)
    )
    t, u = events["t"][valid], events["u"][valid]
    if not len(t):
        return sorting, 0
    keep = within_unit_keep(t, z[valid], u, 24)
    t, u = t[keep], u[keep]
    trains = {}
    added = 0
    for i, uid in enumerate(sorting.unit_ids):
        known = sorting.get_unit_spike_train(uid)
        extra = t[u == i]
        extra = extra[novel_mask(extra, known)]
        trains[uid] = np.sort(np.r_[known, extra])
        added += len(extra)
    if not added:
        return sorting, 0
    out = si.NumpySorting.from_unit_dict(trains, sorting.get_sampling_frequency())
    sorting.copy_metadata(out)
    return out, added


def with_recall(local, *, passes, additional_spikes=True):
    """Reuse the last correction grid and its whitened voltage for both final stages."""
    clone = local.clone
    original = local._refinement

    def factory(pool, workers, report, observe):
        grid = None
        completed = 0

        def remember(fn):
            def calculate(*args, **kwargs):
                nonlocal grid
                grid = fn(*args, **kwargs)
                return grid

            return calculate

        voltage = SimpleNamespace(**vars(local.voltage))
        voltage.template_grid = remember(voltage.template_grid)
        capture = clone(
            original,
            {
                **original.__globals__,
                "voltage": voltage,
                "_voltage_grid": remember(local._voltage_grid),
            },
        )
        native = capture(pool, workers, report, observe)
        native_pass = native.__globals__["voltage_pass"]

        def voltage_pass(signal, recording, seed):
            nonlocal completed, grid
            sort_progress.stage("Template correction", f"pass {completed + 1}/{passes}", completed / passes)
            out, info = native_pass(signal, recording, seed)
            completed += 1
            if completed != passes or not len(out.unit_ids):
                grid = None
                return out, info
            start = perf_counter()
            observations = measure(signal, grid[1:], out, workers=workers)
            out, moves = reassign(out, observations, "small_margin")
            reassigned_seconds = perf_counter() - start
            if observe:
                observe("recall_relabelled", out.to_spike_vector())
            added = 0
            start = perf_counter()
            if additional_spikes:
                trains = [out.get_unit_spike_train(uid) for uid in out.unit_ids]
                model = (trains, *grid[1:])
                if workers == 1:
                    events = voltage.catalog(signal, recording, out, model=model)
                else:
                    events = local._voltage_catalog(
                        signal,
                        recording,
                        out,
                        model,
                        workers=workers,
                        pool=pool,
                        report=report,
                    )
                out, added = _add_supported(
                    out, events, local.mixed.fast.b.within_unit_keep
                )
            grid = None
            details = {
                "reassigned": len(moves),
                "added": added,
                "relabel_seconds": reassigned_seconds,
                "additional_scan_seconds": perf_counter() - start,
            }
            if observe:
                observe("recall_spikes", out.to_spike_vector())
            return out, {**info, "recall_postprocessing": details}

        # The native driver opens a fresh read-only .npy map inside its temporary
        # directory. Explicitly release that handle before Windows removes the
        # directory, including when a worker's JIT retains a Python frame.
        mapped = None
        native_temp = native.__globals__["TemporaryDirectory"]

        def load_owned(*args, **kwargs):
            nonlocal mapped
            array = np.load(*args, **kwargs)
            if isinstance(array, np.memmap):
                mapped = array._mmap
            return array

        @contextmanager
        def work_directory(*args, **kwargs):
            nonlocal mapped
            with native_temp(*args, **kwargs) as folder:
                try:
                    yield folder
                finally:
                    if mapped is not None and not mapped.closed:
                        mapped.close()
                    mapped = None

        arrays = SimpleNamespace(**{**vars(np), "load": load_owned})
        return clone(
            native,
            {
                **native.__globals__,
                "voltage_pass": voltage_pass,
                "np": arrays,
                "TemporaryDirectory": work_directory,
            },
        )

    local._refinement = factory
    return local
