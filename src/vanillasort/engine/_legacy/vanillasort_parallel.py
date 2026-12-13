"""VanillaSort with ready GMM and bounded downstream CPU parallelism.

python vanillasort_parallel.py RECORDING NEW_OUTPUT --stage-workers 4
"""

import argparse
import copy
import os
import sys
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, nullcontext
from functools import partial
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import psutil
from numba import njit

HERE = Path(__file__).resolve().parent
from vanillasort.engine._legacy import vanillasort_ready as ready

mixed = ready._release()
voltage = mixed.fx.voltage
clone = mixed.release.preset.clone
_known = voltage.fit_known
_candidates = voltage.residual_candidates


@njit(cache=True, nogil=True)
def _fit_voltage(values, bank, channels, power, reliability, times, units, order):
    return _known(values, bank, channels, power, reliability, times, units, order)


@njit(cache=True, nogil=True)
def _find_voltage(
    values, bank, channels, rank, power, noise, reliability, ts, us, occupied
):
    return _candidates(
        values, bank, channels, rank, power, noise, reliability, ts, us, occupied
    )


def _worker_count(value):
    if type(value) is not int or value < 1:
        raise ValueError("stage_workers must be a positive integer.")
    return min(value, os.cpu_count() or 1)


def _timed(function, key, report):
    def run(*args, **kwargs):
        begin = perf_counter()
        result = function(*args, **kwargs)
        report[key] = report.get(key, 0.0) + perf_counter() - begin
        return result

    return run


def _merge_evidence(base, pool):
    class ParallelMergeEvidence(base):
        def waveform_evidence(self, i, j):
            if (
                min(len(self.ids[i]), len(self.ids[j]))
                < self.params["min_clean_waveforms"]
            ):
                return super().waveform_evidence(i, j)
            # The serial reader owns the LRU, including eviction and audit counters.
            raw = {u: self.waves(u) for u in (i, j)}
            reader = copy.copy(self)
            reader.waves = raw.__getitem__
            right = None

            def normalized(unit, reference, channels):
                nonlocal right
                if unit == i:
                    right = pool.submit(
                        base.normalized_waves, reader, j, reference, channels
                    )
                    return base.normalized_waves(reader, i, reference, channels)
                return right.result()

            reader.normalized_waves = normalized
            return base.waveform_evidence(reader, i, j)

    return ParallelMergeEvidence


def _drift_bank(
    original,
    pool,
    workers,
    signal,
    trains,
    channels,
    geometry,
    motion,
    grid,
    fs,
    pitch,
    dense=False,
):
    # Each worker builds a disjoint bank before the ordered concatenation.
    # Use the original single allocation if retaining both would strain RAM.
    bank_bytes = (
        len(grid) * len(trains) * (4 * mixed.fast.previous.WIDTH * len(channels) + 16)
    )
    if len(trains) < 2 or bank_bytes > psutil.virtual_memory().available // 4:
        return original(
            signal, trains, channels, geometry, motion, grid, fs, pitch, dense
        )

    def compute(ids):
        return original(
            signal,
            [trains[i] for i in ids],
            channels,
            geometry,
            motion,
            grid,
            fs,
            pitch,
            dense,
        )

    batches = np.array_split(np.arange(len(trains)), min(workers, len(trains)))
    return tuple(
        np.concatenate(parts, axis=1) for parts in zip(*pool.map(compute, batches))
    )


def _drift_discovery(
    module, pool, signal, channels, geometry, motion, pitch, fs, *, workers=4
):
    points = module.local_peaks(signal, channels, geometry, pitch, fs)
    if len(points) < 100:
        return [], dict(native_peaks=len(points), waveform_modes=0)
    projected, centers, shape, amp = module.waveform_features(
        signal, channels, geometry, motion, pitch, fs, points
    )
    step = 3 * pitch
    ymin = step * np.floor(centers[:, 1].min() / step)

    def features_at_depth(mid):
        ids = np.flatnonzero(np.abs(centers[:, 1] - mid) <= 1.05 * step)
        if len(ids) < 90:
            return None
        if len(ids) > 9500:
            ids = ids[np.linspace(0, len(ids) - 1, 9500).astype(int)]
        nearest = np.argsort(np.abs(geometry[:, 1] - mid))[: min(14, len(channels))]
        vectors = projected[ids][:, nearest].reshape(len(ids), -1)
        vectors = vectors - np.median(vectors, axis=0)
        vectors /= np.sqrt(np.maximum(amp[ids, None], 5.0))
        eig, axes = np.linalg.eigh(vectors.T @ vectors / len(ids))
        embedding = (vectors @ axes[:, -7:]) / np.maximum(eig[-7:], 0.25) ** 0.3
        features = np.column_stack(
            (
                embedding,
                (centers[ids, 1] - mid) / (0.35 * pitch),
                centers[ids, 0] / (0.35 * pitch),
                4 * np.log(np.maximum(amp[ids], 1.0)),
                10 * shape[ids, 1:4],
            )
        )
        return ids, features

    def classify(mid, ids, features):
        modes = module.HDBSCAN(
            min_cluster_size=45,
            min_samples=12,
            cluster_selection_method="leaf",
            allow_single_cluster=False,
            copy=False,
        ).fit_predict(features)
        result = []
        for mode in np.unique(modes[modes >= 0]):
            subset = ids[modes == mode]
            if mid - step / 2 <= float(np.median(centers[subset, 1])) < mid + step / 2:
                result.append(points[subset, 0])
        return result

    # Keep LAPACK eigenproblems on the caller thread. Concurrent eigh calls
    # can stall the Windows BLAS runtime. HDBSCAN fits still overlap by depth.
    groups, pending = [], deque()
    for mid in np.arange(ymin, centers[:, 1].max() + step, step):
        inputs = features_at_depth(mid)
        if inputs is None:
            continue
        pending.append(pool.submit(classify, mid, *inputs))
        if len(pending) >= workers:
            groups.extend(pending.popleft().result())
    while pending:
        groups.extend(pending.popleft().result())
    return groups, dict(native_peaks=len(points), waveform_modes=len(groups))


def _voltage_grid(signal, recording, sorting, pool, workers):
    ids = sorting.unit_ids
    grid_size = max(1, len(range(4 * voltage.FS, len(signal), 8 * voltage.FS)))
    bank_bytes = grid_size * len(ids) * voltage.WIDTH * min(24, signal.shape[1]) * 4
    if len(ids) < 2 or bank_bytes > psutil.virtual_memory().available // 4:
        return voltage.template_grid(signal, recording, sorting)
    batches = [
        sorting.select_units(group)
        for group in np.array_split(ids, min(workers, len(ids)))
    ]
    build = partial(voltage.template_grid, signal, recording)
    cpu_grid = getattr(voltage, "vs_cpu_grid", None)
    reader = cpu_grid.current_reader(signal) if cpu_grid is not None else None
    if reader is not None:
        build = partial(build, cpu_reader=reader)
    grids = list(pool.map(build, batches))
    trains, centers, channels, bank, reliability = zip(*grids)
    return (
        [train for group in trains for train in group],
        centers[0],
        np.concatenate(channels),
        np.concatenate(bank, axis=1),
        np.concatenate(reliability, axis=1),
    )


def _voltage_block(signal, model, tt, uu, b0):
    """Scan one original one-second interior, with a private halo and residual."""
    _, grid, channels, bank, reliability = model
    b1 = min(b0 + voltage.FS, len(signal))
    lo, hi = max(0, b0 - 2 * voltage.WIDTH), min(len(signal), b1 + 2 * voltage.WIDTH)
    center = (b0 + b1) // 2
    left = int(np.clip(np.searchsorted(grid, center) - 1, 0, len(grid) - 1))
    right = min(left + 1, len(grid) - 1)
    ratio = np.clip((center - grid[left]) / max(1, grid[right] - grid[left]), 0, 1)
    h = np.ascontiguousarray(
        (1 - ratio) * bank[left] + ratio * bank[right], dtype=np.float32
    )
    rep = np.asarray(
        (1 - ratio) * reliability[left] + ratio * reliability[right], np.float32
    )
    energy = np.sum(h * h, axis=1)
    power = np.maximum(energy.sum(axis=1), 0.0001)
    rank = np.argsort(-energy, axis=1, kind="stable").astype(np.int32)
    residual = np.array(signal[lo:hi], np.float32, copy=True, order="C")
    a, b = tt.searchsorted([lo, hi])
    t, u = tt[a:b] - lo, uu[a:b]
    order = np.argsort(-power[u], kind="stable")
    amp, _ = _fit_voltage(residual, h, channels, power, rep, t, u, order)
    interior = (t + lo >= b0) & (t + lo < b1)
    scores = voltage.projected_scores(residual, h, channels)
    sigma = np.maximum(voltage.mad(scores[::11]), 0.01)
    possible = (scores >= np.maximum(3.9 * sigma, 0.34 * power)) & (
        scores == voltage.maximum_filter1d(scores, size=7, axis=0, mode="nearest")
    )
    possible[:, ~(rep >= 0.50)] = False
    occupied = np.zeros_like(possible)
    for t0, u0 in zip(t, u):
        occupied[max(0, t0 - 24) : min(len(residual), t0 + 25), u0] = True
    st, su = np.nonzero(possible & ~occupied)
    priority = np.argsort(-scores[st, su] / sigma[su], kind="stable")
    nt, nu, features = _find_voltage(
        residual,
        h,
        channels,
        rank,
        power,
        sigma,
        rep,
        st[priority],
        su[priority],
        occupied,
    )
    nt += lo
    keep = (nt >= b0) & (nt < b1)
    return (
        nt[keep],
        nu[keep],
        features[keep],
        t[interior] + lo,
        u[interior],
        amp[interior],
        rep[u[interior]],
    )


def _voltage_catalog(signal, recording, sorting, model, workers, pool, report):
    trains = model[0]
    if not trains:
        return voltage.catalog(signal, recording, sorting, model=model)
    starts = range(0, len(signal), voltage.FS)
    # FFT workspaces and residuals are private per block. Keep ample headroom
    # for the shared signal, other stages and a concurrently running recording.
    bytes_per_block = (voltage.FS + 4 * voltage.WIDTH) * (
        80 * len(trains) + 12 * signal.shape[1]
    )
    lanes = max(
        1,
        min(
            len(starts),
            workers,
            int(psutil.virtual_memory().available // (3 * bytes_per_block)),
        ),
    )
    report["voltage_block_workers"].append(lanes)
    if lanes == 1:
        return voltage.catalog(signal, recording, sorting, model=model)
    tt = np.concatenate(trains)
    uu = np.concatenate([np.full(len(x), i, np.int32) for i, x in enumerate(trains)])
    order = np.argsort(tt, kind="stable")
    scan = partial(_voltage_block, signal, model, tt[order], uu[order])
    with (
        nullcontext(pool) if lanes == workers else ThreadPoolExecutor(lanes) as executor
    ):
        rows = list(executor.map(scan, starts))
    keys = (
        "t",
        "u",
        "features",
        "original_t",
        "original_u",
        "original_amp",
        "original_rep",
    )
    return {key: np.concatenate(parts) for key, parts in zip(keys, zip(*rows))}


def _refinement(pool, workers, report, observe):
    def voltage_pass(signal, recording, sorting):
        grid = voltage.template_grid
        if workers > 1:
            grid = partial(_voltage_grid, pool=pool, workers=workers)
        model = _timed(grid, "refine_grid_seconds", report)(signal, recording, sorting)
        catalog = (
            voltage.catalog
            if workers == 1
            else partial(_voltage_catalog, pool=pool, workers=workers, report=report)
        )
        events = _timed(catalog, "refine_scan_seconds", report)(
            signal, recording, sorting, model=model
        )
        result, changes = voltage.materialize(sorting, events, "calibrated", clean=True)
        if observe:
            observe("refine_events", events)
            observe("refine_spikes", result.to_spike_vector())
        return result, changes

    return clone(
        voltage.refine_sorting, {**vars(voltage), "voltage_pass": voltage_pass}
    )


def _template_cache(base):
    class TemplateCache(base):
        def __init__(self, *args, **kwargs):
            self._readers = ExitStack()
            self._physical_views = {}
            super().__init__(*args, **kwargs)

        def share_for_templates(self):
            if (
                self.memory
                or self.channels > 256
                or np.dtype(np.intp).itemsize < 8
            ):
                return 0
            # Each physical channel already has a read-only file. Reuse its view
            # across all clusters and pair checks, without copying the recording.
            if not self._physical_views:
                try:
                    for channel in range(self.channels):
                        view = self._readers.enter_context(
                            super().channel("physical", channel)
                        )
                        self._physical_views[channel] = view
                except (MemoryError, OSError):
                    self._physical_views.clear()
                    self._readers.close()
            return sum(isinstance(view, np.memmap) for view in self._physical_views.values())

        def channel(self, kind, channel):
            if kind == "physical" and channel in self._physical_views:
                return nullcontext(self._physical_views[channel])
            return super().channel(kind, channel)

        def close(self):
            self._physical_views.clear()
            self._readers.close()
            super().close()

    return TemplateCache


def _install(upstream, pool, workers, report, observe):
    fast = upstream.__globals__["fast"]
    if fast is mixed.fast:
        raise RuntimeError("The installed preset requires a per-call backend.")
    fast.SharedCache = _template_cache(fast.SharedCache)
    summarize = fast._summarize

    def summary(cache, samples, scores, labels, locations, _workers):
        report["physical_channels_mapped"] = (
            cache.share_for_templates() if len(samples) and hasattr(cache, "share_for_templates") else 0
        )
        result = summarize(cache, samples, scores, labels, locations, workers)
        if observe:
            observe("summary", result)
        return result

    fast._summarize = summary
    previous = SimpleNamespace(**vars(fast.previous))
    fast.previous = previous
    merged = SimpleNamespace(**vars(previous.merged))
    if workers > 1:
        merged.MergeEvidence = _merge_evidence(merged.MergeEvidence, pool)
    previous.merged = merged
    module = previous.refine.__globals__
    bank, discovery = module["template_bank"], module["discover"]
    if workers > 1:
        bank = partial(_drift_bank, bank, pool, workers)
        discovery = partial(_drift_discovery, previous, pool, workers=workers)
    changes = {
        name: _timed(module[name], name + "_seconds", report)
        for name in ("fit_continuous", "link_fragments", "resolve_duplicates")
    }
    changes.update(
        template_bank=_timed(bank, "drift_bank_seconds", report),
        discover=_timed(discovery, "discover_seconds", report),
    )
    refine = clone(previous.refine, {**module, **changes})

    def tracking(*args, **kwargs):
        result = refine(*args, **kwargs)
        if observe:
            observe("tracking", result)
        return result

    previous.refine = tracking


def sort_recording(
    recording,
    work_folder,
    *,
    precision="fp32",
    device="cuda",
    passes=3,
    capture=None,
    schedule="ready",
    stage_workers=4,
    observe=None,
):
    """Return the normal five sorter outputs. One stage worker selects the reference."""
    workers = _worker_count(stage_workers)
    report = dict(stage_workers=workers, voltage_block_workers=[])
    with ThreadPoolExecutor(workers) if workers > 1 else nullcontext() as pool:

        def gate_runner(policy, observation, captured):
            runner = mixed._gate_runner(policy, observation, captured)
            original = runner.__globals__["configure_upstream"]

            def configure(upstream):
                _install(upstream, pool, workers, report, observe)
                return original(upstream)

            return clone(
                runner, {**runner.__globals__, "configure_upstream": configure}
            )

        settings = SimpleNamespace(**vars(mixed.fx))
        settings.voltage = SimpleNamespace(**vars(voltage))
        settings.voltage.refine_sorting = _refinement(pool, workers, report, observe)
        api = SimpleNamespace(**vars(mixed))
        api.fx, api._gate_runner = settings, gate_runner
        api.sort_recording = clone(mixed.sort_recording, vars(api))
        run = clone(ready.sort_recording, {**vars(ready), "_release": lambda: api})
        result = run(
            recording,
            work_folder,
            precision=precision,
            device=device,
            passes=passes,
            capture=capture,
            schedule=schedule,
        )
    result[1]["stage_parallelism"] = report
    return result


def main(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--stage-workers", type=int, default=4)
    parser.add_argument("--schedule", choices=("ready", "serial"), default="ready")
    parser.add_argument("--precision", choices=mixed.MODES, default="fp32")
    args, rest = parser.parse_known_args(argv)
    workers = _worker_count(args.stage_workers)
    if "-h" in rest or "--help" in rest:
        parser.print_help()

    def refine_seed(*args, **kwargs):
        report = dict(stage_workers=workers, voltage_block_workers=[])
        with ThreadPoolExecutor(workers) if workers > 1 else nullcontext() as pool:
            sorting, audit = _refinement(pool, workers, report, None)(*args, **kwargs)
        audit["stage_parallelism"] = report
        return sorting, audit

    run = partial(
        sort_recording,
        precision=args.precision,
        schedule=args.schedule,
        stage_workers=workers,
    )
    return clone(
        voltage.run_recording_cli,
        {**vars(voltage), "sort_recording": run, "refine_sorting": refine_seed},
    )(rest)


if __name__ == "__main__":
    main(sys.argv[1:])
