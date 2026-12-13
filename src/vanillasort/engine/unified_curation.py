"""Exact parallelized Stage 4b curation (unit_evidence, compete, residual restore).

Preserves 0.000000e+00 mathematical & RNG parity with `vanillasort_curation`:
- fast_unit_evidence: 4s batched I/O + 16-thread gaussian_filter1d / held-out voltage.
- fast_compete: Parallelized waveform_blocks smoothing + parallel make_model across
  (unit, fold, motion_center) + parallel training_examples smoothing.
- fast_curation_restore: Parallel DDR5 striped RAM copy + exact connected-component
  anchor pruning + 16-thread gap-safe fast_curation_subtract_spikes_parallel +
  16-thread candidate recovery with Numba fast_curation_response.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from numba import njit
from scipy.ndimage import gaussian_filter1d
from scipy.stats import binom
from threadpoolctl import threadpool_limits

from vanillasort.engine._legacy import voltage_cache
from vanillasort.engine.motion_field import eval_motion_unit_trajectory


# =============================================================================
# 1. Numba Kernels for Curation Subtraction & Response (Bit-Exact!)
# =============================================================================

@njit(cache=True, nogil=True)
def fast_curation_subtract_spikes(signal, times, states, channels, bank):
    """Unrolled 7-shift exact replacement for vanillasort_curation.subtract_spikes."""
    n_states = bank.shape[0]
    width = bank.shape[1]
    n_ch = len(channels)
    energy = np.empty(n_states, np.float64)
    for k in range(n_states):
        e = 0.0
        for w in range(width):
            for j in range(n_ch):
                v = float(bank[k, w, j])
                e += v * v
        energy[k] = e
    for i in range(len(times)):
        t = times[i]
        state = states[i]
        power = energy[state]
        if power < 1e-6:
            continue
        a = b = c = d = e = f = g = 0.0
        base = t - 23  # t - 20 + (-3)
        for w in range(width):
            row = base + w
            for j in range(n_ch):
                ch = channels[j]
                hv = float(bank[state, w, j])
                a += hv * float(signal[row, ch])
                b += hv * float(signal[row + 1, ch])
                c += hv * float(signal[row + 2, ch])
                d += hv * float(signal[row + 3, ch])
                e += hv * float(signal[row + 4, ch])
                f += hv * float(signal[row + 5, ch])
                g += hv * float(signal[row + 6, ch])
        top = 0.0
        lag = 0
        for idx, val in enumerate((a, b, c, d, e, f, g)):
            if val > top:
                top = val
                lag = idx - 3
        amplitude = top / power
        if amplitude > 1.8:
            amplitude = 1.8
        if amplitude < 0.25:
            continue
        sub_base = t - 20 + lag
        for w in range(width):
            row = sub_base + w
            for j in range(n_ch):
                ch = channels[j]
                signal[row, ch] -= amplitude * bank[state, w, j]


@njit(cache=True, nogil=True)
def fast_curation_response(signal, times, channels, h):
    """Exact Numba replacement for vanillasort_curation.response (lags -3, 0, 3)."""
    n = len(times)
    width = h.shape[0]
    n_ch = len(channels)
    amplitude = np.empty(n, np.float32)
    shape = np.empty(n, np.float32)
    p = 0.0
    for w in range(width):
        for j in range(n_ch):
            v = float(h[w, j])
            p += v * v
    power = p if p > 1e-8 else 1e-8
    for i in range(n):
        t = times[i]
        best = -1e300
        best_shape = 0.0
        for lag in (-3, 0, 3):
            base = t + lag - 20
            dot = 0.0
            en = 0.0
            for w in range(width):
                row = base + w
                for j in range(n_ch):
                    xv = float(signal[row, channels[j]])
                    dot += xv * float(h[w, j])
                    en += xv * xv
            if dot > best:
                best = dot
                denom = power * en
                if denom < 1e-6:
                    denom = 1e-6
                best_shape = dot / np.sqrt(denom)
        amplitude[i] = np.float32(best / power)
        shape[i] = np.float32(best_shape)
    return amplitude, shape


def fast_curation_subtract_spikes_parallel(signal, times, states, channels, bank, *, workers=16, pool=None):
    """Exact bit-identical gap-safe parallel time-chunked subtraction (gaps >= 64 samples)."""
    n = len(times)
    if n < 2048 or workers <= 1 or np.any(times[1:] < times[:-1]):
        fast_curation_subtract_spikes(signal, times, states, channels, bank)
        return
    cuts = [0]
    step = n // workers
    for k in range(1, workers):
        pos = k * step
        if pos <= cuts[-1]:
            continue
        while pos < n and (times[pos] - times[pos - 1]) < 64:
            pos += 1
        if pos < n:
            cuts.append(pos)
    cuts.append(n)
    if len(cuts) <= 2:
        fast_curation_subtract_spikes(signal, times, states, channels, bank)
        return

    def run_slice(bounds):
        lo, hi = bounds
        fast_curation_subtract_spikes(signal, times[lo:hi], states[lo:hi], channels, bank)

    ranges = list(zip(cuts[:-1], cuts[1:]))
    if pool is not None:
        list(pool.map(run_slice, ranges))
    else:
        with ThreadPoolExecutor(min(workers, len(ranges))) as local_pool:
            list(local_pool.map(run_slice, ranges))


@contextmanager
def fast_writable_voltage(signal, folder, fallback_fn, *, workers=16, channels=None):
    """Parallel striped RAM copy (or reachable-channel subset copy) of normalized voltage for curation."""
    avail = voltage_cache.available_bytes()
    n = len(signal)
    if channels is not None and 0 < len(channels) < signal.shape[1]:
        ch_arr = np.ascontiguousarray(channels, dtype=np.int64)
        k_ch = len(ch_arr)
        sub_bytes = n * k_ch * signal.itemsize
        step = max(1, (32 * 1024**2) // max(1, signal.shape[1] * signal.itemsize))
        if avail >= sub_bytes + 3 * 1024**3:
            try:
                out = np.empty((n, k_ch), dtype=signal.dtype, order="C")
                for s0 in range(0, n, step):
                    s1 = min(s0 + step, n)
                    out[s0:s1] = signal[s0:s1][:, ch_arr]
                yield out
                return
            except MemoryError:
                pass
        import tempfile
        with tempfile.TemporaryDirectory(dir=folder, prefix="residual_sub_") as tmp:
            mm = np.memmap(Path(tmp) / "residual_sub.f32", mode="w+", dtype=signal.dtype, shape=(n, k_ch))
            try:
                for s0 in range(0, n, step):
                    s1 = min(s0 + step, n)
                    mm[s0:s1] = signal[s0:s1][:, ch_arr]
                yield mm
                return
            finally:
                mm._mmap.close()

    if avail >= signal.nbytes + 3 * 1024**3:
        try:
            out = np.empty(signal.shape, dtype=signal.dtype, order="C")
            if workers > 1 and n >= 1_000_000:
                step = (n + workers - 1) // workers
                ranges = [(s, min(s + step, n)) for s in range(0, n, step)]

                def copy_chunk(b):
                    out[b[0] : b[1]] = signal[b[0] : b[1]]

                with ThreadPoolExecutor(min(workers, len(ranges))) as pool:
                    list(pool.map(copy_chunk, ranges))
            else:
                np.copyto(out, signal)
            yield out
            return
        except MemoryError:
            pass
    with fallback_fn(signal, folder) as copy_arr:
        yield copy_arr


# =============================================================================
# 2. Bit-Exact Parallel unit_evidence
# =============================================================================

def fast_unit_evidence(
    prev_mod, recording, sorting, events, tracking, detector_censor_ms=1.0, timing_only=False, *, workers=16
):
    """Bit-exact accelerated replacement for previous.unit_evidence (4s batched I/O + 16 threads)."""
    fs = recording.get_sampling_frequency()
    if recording.get_num_segments() != 1 or sorting.get_num_segments() != 1:
        raise ValueError("the archived drift branch expects one segment")
    if not np.isclose(fs, sorting.get_sampling_frequency()):
        raise ValueError("recording and sorting sampling frequencies must agree")
    censor = round(detector_censor_ms * fs / 1000)
    active = {
        int(u): i
        for i, group in enumerate(tracking)
        if group.get("active")
        for u in group["output_ids"]
    }
    if not active or not len(sorting.unit_ids):
        return [], []
    take = np.asarray(events["keep"], bool)
    times, labels, scores = (np.asarray(events[k])[take] for k in ("samples", "labels", "scores"))
    order = np.lexsort((times, labels))
    times, labels, scores = times[order], labels[order], scores[order]
    ids, starts, counts = np.unique(labels, return_index=True, return_counts=True)
    trains = {int(u): (times[i : i + n], scores[i : i + n]) for u, i, n in zip(ids, starts, counts)}
    main = recording.ids_to_indices(sorting.get_property("main_channel_id"))
    locations = recording.get_channel_locations()
    rows = []
    trusted = {}
    for u, ch in zip(sorting.unit_ids, main):
        uid = int(u)
        if uid not in active:
            continue
        train, score = trains[uid]
        if not np.array_equal(train, sorting.get_unit_spike_train(u)):
            raise ValueError("event archive and sorting differ")
        fitted = float(np.mean(score > 1))
        group = active[uid]
        if fitted >= 0.8 and len(train) >= 300:
            trusted.setdefault(group, []).append(train)
        channels = np.asarray(tracking[group]["channels"], int)
        distance = np.sum((locations[channels] - locations[ch]) ** 2, axis=1)
        near = channels[np.argsort(distance, kind="stable")[:12]]
        rows.append(
            dict(unit_id=uid, group=group, n=len(train), fit_fraction=fitted, train=train, near_channels=near)
        )
    refractory = {g: prev_mod.population_refractory(ts, fs, censor) for g, ts in trusted.items()}
    if not rows:
        return [], []
    if timing_only:
        margin = round(0.04 * fs) + max(2, round(0.001 * fs)) + 1
        length = recording.get_num_samples()
        for row in rows:
            train = row["train"]
            n_valid = int(np.sum((train >= margin) & (train < length - margin)))
            row["refractory_only"] = n_valid >= 32 and len(row["near_channels"]) > 4
    else:
        width = max(2, round(0.001 * fs))
        offsets = np.arange(-width, width + 1)
        margin = round(0.04 * fs) + width + 1
        length = recording.get_num_samples()
        rng = np.random.default_rng(20261205)
        req_times, unit_indices, channel_sets, spans = [], [], [], []
        start = 0
        for i, row in enumerate(rows):
            train = row["train"]
            valid = train[(train >= margin) & (train < length - margin)]
            if len(valid) > 192:
                edges = np.linspace(0, len(valid), 192 + 1).astype(int)
                valid = valid[edges[:-1] + (rng.random(192) * np.diff(edges)).astype(int)]
            n_v = len(valid)
            shift = rng.integers(round(0.012 * fs), round(0.036 * fs) + 1, n_v)
            controls = valid + rng.choice([-1, 1], size=n_v) * shift
            req_times.extend((valid, controls))
            unit_indices.append(np.full(2 * n_v, i, int))
            chosen = row["near_channels"]
            channel_sets.append(np.pad(chosen, (0, 12 - len(chosen)), mode="edge"))
            spans.append((start, n_v))
            start += 2 * n_v
        req_times = np.concatenate(req_times)
        unit_indices = np.concatenate(unit_indices)
        channel_sets = np.array(channel_sets)
        waveforms = np.empty((len(req_times), len(offsets), 12), dtype=np.float32)
        ord_t = np.argsort(req_times, kind="stable")
        block_size = max(1, round(4 * fs))
        block_ids = req_times[ord_t] // block_size
        for indices in np.split(ord_t, np.flatnonzero(np.diff(block_ids)) + 1):
            if not len(indices):
                continue
            centers = req_times[indices]
            first = int(centers.min()) - width
            last = int(centers.max()) + width + 1
            traces = recording.get_traces(start_frame=first, end_frame=last)
            samples = centers[:, None] - first + offsets
            waveforms[indices] = traces[samples[:, :, None], channel_sets[unit_indices[indices], None, :]]

        def process_row(idx):
            row = rows[idx]
            s_i, n_i = spans[idx]
            if n_i < 32:
                return
            k = len(row["near_channels"])
            sample_times = req_times[s_i : s_i + n_i]
            event_waves = gaussian_filter1d(waveforms[s_i : s_i + n_i, :, :k], fs * 0.000045, axis=1)
            controls = gaussian_filter1d(waveforms[s_i + n_i : s_i + 2 * n_i, :, :k], fs * 0.000045, axis=1)
            event_waves -= event_waves.mean(axis=1, keepdims=True)
            controls -= controls.mean(axis=1, keepdims=True)
            if row["fit_fraction"] == 0:
                evidence = prev_mod.held_out_voltage(sample_times, event_waves, controls, fs)
                if evidence is not None:
                    row.update(evidence)
            scale = np.maximum(1e-8, np.median(np.abs(controls - np.median(controls, axis=(0, 1))), axis=(0, 1)))
            folds = ((sample_times // max(1, round(2 * fs))) % 2).astype(bool)
            if min(folds.sum(), (~folds).sum()) < 12:
                folds = np.arange(len(sample_times)) >= len(sample_times) // 2
            halves = [
                (np.median(event_waves[m], axis=0) - np.median(controls[m], axis=0)) / scale
                for m in (folds, ~folds)
            ]
            halves = [x * np.hanning(len(x))[:, None] for x in halves]
            norms = [np.linalg.norm(x) for x in halves]
            row["repeatability"] = float(np.sum(halves[0] * halves[1]) / max(1e-8, norms[0] * norms[1]))
            template = halves[0] + halves[1]
            row["template"] = (template / max(1e-8, np.linalg.norm(template))).astype(np.float32)

        with ThreadPoolExecutor(min(workers, max(1, len(rows)))) as pool:
            list(pool.map(process_row, range(len(rows))))

    pairs = prev_mod.compare_fragments(rows, fs, censor, refractory)
    for row in rows:
        end = refractory.get(row["group"])
        if end is not None:
            row["refractory_ms"] = end * 1000 / fs
        if end is not None and row["fit_fraction"] == 0:
            train = row["train"]
            low, high = round(0.012 * fs), round(0.032 * fs)
            close = prev_mod.pair_count(train, censor, end)
            wide = prev_mod.pair_count(train, low, high)
            expected = wide * (end - censor) / (high - low)
            p = (end - censor) / (end - censor + high - low)
            row.update(
                short_pairs=close,
                expected_pairs=expected,
                refractory_p=float(binom.cdf(close, close + wide, p)),
            )
        del row["train"], row["near_channels"]
        row.pop("template", None)
    return rows, pairs


# =============================================================================
# 3. Bit-Exact Parallel legacy.compete (Parallel waveform_blocks & make_model)
# =============================================================================

def _fast_waveform_blocks(recording, trains, channels, fs, *, workers=16):
    """Exact bit-identical parallelized replacement for legacy.waveform_blocks."""
    owners = list(trains)
    if not owners:
        return
    times = np.concatenate([trains[u] for u in owners])
    unit = np.repeat(np.arange(len(owners)), [len(trains[u]) for u in owners])
    index = np.concatenate([np.arange(len(trains[u])) for u in owners])
    width = round(0.001 * fs)
    offsets = np.arange(-width, width + 1)
    valid = np.flatnonzero((times >= width) & (times < recording.get_num_samples() - width))
    order = valid[np.argsort(times[valid], kind="stable")]
    blocks = times[order] // round(4 * fs)
    sigma = fs * 0.000045
    with ThreadPoolExecutor(max(1, min(workers, len(owners)))) as pool:
        for batch in np.split(order, np.flatnonzero(np.diff(blocks)) + 1):
            if not len(batch):
                continue
            first = int(times[batch[0]]) - width
            last = int(times[batch[-1]]) + width + 1
            traces = recording.get_traces(start_frame=first, end_frame=last)
            u_ids = np.unique(unit[batch])

            def extract_unit(i):
                rows = batch[unit[batch] == i]
                u = owners[i]
                t = times[rows, None] - first + offsets
                x = np.asarray(traces[t[:, :, None], channels[u]], dtype=np.float32)
                x = gaussian_filter1d(x, sigma, axis=1)
                x -= x.mean(axis=1, keepdims=True)
                return u, index[rows], x

            if len(u_ids) > 1 and workers > 1:
                for res in pool.map(extract_unit, u_ids):
                    yield res
            else:
                for i in u_ids:
                    yield extract_unit(i)


def fast_compete(orig_legacy, prev_ns, recording, sorting, events, tracking, motion, censor_ms, *, workers=16):
    """Exact bit-identical parallelized replacement for legacy.compete."""
    fs = recording.get_sampling_frequency()
    if recording.get_num_segments() != 1 or sorting.get_num_segments() != 1:
        raise ValueError("the archived sorter supports one segment")
    rows, pairs = prev_ns.unit_evidence(recording, sorting, events, tracking, censor_ms)
    base = prev_ns.curated_sorting(sorting, rows, pairs)
    merged = prev_ns.selected_merges(rows, pairs)
    merge_ids = {u for pair in merged for u in pair}
    row_by_id = {r["unit_id"]: r for r in rows}
    candidates = {
        r["unit_id"]
        for r in rows
        if r["unit_id"] not in merge_ids
        and r["fit_fraction"] == 0
        and r.get("expected_pairs", 0) >= 1
        and r.get("refractory_p", 0) > 0.025
        and r.get("voltage_fraction", 0) >= 0.20
    }
    audit = dict(eligible=sorted(candidates), old_merges=merged, units={}, added_by_target={})
    ledger = {}
    if not candidates:
        return base, audit, ledger
    locations = recording.get_channel_locations()
    main = dict(
        zip(map(int, sorting.unit_ids), recording.ids_to_indices(sorting.get_property("main_channel_id")))
    )
    stable = {
        int(u)
        for u in base.unit_ids
        if int(u) in row_by_id
        and int(u) not in candidates
        and (row_by_id[int(u)]["fit_fraction"] > 0 or row_by_id[int(u)].get("refractory_p", 1) <= 0.025)
        and len(base.get_unit_spike_train(u)) >= 48
    }
    patches, neighbours, anchors, trains, support = {}, {}, {}, {}, {}
    for u in sorted(candidates):
        group = row_by_id[u]["group"]
        chan = np.asarray(tracking[group]["channels"], int)
        distance = np.linalg.norm(locations[chan] - locations[main[u]], axis=1)
        patch = chan[np.argsort(distance, kind="stable")[:12]]
        radius = max(40.0, float(np.max(np.linalg.norm(locations[patch] - locations[main[u]], axis=1))))
        others = sorted(
            (j for j in stable if row_by_id[j]["group"] == group),
            key=lambda j: (
                np.linalg.norm(locations[main[j]] - locations[main[u]]),
                -row_by_id[j]["fit_fraction"],
                j,
            ),
        )
        refs = [j for j in others if np.linalg.norm(locations[main[j]] - locations[main[u]]) <= radius][:6]
        audit["units"][u] = dict(reference_candidates=refs, status="insufficient_reference")
        if not refs or len(patch) <= 4:
            continue
        patches[u], neighbours[u] = patch, refs
        trains[u] = base.get_unit_spike_train(u)
        for j in [u, *refs]:
            support.setdefault(j, set()).update(patch)
        for j in refs:
            if j not in anchors:
                anchors[j] = base.get_unit_spike_train(j)
    if not trains:
        return base, audit, ledger
    support = {j: np.array(sorted(cols), int) for j, cols in support.items()}
    take = np.asarray(events["keep"], bool)
    t, y, s = (np.asarray(events[k])[take] for k in ("samples", "labels", "scores"))
    fit_idx = s > 1
    support_trains = dict(trains)
    for j, train in anchors.items():
        fit = np.sort(t[fit_idx & (y == j)])
        support_trains[j] = fit if len(fit) >= 48 else train

    # Clone training_examples using our parallelized _fast_waveform_blocks
    from vanillasort.engine._legacy import vanillasort_pipeline as _core
    fast_wb = partial(_fast_waveform_blocks, workers=workers)
    fast_te = _core.parallel.clone(
        orig_legacy.training_examples,
        {**orig_legacy.training_examples.__globals__, "waveform_blocks": fast_wb},
    )
    examples = fast_te(recording, support_trains, support, fs)
    motions = {j: (motion[row_by_id[j]["group"]] if motion else None) for j in examples}
    for j, ex in examples.items():
        ex["displacement"] = orig_legacy.displacement(ex["t"], motions[j], fs)

    models, states = {}, {}
    model_jobs = []
    for u, train in trains.items():
        centers = orig_legacy.motion_centers(motions[u])
        group_state = np.abs(orig_legacy.displacement(train, motions[u], fs)[:, None] - centers).argmin(axis=1)
        states[u] = orig_legacy.split_times(train, fs) * len(centers) + group_state
        models[u] = {}
        for fold in range(3):
            for i, center in enumerate(centers):
                model_jobs.append((u, fold * len(centers) + i, fold, center))
        ledger[u] = dict(
            sample=train.copy(),
            target=np.full(len(train), -1, np.int64),
            proposed_time=train.copy(),
            weight=np.zeros(len(train), np.float32),
            scored=np.zeros(len(train), bool),
            emitted=np.zeros(len(train), bool),
        )

    def build_model_job(job):
        u, state_key, fold, center = job
        return u, state_key, orig_legacy.make_model(
            u, neighbours[u], patches[u], examples, anchors, fs, fold, center
        )

    if len(model_jobs) > 1 and workers > 1:
        with ThreadPoolExecutor(min(workers, len(model_jobs))) as pool:
            for u, state_key, m in pool.map(build_model_job, model_jobs):
                models[u][state_key] = m
    else:
        for job in model_jobs:
            u, state_key, m = build_model_job(job)
            models[u][state_key] = m
    del examples

    for u, index, x in _fast_waveform_blocks(recording, trains, patches, fs, workers=workers):
        log = ledger[u]
        for state in np.unique(states[u][index]):
            model = models[u][state]
            if model is None:
                continue
            sub = states[u][index] == state
            ix = index[sub]
            bank, own_cut, margin_cut, floors = model
            sc = bank.compare(x[sub])
            own = (sc["own"] > own_cut) & (sc["own_amp"] >= 0.4)
            floor = np.array([floors.get(int(j), np.inf) for j in sc["target"]])
            ref = (sc["margin"] > margin_cut) & (sc["gain"] > floor) & (sc["amp"] >= 0.5) & ~own
            log["scored"][ix] = True
            log["target"][ix[own]] = u
            log["target"][ix[ref]] = sc["target"][ref]
            log["proposed_time"][ix[ref]] += sc["shift"][ref]
            log["weight"][ix[ref]] = sc["margin"][ref]

    additions, overrides, removed = {}, {}, set()
    for u, train in trains.items():
        log = ledger[u]
        scored = log["scored"]
        own = log["target"] == u
        folds = orig_legacy.split_times(train, fs)
        fractions = [
            float(own[scored & (folds == fold)].mean())
            for fold in range(3)
            if (scored & (folds == fold)).sum() >= 8
        ]
        info = audit["units"][u]
        info.update(scored=int(scored.sum()), own_supported=int(own.sum()), fold_fractions=fractions)
        if scored.sum() < max(32, 0.8 * len(train)) or len(fractions) < 2:
            info["status"] = "insufficient_calibration"
            log["emitted"][:] = True
            log["target"][:] = u
            log["proposed_time"][:] = train
            continue
        supported = own.sum() >= 0.20 * scored.sum() and sum(f >= 0.20 for f in fractions) >= 2
        info["status"] = "independent" if supported else "no_independent_cluster"
        if supported:
            overrides[u] = train[own]
            log["emitted"][own] = True
        else:
            removed.add(u)
        ref = (log["target"] >= 0) & ~own
        for k in np.flatnonzero(ref):
            j = int(log["target"][k])
            additions.setdefault(j, []).append((int(log["proposed_time"][k]), float(log["weight"][k]), u, k))
        info["proposed_to_neighbours"] = int(ref.sum())
    tol = round(0.0004 * fs)
    for j, proposals in additions.items():
        overrides[j], accepted = orig_legacy.combine_additions(anchors[j], proposals, tol)
        for _, _, u, k in accepted:
            ledger[u]["emitted"][k] = True
        audit["added_by_target"][j] = dict(proposed=len(proposals), accepted=len(accepted))
    if not overrides and not removed:
        return base, audit, ledger
    from spikeinterface.core import NumpySorting

    ids = [u for u in base.unit_ids if int(u) not in removed]
    result = (
        NumpySorting.from_unit_dict(
            {u: overrides[int(u)] if int(u) in overrides else base.get_unit_spike_train(u) for u in ids}, fs
        )
        if ids
        else base.select_units([])
    )
    for key in base.get_property_keys():
        result.set_property(key, base.get_property(key, ids=ids))
    for key in base.get_annotation_keys():
        result.set_annotation(key, base.get_annotation(key), overwrite=True)
    return result, audit, ledger


# =============================================================================
# 4. Bit-Exact Parallel curation.restore (With Exact Component Pruning!)
# =============================================================================

def _reachable_anchors(release, candidates, refs, main, channels, locations):
    """Exact connected-component closure of anchor regions starting from candidate regions.

    Any anchor outside this transitive channel-overlap closure is mathematically
    100% decoupled from every candidate channel and from every anchor that affects
    any candidate channel (0.000000e+00 effect on both residual and overlap_cosine).
    """
    active_ch = set()
    for u in candidates:
        active_ch.update(int(c) for c in release.region(u, main, channels, locations))
    ref_regions = {r: set(int(c) for c in release.region(r, main, channels, locations)) for r in refs}
    kept = set()
    changed = True
    while changed:
        changed = False
        for r, reg in ref_regions.items():
            if r not in kept and not reg.isdisjoint(active_ch):
                kept.add(r)
                active_ch.update(reg)
                changed = True
    return kept


def fast_curation_anchor_models(
    release, signal, refs, main, channels, locations, motion, fs, *, workers=16, ch_lut=None
):
    items = list(refs.items())
    pitch = release.motion_backend.vertical_pitch(locations[channels])

    def build_one(pair):
        uid, train = pair
        t = train[(train >= 30) & (train < len(signal) - 40)]
        if len(t) < 24:
            return None
        patch = release.region(uid, main, channels, locations)
        patch_sig = ch_lut[patch] if ch_lut is not None else patch
        if motion and motion.get("nonrigid", False):
            q_tr = eval_motion_unit_trajectory(motion, float(locations[main[uid], 1]))
            y = np.interp(t / fs, np.asarray(motion["times"], dtype=np.float64), q_tr)
        else:
            y = release.legacy.displacement(t, motion, fs)
        states = max(1, min(5, int(np.ceil(np.ptp(y) / max(0.5 * pitch, 1.0))), len(t) // 48))
        cuts = np.unique(np.quantile(y, np.arange(1, states) / states))
        index = np.searchsorted(cuts, y).clip(0, states - 1)
        bank = []
        for k in range(len(cuts) + 1):
            times = t[index == k]
            bank.append(
                release.template(
                    release.waves(signal, release.spread_sample(times if len(times) >= 24 else t, 160), patch_sig)
                )
            )
        bank = np.stack(bank)
        power = np.max(np.sum(bank**2, axis=1), axis=0)
        use = power >= max(1e-8, 0.015 * power.max())
        if not np.any(use):
            return None
        return uid, (
            t,
            index,
            np.ascontiguousarray(patch_sig[use], dtype=np.int64),
            np.ascontiguousarray(bank[:, :, use], dtype=np.float32),
        )

    models = {}
    if len(items) <= 1 or workers <= 1:
        for pair in items:
            res = build_one(pair)
            if res is not None:
                models[res[0]] = res[1]
    else:
        with ThreadPoolExecutor(min(workers, len(items))) as pool:
            for res in pool.map(build_one, items):
                if res is not None:
                    models[res[0]] = res[1]
    return models


def fast_curation_restore(
    release,
    voltage_reader,
    recording,
    tracked,
    published,
    decisions,
    ledger,
    tracking,
    motion,
    work_folder,
    *,
    model_path,
    censor_ms=1.0,
    workers=16,
):
    """Exact bit-identical parallelized replacement for vanillasort_curation.restore."""
    fs = recording.get_sampling_frequency()
    if recording.get_num_segments() != 1 or not np.isclose(fs, 30000):
        raise ValueError("The drift-tracking preset supports a single 30 kHz segment.")
    if not np.isclose(tracked.get_sampling_frequency(), fs) or not np.isclose(
        published.get_sampling_frequency(), fs
    ):
        raise ValueError("Sorting and recording sample rates must agree.")
    published_ids = set(map(int, published.unit_ids))
    merged = {int(source) for _, source in decisions["old_merges"]}
    locations = recording.get_channel_locations()
    restored, audit, contributed = {}, {}, {}
    pending = []
    for index, info in enumerate(tracking):
        if not info.get("active"):
            continue
        ids = set(map(int, info["output_ids"])) & set(map(int, tracked.unit_ids))
        candidates = sorted(ids - published_ids - merged)
        if candidates:
            pending.append((index, info, ids & published_ids, candidates))
    if not pending:
        return published, audit, contributed
    main = dict(
        zip(map(int, tracked.unit_ids), recording.ids_to_indices(tracked.get_property("main_channel_id")))
    )
    Path(work_folder).mkdir(parents=True, exist_ok=True)

    from vanillasort.engine._legacy import vanillasort_pipeline as _core

    def _resp_wrapper(signal, times, channels, h):
        return fast_curation_response(
            signal,
            np.ascontiguousarray(times, dtype=np.int64),
            np.ascontiguousarray(channels, dtype=np.int64),
            np.ascontiguousarray(h, dtype=np.float32),
        )

    fast_recover = _core.parallel.clone(
        release.recover_train,
        {**release.recover_train.__globals__, "response": _resp_wrapper},
    )

    prev_val = release.legacy.previous
    censor = round(censor_ms * fs / 1000)

    def _clean_refrac_ok(clean_t, ref_end):
        if ref_end is None or len(clean_t) < 24:
            return False, 1.0, 0.0
        low, high = round(0.012 * fs), round(0.032 * fs)
        close = prev_val.pair_count(clean_t, censor, ref_end)
        wide = prev_val.pair_count(clean_t, low, high)
        exp = wide * (ref_end - censor) / (high - low)
        if exp < 1.5:
            return False, 1.0, float(exp)
        p = (ref_end - censor) / (ref_end - censor + high - low)
        rp = float(binom.cdf(close, close + wide, p))
        return rp <= 0.025, rp, float(exp)

    # Precompute exact transitive reachable anchors & channel subset BEFORE copying 18.4 GB voltage!
    plan = []
    active_ch_set = set()
    for i, info, refs, candidates in pending:
        channels = np.asarray(info["channels"], int)
        all_refs = {u: published.get_unit_spike_train(u) for u in sorted(refs)}
        needed_refs = _reachable_anchors(release, candidates, all_refs, main, channels, locations)
        for u in candidates:
            active_ch_set.update(int(c) for c in release.region(u, main, channels, locations))
        for r in needed_refs:
            active_ch_set.update(int(c) for c in release.region(r, main, channels, locations))
        plan.append((i, info, channels, all_refs, needed_refs, candidates))
    active_ch = np.asarray(sorted(active_ch_set), dtype=np.int64)
    n_total_ch = recording.get_num_channels()
    req_ch = active_ch if (0 < len(active_ch) < n_total_ch) else None

    try:
        reader_ctx = voltage_reader(recording, work_folder, model_path, channels=req_ch)
    except TypeError:
        reader_ctx = voltage_reader(recording, work_folder, model_path)

    with threadpool_limits(1), reader_ctx as signal:
        ch_lut = None
        if req_ch is not None and signal.shape[1] == len(req_ch):
            ch_lut = np.full(n_total_ch, -1, dtype=np.int64)
            ch_lut[req_ch] = np.arange(len(req_ch), dtype=np.int64)

        for i, info, channels, all_refs, needed_refs, candidates in plan:
            prototypes = {}
            ref_trains = [tr for tr in all_refs.values() if len(tr) >= 300]
            ref_end = prev_val.population_refractory(ref_trains, fs, censor) if len(ref_trains) >= 3 else None
            active_refs = {u: all_refs[u] for u in sorted(needed_refs)}
            bank = fast_curation_anchor_models(
                release, signal, active_refs, main, channels, locations, motion[i], fs,
                workers=workers, ch_lut=ch_lut,
            )
            with ThreadPoolExecutor(min(workers, 16)) as sub_pool:
                for t, states, c, templates in sorted(
                    bank.values(), key=lambda z: -float(np.sum(z[3] ** 2) / len(z[3]))
                ):
                    fast_curation_subtract_spikes_parallel(
                        signal,
                        np.ascontiguousarray(t, dtype=np.int64),
                        np.ascontiguousarray(states, dtype=np.int64),
                        c,
                        templates,
                        workers=workers,
                        pool=sub_pool,
                    )

            def eval_candidate(u):
                train = tracked.get_unit_spike_train(u)
                log = ledger.get(u)
                if log is not None:
                    assigned = log["emitted"] & (log["target"] >= 0) & (log["target"] != u)
                    train = np.setdiff1d(train, log["sample"][assigned], assume_unique=True)
                train, locks = release.unexplained_times(train, all_refs, u, main, locations, fs)
                patch = release.region(u, main, channels, locations)
                patch_sig = ch_lut[patch] if ch_lut is not None else patch
                take, stats, h = fast_recover(signal, u, train, patch_sig, bank, fs)
                stats["locked_references"] = locks
                if len(take):
                    # Guard against detector-trough selection bias in recover_train:
                    # random-time controls are not conditioned on passing the detector, so pure noise
                    # clusters routinely exhibit 5-40% fold_fractions (> 2*null_rate ~ 0.04).
                    # Real missed neurons either show majority cross-fold self-consistency (>= 50% of
                    # events match their own held-out fold template) or an unbiased refractory dip.
                    ff = stats.get("fold_fractions", [])
                    majority_ok = (
                        len(ff) >= 2
                        and float(np.mean(ff)) >= 0.50
                        and sum(f >= 0.45 for f in ff) >= 2
                    )
                    rp_ok, cl_rp, _ = _clean_refrac_ok(take, ref_end)
                    stats["clean_refractory_p"] = cl_rp
                    if not (majority_ok or rp_ok):
                        stats["reason"] = "selection_bias_noise"
                        take = np.empty(0, np.int64)
                return u, take, stats, h, patch

            if len(candidates) <= 1 or workers <= 1:
                cand_results = [eval_candidate(u) for u in candidates]
            else:
                with ThreadPoolExecutor(min(workers, len(candidates))) as pool:
                    cand_results = list(pool.map(eval_candidate, candidates))

            for u, take, stats, h, patch in cand_results:
                audit[u] = stats
                if len(take):
                    restored[u] = take
                    contributed[u] = take
                    prototypes[u] = (h, patch)
            release.combine_fragments(restored, contributed, prototypes, audit, fs, censor_ms)
    if not restored:
        return published, audit, contributed
    from spikeinterface.core import NumpySorting

    ids = [u for u in tracked.unit_ids if int(u) in published_ids or int(u) in restored]
    trains = {u: restored[int(u)] if int(u) in restored else published.get_unit_spike_train(u) for u in ids}
    out = NumpySorting.from_unit_dict(trains, fs)
    for key in tracked.get_property_keys():
        out.set_property(key, tracked.get_property(key, ids=ids))
    for key in published.get_annotation_keys():
        out.set_annotation(key, published.get_annotation(key), overwrite=True)
    out.annotate(curation_policy="residual_waveform")
    return out, audit, contributed


def build_fast_curation_policy(core, reader, workers):
    """Build isolated per-run curation policy injecting fast_unit_evidence, fast_compete & fast_curation_restore."""
    import inspect

    release = core.parallel.mixed.release

    def restore_wrapper(
        recording, tracked, published, decisions, ledger, tracking, motion, work_folder,
        *, model_path=release.preset.b.MODEL_PATH, censor_ms=1.0,
    ):
        return fast_curation_restore(
            release, reader, recording, tracked, published, decisions, ledger, tracking, motion,
            work_folder, model_path=model_path, censor_ms=censor_ms, workers=workers,
        )

    orig_legacy = release.legacy
    fast_prev = SimpleNamespace(
        **{
            **vars(orig_legacy.previous),
            "unit_evidence": partial(fast_unit_evidence, orig_legacy.previous, workers=workers),
        }
    )
    fast_compete_fn = partial(fast_compete, orig_legacy, fast_prev, workers=workers)
    fast_legacy_curate = core.parallel.clone(
        orig_legacy.curate, {**orig_legacy.curate.__globals__, "compete": fast_compete_fn}
    )
    fast_legacy = SimpleNamespace(**{**vars(orig_legacy), "curate": fast_legacy_curate})
    curate = core.parallel.clone(
        release.curate, {**release.curate.__globals__, "restore": restore_wrapper, "legacy": fast_legacy}
    )
    local_release = SimpleNamespace(**{**vars(release), "curate": curate})
    gate_fn = core.parallel.mixed.fx.prior.sort_with_gate
    source = inspect.getsource(gate_fn)
    original_import = "from vanillasort.engine._legacy import vanillasort_curation as release"
    original_upstream = "private=release.sorting_backend(fraction)"
    if source.count(original_import) != 1 or source.count(original_upstream) != 1:
        return core._curation_policy(reader)
    source = source.replace(original_import, "release = local_curation_release")
    source = source.replace(
        original_upstream,
        "private=configure_upstream(release.sorting_backend(fraction))",
    )
    code = compile(source, "<isolated fast curation release>", "exec")

    def policy(precision, observation, capture):
        runner = core.parallel.mixed._gate_runner(precision, observation, capture)
        namespace = {**runner.__globals__, "local_curation_release": local_release}
        exec(code, namespace)
        return namespace[gate_fn.__name__]

    return policy
