"""Reassess fallback units from the drift-aware VanillaSort study using the input recording.

The public entry point expects the final sorting, its events and its tracking audit.
It preserves the original unit IDs and needs no ground truth or unit-count prior.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.stats import binom


def pair_count(train, low, high):
    """Count positive lags in (low, high] samples."""
    return int(np.sum(np.searchsorted(train, train + high, side="right") -
                      np.searchsorted(train, train + low, side="right")))


def population_refractory(trains, fs, censor):
    if len(trains) < 3:
        return None
    step = max(1, round(0.00025 * fs))
    edges = np.arange(censor, round(0.008 * fs) + 1, step)
    outer_lo, outer_hi = round(0.012 * fs), round(0.032 * fs)
    curves = []
    for train in trains:
        reference = pair_count(train, outer_lo, outer_hi) * step / (outer_hi - outer_lo)
        if reference < 4:
            continue
        cumulative = np.array([pair_count(train, censor, edge) for edge in edges])
        curves.append(np.diff(cumulative) / reference)
    if len(curves) < 3:
        return None
    curve = np.median(curves, axis=0)
    above = curve >= 0.5
    crossings = np.flatnonzero(above[:-1] & above[1:])
    if not len(crossings) or crossings[0] < 2:
        return None
    return int(edges[crossings[0]])


def waveform_requests(recording, rows, fs, max_spikes=192):
    """Read event and time-shifted control windows in the same buffered I/O pass."""
    width = max(2, round(0.001 * fs))
    offsets = np.arange(-width, width + 1)
    margin = round(0.04 * fs) + width + 1
    length = recording.get_num_samples()
    rng = np.random.default_rng(20261205)
    times, unit_indices, channel_sets, spans = [], [], [], []
    start = 0
    for i, row in enumerate(rows):
        train = row["train"]
        valid = train[(train >= margin) & (train < length - margin)]
        if len(valid) > max_spikes:
            edges = np.linspace(0, len(valid), max_spikes + 1).astype(int)
            valid = valid[edges[:-1] + (rng.random(max_spikes) * np.diff(edges)).astype(int)]
        n = len(valid)
        shift = rng.integers(round(0.012 * fs), round(0.036 * fs) + 1, n)
        controls = valid + rng.choice([-1, 1], size=n) * shift
        times.extend((valid, controls))
        unit_indices.append(np.full(2*n, i, int))
        chosen = row["near_channels"]
        channel_sets.append(np.pad(chosen, (0, 12 - len(chosen)), mode="edge"))
        spans.append((start, n))
        start += 2*n
    times, unit_indices, channel_sets = np.concatenate(times), np.concatenate(unit_indices), np.array(channel_sets)
    waveforms = np.empty((len(times), len(offsets), 12), dtype=np.float32)
    order = np.argsort(times, kind="stable")
    block_size = max(1, round(fs))
    block_ids = times[order] // block_size
    for indices in np.split(order, np.flatnonzero(np.diff(block_ids)) + 1):
        if not len(indices):
            continue
        centers = times[indices]
        first = int(centers.min()) - width
        last = int(centers.max()) + width + 1
        traces = recording.get_traces(start_frame=first, end_frame=last)
        samples = centers[:, None] - first + offsets
        waveforms[indices] = traces[samples[:, :, None], channel_sets[unit_indices[indices], None, :]]
    for row, (s, n) in zip(rows, spans):
        k = len(row["near_channels"])
        yield times[s:s+n], waveforms[s:s+n, :, :k], waveforms[s+n:s+2*n, :, :k]


def held_out_voltage(times, events, controls, fs):
    if len(times) < 32 or events.shape[2] <= 4:
        return None
    folds = (times // max(1, round(2 * fs))) % 2
    if np.bincount(folds, minlength=2).min() < 12:
        folds = np.arange(len(times)) >= len(times) // 2
    passed, strengths = [], []
    for fold in (0, 1):
        train, test = folds == fold, folds != fold
        noise = controls[train]
        center = np.median(noise, axis=(0, 1))
        scale = np.maximum(1e-8, np.median(np.abs(noise-center), axis=(0, 1)))
        template = (np.median(events[train], axis=0) - np.median(noise, axis=0)) / (scale ** 2)
        template *= np.hanning(template.shape[0])[:, None]
        # The four nearest contacts to the output's main contact are excluded.
        kernel = template[:, 4:]
        bg = np.einsum("ntc,tc->n", noise[:, :, 4:], kernel)
        scores = np.einsum("ntc,tc->n", events[test, :, 4:], kernel)
        threshold = np.quantile(bg, .975)
        median = np.median(bg)
        spread = max(1e-8, 1.4826 * np.median(np.abs(bg - median)))
        passed.extend(scores > threshold)
        strengths.extend((scores - median) / spread)
    return dict(voltage_fraction=float(np.mean(passed)), voltage_dprime=float(np.median(strengths)),
                sampled_spikes=len(times))


def compare_fragments(rows, fs, censor, refractory):
    pairs = []
    for i, a in enumerate(rows):
        if "template" not in a:
            continue
        for b in rows[:i]:
            if a["group"] != b["group"] or b.get("template") is None or min(a["fit_fraction"], b["fit_fraction"]) > 0:
                continue
            end = refractory.get(a["group"])
            if end is None:
                continue
            _, ia, ib = np.intersect1d(a["near_channels"], b["near_channels"], return_indices=True)
            if not len(ia):
                continue
            ta, tb = a["template"], b["template"]
            aa, bb = ta[:, ia], tb[:, ib]
            cos = max(float(np.sum(aa[max(0, d):len(aa)+min(0,d)] * bb[max(0,-d):len(bb)-max(0,d)]))
                      for d in range(-3,4))
            threshold = max(.90, min(a["repeatability"], b["repeatability"]) - .035)
            if cos < threshold:
                continue
            left, right = a["train"], b["train"]
            def cross_count(low, high):
                forward = np.searchsorted(right, left + high, side="right") - np.searchsorted(right, left + low, side="right")
                reverse = np.searchsorted(left, right + high, side="right") - np.searchsorted(left, right + low, side="right")
                return int(forward.sum() + reverse.sum())
            low, high = round(.012 * fs), round(.032 * fs)
            close = cross_count(censor, end)
            wide = cross_count(low, high)
            expected = wide * (end-censor) / (high-low)
            p = (end-censor) / (end-censor + high-low)
            pairs.append(dict(a=a["unit_id"], b=b["unit_id"], cosine=cos, threshold=threshold,
                              observed=close, expected=expected, p=float(binom.cdf(close, close+wide, p))))
    return pairs


def unit_evidence(recording, sorting, events, tracking, detector_censor_ms=1.0, timing_only=False):
    fs = recording.get_sampling_frequency()
    if recording.get_num_segments() != 1 or sorting.get_num_segments() != 1:
        raise ValueError("the archived drift branch expects one segment")
    if not np.isclose(fs, sorting.get_sampling_frequency()):
        raise ValueError("recording and sorting sampling frequencies must agree")
    censor = round(detector_censor_ms * fs / 1000)
    active = {int(u): i for i, group in enumerate(tracking) if group.get("active")
              for u in group["output_ids"]}
    if not active or not len(sorting.unit_ids):
        return [], []
    take = np.asarray(events["keep"], bool)
    times, labels, scores = (np.asarray(events[k])[take] for k in ("samples", "labels", "scores"))
    order = np.lexsort((times, labels))
    times, labels, scores = times[order], labels[order], scores[order]
    ids, starts, counts = np.unique(labels, return_index=True, return_counts=True)
    trains = {int(u): (times[i:i+n], scores[i:i+n]) for u, i, n in zip(ids, starts, counts)}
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
        # The active drift branch stores 1 for retained seeds and a fitted
        # correlation z-score (>=5.75) for continuous-template detections.
        fitted = float(np.mean(score > 1))
        group = active[uid]
        if fitted >= .8 and len(train) >= 300:
            trusted.setdefault(group, []).append(train)
        channels = np.asarray(tracking[group]["channels"], int)
        distance = np.sum((locations[channels] - locations[ch]) ** 2, axis=1)
        near = channels[np.argsort(distance, kind="stable")[:12]]
        rows.append(dict(unit_id=uid, group=group, n=len(train), fit_fraction=fitted,
                         train=train, near_channels=near))
    refractory = {g: population_refractory(ts, fs, censor) for g, ts in trusted.items()}
    if not rows:
        return [], []
    if timing_only:
        margin = round(.04 * fs) + max(2, round(.001 * fs)) + 1
        length = recording.get_num_samples()
        for row in rows:
            train = row["train"]
            n_valid = int(np.sum((train >= margin) & (train < length-margin)))
            row["refractory_only"] = n_valid >= 32 and len(row["near_channels"]) > 4
        waves = ()
    else:
        waves = waveform_requests(recording, rows, fs)
    for row, (sample_times, event_waves, controls) in zip(rows, waves):
        if len(sample_times) < 32:
            continue
        event_waves = gaussian_filter1d(event_waves, fs*.000045, axis=1)
        controls = gaussian_filter1d(controls, fs*.000045, axis=1)
        event_waves -= event_waves.mean(axis=1, keepdims=True)
        controls -= controls.mean(axis=1, keepdims=True)
        if row["fit_fraction"] == 0:
            evidence = held_out_voltage(sample_times, event_waves, controls, fs)
            if evidence is not None:
                row.update(evidence)
        scale = np.maximum(1e-8, np.median(np.abs(controls-np.median(controls, axis=(0,1))), axis=(0,1)))
        folds = ((sample_times // max(1, round(2*fs))) % 2).astype(bool)
        if min(folds.sum(), (~folds).sum()) < 12:
            folds = np.arange(len(sample_times)) >= len(sample_times)//2
        halves = [(np.median(event_waves[m],axis=0)-np.median(controls[m],axis=0)) / scale for m in (folds,~folds)]
        halves = [x * np.hanning(len(x))[:, None] for x in halves]
        norms = [np.linalg.norm(x) for x in halves]
        row["repeatability"] = float(np.sum(halves[0]*halves[1])/max(1e-8,norms[0]*norms[1]))
        template = halves[0]+halves[1]
        row["template"] = (template/max(1e-8, np.linalg.norm(template))).astype(np.float32)
    pairs = compare_fragments(rows, fs, censor, refractory)
    for row in rows:
        end = refractory.get(row["group"])
        if end is not None:
            row["refractory_ms"] = end * 1000 / fs
        if end is not None and row["fit_fraction"] == 0:
            train = row["train"]
            low, high = round(.012 * fs), round(.032 * fs)
            close = pair_count(train, censor, end)
            wide = pair_count(train, low, high)
            expected = wide * (end - censor) / (high - low)
            p = (end - censor) / (end - censor + high - low)
            row.update(short_pairs=close, expected_pairs=expected,
                       refractory_p=float(binom.cdf(close, close+wide, p)))
        del row["train"], row["near_channels"]
        row.pop("template", None)
    return rows, pairs


def keep_unit(row):
    if row["fit_fraction"] > 0 or row.get("expected_pairs", 0) < 1:
        return True
    if "voltage_fraction" not in row and not row.get("refractory_only", False):
        return True
    return row["refractory_p"] <= .025 or row.get("voltage_fraction", 0) >= .20


def selected_merges(rows, pairs):
    by_id = {r["unit_id"]: r for r in rows}
    used = set()
    result = []
    for pair in sorted(pairs, key=lambda p: (p["p"], -p["cosine"])):
        a, b = pair["a"], pair["b"]
        if a in used or b in used or not (keep_unit(by_id[a]) or keep_unit(by_id[b])):
            continue
        if pair["expected"] < 6 or pair["observed"] > .15*pair["expected"] or pair["p"] > .01/max(1,len(pairs)):
            continue
        a, b = sorted([a,b], key=lambda u: (by_id[u]["fit_fraction"], by_id[u]["n"]), reverse=True)
        used.update((a,b))
        result.append((a,b))
    return result


def curated_sorting(sorting, rows, pairs, use_merges=True):
    from spikeinterface.core import NumpySorting

    kept = set(int(u) for u in sorting.unit_ids)
    kept.difference_update(r["unit_id"] for r in rows if not keep_unit(r))
    merges = selected_merges(rows, pairs) if use_merges else []
    if not merges:
        if len(kept) == len(sorting.unit_ids):
            return sorting
        return sorting.select_units([u for u in sorting.unit_ids if int(u) in kept])
    override = {}
    tol = round(.0004*sorting.get_sampling_frequency())
    for target, source in merges:
        primary = sorting.get_unit_spike_train(target)
        secondary = sorting.get_unit_spike_train(source)
        idx = np.searchsorted(primary,secondary)
        before, after = np.maximum(0,idx-1), np.minimum(len(primary)-1,idx)
        use = np.minimum(np.abs(primary[before]-secondary),np.abs(primary[after]-secondary)) > tol
        override[target] = np.sort(np.r_[primary,secondary[use]])
        kept.add(target)
        kept.discard(source)
    ids = [u for u in sorting.unit_ids if int(u) in kept]
    trains = {u: override[int(u)] if int(u) in override else sorting.get_unit_spike_train(u) for u in ids}
    result = NumpySorting.from_unit_dict(trains, sorting.get_sampling_frequency())
    for prop in sorting.get_property_keys():
        result.set_property(prop, sorting.get_property(prop, ids=ids))
    for key in sorting.get_annotation_keys():
        result.set_annotation(key, sorting.get_annotation(key), overwrite=True)
    return result


if __name__ == "__main__":
    import argparse
    import json
    from pathlib import Path
    import spikeinterface as si

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", required=True, type=Path, help="input SpikeInterface recording")
    parser.add_argument("--archive", required=True, type=Path, help="folder with sorting, events.npz and audit.json")
    parser.add_argument("--output", required=True, type=Path, help="new directory for the sorting and decisions")
    parser.add_argument("--mode", choices=["balanced", "refractory"], default="balanced",
                        help="include held-out voltage and fragment merges, or use spike timing alone")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new directory")
    recording = si.load(args.recording)
    original = si.load(args.archive / "sorting")
    audit = json.loads((args.archive / "audit.json").read_text(encoding="utf-8"))
    censor_ms = original.get_annotation("detector_nms_radius_ms")
    if censor_ms is None:
        censor_ms = 1000 * audit["nms_policy"]["neural_detection_samples"] / recording.get_sampling_frequency()
    with np.load(args.archive / "events.npz") as events:
        rows, pairs = unit_evidence(recording, original, events, audit["tracking"], censor_ms,
                                    timing_only=args.mode == "refractory")
    revised = curated_sorting(original, rows, pairs)
    args.output.mkdir(parents=True, exist_ok=False)
    revised.save(folder=args.output / "sorting")
    decisions = dict(mode=args.mode, recording=str(args.recording.resolve()), archive=str(args.archive.resolve()),
                     unit_evidence=rows, candidate_pairs=pairs, merged=selected_merges(rows,pairs),
                     quarantined_before_merging=[r["unit_id"] for r in rows if not keep_unit(r)],
                     input_units=len(original.unit_ids), output_units=len(revised.unit_ids))
    (args.output / "decisions.json").write_text(json.dumps(decisions, indent=2, allow_nan=False), encoding="utf-8")
