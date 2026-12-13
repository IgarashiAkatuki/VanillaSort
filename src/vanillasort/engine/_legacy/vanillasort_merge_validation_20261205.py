"""Validate candidate final merges; leave detector, K=10 and all earlier stages intact.

This standalone experiment imports the frozen 0.139 implementation. No installed
package or previous experiment is modified. Ground truth is loaded only by the
benchmark evaluator, after predictions have been constructed.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import copy
import json
from pathlib import Path
import time
import types

import numpy as np
from scipy.stats import fisher_exact
from threadpoolctl import threadpool_limits

from vanillasort.engine._legacy import vanillasort_quality_speed_v3_threshold as v

ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "vanillasort_merge_validation_20261205"
DEFAULT_VERIFY = dict(
    waveform_cap=256, waveform_cache_clusters=16, min_clean_waveforms=40,
    max_alignment_samples=4, min_waveform_coherence=0.9,
    min_projection_amplitude=0.5, max_projection_amplitude=2.0,
    strong_separation=3.0, strong_accuracy_lower=0.6, strong_gain=4.0,
    moderate_separation=1.5, moderate_accuracy_lower=0.55, moderate_gain=1.0,
    accuracy_confidence_z=1.96,
    projection_noise_floor=1.0,
    refractory_ms=1.5, shoulder_start_ms=5.0, shoulder_end_ms=20.0,
    min_cross_refractory_pairs=3, cross_pvalue=0.01,
    min_cross_relative_rate=0.25, max_auto_relative_rate=0.1,
)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def reference_folder(case):
    return ROOT / "vanillasort_threshold_0139_20261204/paired_benchmark" / case / "threshold_0.139"


class PhysicalCache:
    """Historical filtered recording with noise scale recomputed without GT."""
    def __init__(self, path, fs):
        self.data = np.load(path, mmap_mode="r")
        self.frames, self.channels = self.data.shape
        self.fs = fs
        self.scale = np.empty(self.channels, np.float32)
        for first in range(0, self.channels, 4):
            _, stat = v.b.pipeline.normalize(np.array(self.data[:, first:first + 4]))
            self.scale[first:first + 4] = np.asarray(stat["robust_scale"])
        self.peak_window_bytes = 0

    def windows(self, samples, before, after, scaled=False):
        ids = np.asarray(samples, np.int64)[:, None] + np.arange(-before, after)
        valid = (ids >= 0) & (ids < self.frames)
        out = np.array(self.data[np.clip(ids, 0, self.frames - 1)], copy=True)
        if scaled:
            out /= self.scale[None, None, :]
        out[~valid] = 0
        self.peak_window_bytes = max(self.peak_window_bytes, out.nbytes)
        return out

    def close(self):
        self.data._mmap.close()


def pair_count(a, b, low, high):
    """Count ordered A-B pairs with low < abs(dt) <= high, using sorted arrays."""
    return int(np.sum(np.searchsorted(b, a + high, side="right") -
                      np.searchsorted(b, a + low, side="right") +
                      np.searchsorted(b, a - low, side="left") -
                      np.searchsorted(b, a - high, side="left")))


def accuracy_lower_bound(successes, count, z):
    """Wilson lower bound: held-out evidence must exceed chance by a margin."""
    p = successes / count
    return (p + z * z / (2 * count) - z * np.sqrt(p * (1 - p) / count + z * z / (4 * count * count))) / (1 + z * z / count)


class MergeEvidence:
    """Memoized, GT-free evidence against merging a pair of local clusters.

    Waveforms are amplitude-normalized and aligned to a common reference. Two
    alternating folds build separate median templates and evaluate on held-out
    events. A distinguishable shape must generalize in BOTH folds and groups.
    Time evidence excludes the interval censored by the unchanged earlier NMS.
    """
    def __init__(self, samples, scores, stats, cache, fs, refractory_samples=12, params=None):
        self.samples, self.scores, self.stats, self.cache = samples, scores, stats, cache
        self.fs, self.censored = fs, refractory_samples
        self.params = {**DEFAULT_VERIFY, **(params or {})}
        self.ids = [np.flatnonzero(stats["indices"] == i) for i in range(len(stats["units"]))]
        self.trains = [np.sort(samples[ids]) for ids in self.ids]
        self.wave_cache = OrderedDict()
        self.memo = {}
        self.extractions = 0
        self.peak_cached_bytes = 0

    def waves(self, i):
        if i not in self.wave_cache:
            ids = self.ids[i]
            ids = ids[np.argsort(self.samples[ids], kind="stable")]
            ids = ids[v.b.within_unit_keep(self.samples[ids], self.scores[ids], np.zeros(len(ids), int), 2)]
            if len(ids) > self.params["waveform_cap"]:
                ids = ids[np.linspace(0, len(ids) - 1, self.params["waveform_cap"]).astype(int)]
            waves = self.cache.windows(self.samples[ids], 36, 36, scaled=True)
            waves -= waves.mean(axis=1, keepdims=True)
            self.wave_cache[i] = waves
            self.extractions += 1
            while len(self.wave_cache) > self.params["waveform_cache_clusters"]:
                self.wave_cache.popitem(last=False)
            self.peak_cached_bytes = max(self.peak_cached_bytes, sum(x.nbytes for x in self.wave_cache.values()))
        self.wave_cache.move_to_end(i)
        return self.wave_cache[i]

    def time_evidence(self, i, j):
        p = self.params
        a, b = self.trains[i], self.trains[j]
        low, high = self.censored, round(p["refractory_ms"] * self.fs / 1000)
        side_low = round(p["shoulder_start_ms"] * self.fs / 1000)
        side_high = round(p["shoulder_end_ms"] * self.fs / 1000)
        if high <= low or side_high <= side_low:
            raise ValueError("Invalid correlogram intervals")
        cross = pair_count(a, b, low, high)
        cross_side = pair_count(a, b, side_low, side_high)
        # Divide same-train counts by two: do not count each event pair twice.
        within = (pair_count(a, a, low, high) + pair_count(b, b, low, high)) // 2
        within_side = (pair_count(a, a, side_low, side_high) + pair_count(b, b, side_low, side_high)) // 2
        exposure = (high - low) / (side_high - side_low)
        cross_rate = cross / max(cross_side * exposure, 1.0)
        auto_rate = within / max(within_side * exposure, 1.0)
        pvalue = float(fisher_exact([[cross, cross_side], [within, within_side]], alternative="greater").pvalue)
        veto = (cross >= p["min_cross_refractory_pairs"] and pvalue < p["cross_pvalue"] and
                cross_rate >= p["min_cross_relative_rate"] and auto_rate <= p["max_auto_relative_rate"])
        return dict(cross_pairs=cross, cross_shoulder_pairs=cross_side, auto_pairs=within,
                    auto_shoulder_pairs=within_side, cross_relative_rate=cross_rate,
                    auto_relative_rate=auto_rate, fisher_pvalue=pvalue, evidence=bool(veto))

    def common_reference(self, i, j):
        templates = self.stats["templates"]
        channels = np.union1d(self.stats["quality_channels"][i], self.stats["quality_channels"][j])
        a, b = templates[i][:, channels].copy(), templates[j][:, channels].copy()
        best, shift = -np.inf, 0
        for s in range(-3, 4):
            x, y = a[max(0, s):min(60, 60 + s)], b[max(0, -s):min(60, 60 - s)]
            cosine = np.sum(x * y) / max(float(np.linalg.norm(x) * np.linalg.norm(y)), 1e-12)
            if cosine > best:
                best, shift = cosine, s
        aligned = np.zeros_like(b)
        aligned[max(0, shift):min(60, 60 + shift)] = b[max(0, -shift):min(60, 60 - shift)]
        # Match the median energy, removing mean amplitude differences as a nuisance.
        aligned *= np.linalg.norm(a) / max(float(np.linalg.norm(aligned)), 1e-12)
        return (a + aligned) * 0.5, channels

    def normalized_waves(self, i, reference, channels):
        raw = self.waves(i)[:, :, channels]
        ref = reference.ravel().astype(np.float64)
        norm2 = float(ref @ ref)
        best = np.full(len(raw), -np.inf)
        selected = np.empty((len(raw), len(ref)), np.float64)
        span = self.params["max_alignment_samples"]
        for start in range(6 - span, 7 + span):
            x = raw[:, start:start + 60].reshape(len(raw), -1).astype(np.float64)
            dot = x @ ref
            score = dot / np.maximum(np.linalg.norm(x, axis=1), 1e-12)
            use = score > best
            selected[use], best[use] = x[use], score[use]
        amplitude = selected @ ref / max(norm2, 1e-12)
        signal = np.maximum(np.sum(selected * selected, axis=1) - len(ref), 0.25 * norm2)
        coherence = selected @ ref / np.maximum(np.sqrt(signal * norm2), 1e-12)
        p = self.params
        good = ((coherence >= p["min_waveform_coherence"]) &
                (amplitude >= p["min_projection_amplitude"]) &
                (amplitude <= p["max_projection_amplitude"]))
        return selected[good] / amplitude[good, None], int(good.sum()), len(raw)

    def waveform_evidence(self, i, j):
        p = self.params
        if min(len(self.ids[i]), len(self.ids[j])) < p["min_clean_waveforms"]:
            return dict(sufficient=False, reason="too_few_events", strong=False, moderate=False)
        ref, channels = self.common_reference(i, j)
        x, nx, total_x = self.normalized_waves(i, ref, channels)
        y, ny, total_y = self.normalized_waves(j, ref, channels)
        if min(nx, ny) < p["min_clean_waveforms"]:
            return dict(sufficient=False, reason="too_few_clean_events", clean_counts=[nx, ny],
                        total_counts=[total_x, total_y], strong=False, moderate=False)
        rows = []
        for fold in (0, 1):
            tx, vx = x[fold::2], x[1 - fold::2]
            ty, vy = y[fold::2], y[1 - fold::2]
            mx, my = np.median(tx, axis=0), np.median(ty, axis=0)
            one = (mx + my) * 0.5
            direction = mx - my
            length = float(np.linalg.norm(direction))
            if length < 1e-10:
                rows.append(dict(separation=0., accuracy_x=.5, accuracy_y=.5,
                                 accuracy_lower_x=0., accuracy_lower_y=0., gain_x=0., gain_y=0.))
                continue
            direction /= length
            px, py = vx @ direction, vy @ direction
            center_x, center_y = float(mx @ direction), float(my @ direction)
            sx = 1.4826 * np.median(np.abs(px - np.median(px)))
            sy = 1.4826 * np.median(np.abs(py - np.median(py)))
            spread = max(float(np.sqrt((sx * sx + sy * sy) * .5)), p["projection_noise_floor"])
            separation = abs(float(np.median(px) - np.median(py))) / spread
            gain_x = np.median(np.sum((vx - one)**2 - (vx - mx)**2, axis=1))
            gain_y = np.median(np.sum((vy - one)**2 - (vy - my)**2, axis=1))
            correct_x = int((np.abs(px - center_x) < np.abs(px - center_y)).sum())
            correct_y = int((np.abs(py - center_y) < np.abs(py - center_x)).sum())
            rows.append(dict(separation=separation,
                accuracy_x=correct_x / len(px), accuracy_y=correct_y / len(py),
                accuracy_lower_x=float(accuracy_lower_bound(correct_x, len(px), p["accuracy_confidence_z"])),
                accuracy_lower_y=float(accuracy_lower_bound(correct_y, len(py), p["accuracy_confidence_z"])),
                gain_x=float(gain_x), gain_y=float(gain_y)))
        separation = min(z["separation"] for z in rows)
        accuracy = min(min(z["accuracy_x"], z["accuracy_y"]) for z in rows)
        accuracy_lower = min(min(z["accuracy_lower_x"], z["accuracy_lower_y"]) for z in rows)
        gain = min(min(z["gain_x"], z["gain_y"]) for z in rows)
        strong = separation >= p["strong_separation"] and accuracy_lower >= p["strong_accuracy_lower"] and gain >= p["strong_gain"]
        moderate = separation >= p["moderate_separation"] and accuracy_lower >= p["moderate_accuracy_lower"] and gain >= p["moderate_gain"]
        return dict(sufficient=True, clean_counts=[nx, ny], total_counts=[total_x, total_y], channels=channels,
                    folds=rows, min_separation=separation, min_accuracy=accuracy,
                    min_accuracy_lower=accuracy_lower, min_gain=gain,
                    strong=bool(strong), moderate=bool(moderate))

    def allow(self, i, j):
        if i == j:
            return True
        pair = tuple(sorted((int(i), int(j))))
        if pair not in self.memo:
            wave = self.waveform_evidence(*pair)
            timing = self.time_evidence(*pair)
            veto = wave["strong"] or (wave["moderate"] and timing["evidence"])
            self.memo[pair] = dict(local_units=self.stats["units"][list(pair)], waveform=wave,
                                   correlogram=timing, veto=bool(veto),
                                   reason="held_out_waveforms" if wave["strong"] else
                                   ("waveforms_and_correlogram" if veto else "insufficient_evidence_of_distinct_units"))
        return not self.memo[pair]["veto"]

    def audit(self):
        return dict(parameters=self.params, tested_pairs=len(self.memo),
                    vetoed_pairs=sum(row["veto"] for row in self.memo.values()),
                    pair_evidence=list(self.memo.values()), waveform_extractions=self.extractions,
                    peak_cached_waveform_bytes=self.peak_cached_bytes,
                    target_unit_count=None, ground_truth_used=False)


def quality_merge(samples, scores, stats, cache, fs, quality=None, unit_groups=None,
                  refractory_samples=12, verification=None):
    """The frozen v3 merge, with an additional pair-compatibility check only."""
    q = {**v.DEFAULT_QUALITY, **(quality or {})}
    units, indices = stats["units"], stats["indices"]
    counts, coherence = stats["counts"], stats["coherence"]
    core = (counts >= q["min_events"]) & (stats["peaks"] >= q["min_peak"]) & (np.abs(stats["offsets"]) <= q["max_offset"])
    eligible = core & (coherence >= q["min_anchor_coherence"]) & (counts * coherence >= q["min_coherent_events"])
    sim, ratio = stats["similarity"], stats["logratio"]
    compatible = np.ones(sim.shape, bool) if unit_groups is None else np.asarray([
        [unit_groups[int(u)] == unit_groups[int(w)] for w in units] for u in units], bool)
    evidence = MergeEvidence(samples, scores, stats, cache, fs, refractory_samples, verification)
    rank = np.argsort(-counts * coherence, kind="stable")
    anchors = []
    affected = set()
    for i in rank[eligible[rank]]:
        duplicates = [j for j in anchors if compatible[i, j] and sim[i, j] >= q["duplicate_cosine"] and
                      abs(ratio[i, j]) <= np.log(q["max_amplitude_ratio"])]
        same = False
        for j in duplicates:
            if evidence.allow(i, j):
                same = True
                break
            affected.update((int(i), int(j)))
        if same:
            continue
        anchors.append(int(i))
    anchors = np.asarray(anchors, int)
    mapping = np.full(len(units), -1, np.int32)
    accepted = np.zeros(len(units), bool)
    if len(anchors):
        distance = 1 - sim[:, anchors] + q["amplitude_weight"] * np.abs(ratio[:, anchors])
        distance[~compatible[:, anchors]] = np.inf
        for i in np.flatnonzero(core & (coherence >= q["min_fragment_coherence"])):
            for k, j in enumerate(anchors):
                if (compatible[i, j] and sim[i, j] >= q["fragment_cosine"] and
                    (int(j) in affected) and
                    abs(ratio[i, j]) <= np.log(q["max_amplitude_ratio"]) and not evidence.allow(i, j)):
                    distance[i, k] = np.inf
        order = np.argsort(distance, axis=1, kind="stable")
        best, rows = order[:, 0], np.arange(len(units))
        chosen = sim[rows, anchors[best]]
        margins = np.full(len(units), np.inf)
        if len(anchors) > 1:
            margins[:] = -np.inf
            valid = np.isfinite(distance[rows, best])
            margins[valid] = distance[rows[valid], order[valid, 1]] - distance[rows[valid], best[valid]]
        accepted = (core & (coherence >= q["min_fragment_coherence"]) & compatible[rows, anchors[best]] &
                    np.isfinite(distance[rows, best]) & (chosen >= q["fragment_cosine"]) &
                    (np.abs(ratio[rows, anchors[best]]) <= np.log(q["max_amplitude_ratio"])) & (margins >= q["min_margin"]))
        mapping[accepted] = best[accepted]
        mapping[anchors] = np.arange(len(anchors))
        accepted[anchors] = True
    labels = mapping[indices]
    priority = scores + np.isin(indices, anchors).astype(np.float32)
    keep = np.zeros(len(samples), bool)
    ids = np.flatnonzero(labels >= 0)
    keep[ids] = v.b.within_unit_keep(samples[ids], priority[ids], labels[ids], refractory_samples)
    return labels, keep, dict(config=q, local_units=units, local_counts=counts,
        coherent_event_fraction=coherence, peaks=stats["peaks"], offsets=stats["offsets"],
        anchor_local_units=units[anchors], accepted_local_units=units[accepted], cluster_to_unit=mapping,
        main_channels=stats["main_channels"][anchors], output_units=len(anchors),
        rejected_events=int((labels < 0).sum()), dedup_removed=int((labels >= 0).sum() - keep.sum()),
        output_events=int(keep.sum()), ground_truth_used=False, target_unit_count=None,
        peak_template_waveform_bytes=stats["peak_waveform_bytes"], merge_verification={**evidence.audit(),
        "affected_anchor_local_units": units[sorted(affected)]})


def sort_recording(recording, work_folder, *, device="cuda", model_path=v.b.MODEL_PATH, verification=None):
    """Full inference API with precisely the frozen upstream implementation.

    A private function namespace injects the final merge callback and captures
    its existing waveform cache. The imported module and its functions are not
    monkeypatched; concurrent calls have separate namespaces and state.
    """
    state = {}

    def summarize(cache, samples, scores, labels, locations):
        state["cache"] = cache
        return v.summarize_clusters(cache, samples, scores, labels, locations)

    def merge(samples, scores, stats, quality=None, unit_groups=None, refractory_samples=12):
        return quality_merge(samples, scores, stats, state["cache"], recording.get_sampling_frequency(),
                             quality, unit_groups, refractory_samples, verification)

    namespace = dict(v.sort_recording.__globals__)
    namespace.update(summarize_clusters=summarize, quality_merge=merge)
    run = types.FunctionType(v.sort_recording.__code__, namespace, "verified_sort_recording",
                             v.sort_recording.__defaults__, v.sort_recording.__closure__)
    run.__kwdefaults__ = copy.copy(v.sort_recording.__kwdefaults__)
    return run(recording, work_folder, params=dict(components=10, detection_threshold=.139,
               neighborhood_mode="dense", accelerate=True), quality=v.DEFAULT_QUALITY,
               device=device, model_path=model_path)


def development(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    cases = ["dev", "8s1", "8s2", "8s3", "8s7", "8s8", "8s9"]
    v.b.write_json(output / "frozen_plan.json", dict(cases=cases, parameters=DEFAULT_VERIFY,
        quality=v.DEFAULT_QUALITY, script_sha256=v.b.digest_file(__file__),
        role="Additional regression checks on historical 8-channel caches; no parameter sweep."))
    predictions = []
    v.torch.set_num_threads(8)
    with threadpool_limits(limits=8):
        for case in cases:
            folder = ROOT / "fixed_k_merge" / case
            events = dict(np.load(folder / "events.npz"))
            metadata = read(folder / "cache.json")
            cache = v.WaveCache(folder / "waves.npy", events["samples"])
            stats = v.summarize_clusters(cache, events["samples"], events["scores"], events["labels"], np.asarray(metadata["locations"]))
            outputs = {}
            for mode in ("baseline", "verified"):
                start = time.perf_counter()
                if mode == "baseline":
                    labels, keep, audit = v.quality_merge(events["samples"], events["scores"], stats)
                else:
                    labels, keep, audit = quality_merge(events["samples"], events["scores"], stats, cache, 30000)
                outputs[mode] = (v.sorting_from_events(events["samples"], labels, keep, 30000), audit, time.perf_counter() - start)
            cache.waves._mmap.close()
            predictions.append((case, outputs))
            print(f"DEV PREDICTED {case}", flush=True)
        rows = []
        for case, outputs in predictions:
            gt = v.si.load(v.dataset_path(case) / "ground_truth")
            for mode, (sorting, audit, seconds) in outputs.items():
                accuracy, _ = v.b.evaluate(gt, sorting)
                rows.append(dict(case=case, mode=mode, accuracy=accuracy, merge_seconds=seconds,
                                 merge_verification=audit.get("merge_verification")))
                print(f"DEV RESULT {case} {mode}: F1={accuracy['f1']:.6f} units={accuracy['units']}", flush=True)
    v.b.write_json(output / "results.json", rows)


def full_run(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    recording = v.si.load(v.dataset_path(args.case) / "recording")
    v.b.warmup(recording, v.b.MODEL_PATH, "cuda")
    before = v.b.source_manifest()
    with v.b.MemoryMonitor() as memory:
        start = time.perf_counter()
        sorting, audit, events, stats = sort_recording(recording, output / "work")
        seconds = time.perf_counter() - start
    frozen = dict(np.load(reference_folder(args.case) / "events.npz"))
    reference_stats = dict(np.load(reference_folder(args.case) / "statistics.npz"))
    for key in ("samples", "scores", "local_labels", "patches"):
        np.testing.assert_array_equal(events[key], frozen[key])
    for key in ("templates", "counts", "coherence", "quality_channels", "peaks", "offsets"):
        np.testing.assert_array_equal(stats[key], reference_stats[key])
    sorting.save(folder=output / "sorting")
    digest = v.b.sorting_digest(sorting)
    assert digest == v.b.sorting_digest(v.si.load(output / "sorting"))
    if args.replay_result:
        assert digest == read(args.replay_result)["output_digest"]
    np.savez_compressed(output / "events.npz", **events)
    np.savez_compressed(output / "statistics.npz", **stats)
    gt = v.si.load(v.dataset_path(args.case) / "ground_truth")
    accuracy, agreement = v.b.evaluate(gt, sorting)
    np.save(output / "agreement.npy", agreement)
    assert before == v.b.source_manifest()
    v.b.write_json(output / "result.json", dict(case=args.case, accuracy=accuracy, audit=audit,
        seconds=seconds, peak_rss_bytes=memory.peak, source_unchanged=True, upstream_exactly_unchanged=True,
        replay_output_matches=bool(args.replay_result), output_digest=digest,
        script_sha256=v.b.digest_file(__file__), source_sha256=before,
        timing_scope="Full sorting after CUDA warmup; includes model load, filters, detection, features, GMM and verified merge. Excludes import, export and GT evaluation."))
    print(f"FULL {args.case}: F1={accuracy['f1']:.6f} seconds={seconds:.3f} replay matched={bool(args.replay_result)}", flush=True)


def replay(args):
    """Re-evaluate final merging from byte-identical frozen upstream results."""
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    folder = reference_folder(args.case)
    ref = read(folder / "result.json")
    events = dict(np.load(folder / "events.npz"))
    stats = dict(np.load(folder / "statistics.npz"))
    recording = v.si.load(v.dataset_path(args.case) / "recording")
    locations, patches = v.b.local_neighborhoods(recording, mode="dense")
    partitions = v.b.patch_partition_keys(recording, patches)
    unit_groups = {int(u): partitions[int(u) // 10] for u in stats["units"]}
    assert ref["audit"]["parameters"]["components"] == 10
    assert ref["audit"]["config"]["profiles"]["d1"]["base_threshold"] == .139
    assert ref["quality"] == v.DEFAULT_QUALITY
    before = v.b.source_manifest()
    inputs = {str(folder / n): v.b.digest_file(folder / n) for n in ("result.json", "events.npz", "statistics.npz")}
    v.b.write_json(output / "frozen_plan.json", dict(case=args.case, params=DEFAULT_VERIFY,
        quality=v.DEFAULT_QUALITY, threshold=.139, components=10, inputs=inputs,
        script_sha256=v.b.digest_file(__file__), source_sha256=before,
        timing_scope="Final merge replay only; shared upstream templates loaded before timing. No detector, GMM or preprocessing included."))
    v.torch.set_num_threads(8)
    cache = PhysicalCache(ROOT / "gmm_benchmark" / args.case / "physical.npy", recording.get_sampling_frequency())
    try:
        with threadpool_limits(limits=8), v.b.MemoryMonitor() as memory:
            # The old merge must exactly reproduce the current baseline before evaluating a change.
            baseline_labels, baseline_keep, _ = v.quality_merge(events["samples"], events["scores"], stats,
                v.DEFAULT_QUALITY, unit_groups, ref["audit"]["config"]["refractory_samples"])
            np.testing.assert_array_equal(baseline_labels, events["labels"])
            np.testing.assert_array_equal(baseline_keep, events["keep"])
            times = {"baseline": [], "verified": []}
            outputs = {}
            for repeat in range(3):
                sequence = ["baseline", "verified"] if (repeat + (args.case == "32s2")) % 2 == 0 else ["verified", "baseline"]
                for mode in sequence:
                    start = time.perf_counter()
                    if mode == "baseline":
                        labels, keep, audit = v.quality_merge(events["samples"], events["scores"], stats,
                            v.DEFAULT_QUALITY, unit_groups, ref["audit"]["config"]["refractory_samples"])
                    else:
                        labels, keep, audit = quality_merge(events["samples"], events["scores"], stats, cache,
                            recording.get_sampling_frequency(), v.DEFAULT_QUALITY, unit_groups,
                            ref["audit"]["config"]["refractory_samples"])
                    times[mode].append(time.perf_counter() - start)
                    if mode in outputs:
                        np.testing.assert_array_equal(labels, outputs[mode][0])
                        np.testing.assert_array_equal(keep, outputs[mode][1])
                    outputs[mode] = (labels, keep, audit)
                    print(f"{args.case} {mode} repeat={repeat + 1} seconds={times[mode][-1]:.3f} units={audit['output_units']}", flush=True)
        # GT access starts only after BOTH algorithm outputs and timings are complete.
        import vanillasort_k15_20261204 as evaluation
        gt = v.si.load(v.dataset_path(args.case) / "ground_truth")
        rows = {}
        for mode, (labels, keep, audit) in outputs.items():
            dest = output / mode
            dest.mkdir()
            sorting = v.sorting_from_events(events["samples"], labels, keep, recording.get_sampling_frequency())
            sorting.set_property("main_channel_id", np.asarray(recording.channel_ids)[audit["main_channels"]])
            sorting.annotate(ground_truth_used=False, fixed_local_components=10, detector_threshold=.139,
                             experimental_merge_validation=(mode == "verified"))
            digest = v.b.sorting_digest(sorting)
            if mode == "baseline":
                assert digest == ref["output_digest"]
            sorting.save(folder=dest / "sorting")
            assert v.b.sorting_digest(v.si.load(dest / "sorting")) == digest
            np.savez_compressed(dest / "events.npz", **{**events, "labels": labels, "keep": keep})
            accuracy, agreement = v.b.evaluate(gt, sorting)
            np.save(dest / "agreement.npy", agreement)
            high = evaluation.evaluate_snr(args.case, sorting, accuracy, agreement)
            row = dict(case=args.case, mode=mode, accuracy=accuracy, snr_ge3=high,
                       merge_audit=audit, merge_seconds=times[mode], median_merge_seconds=float(np.median(times[mode])),
                       output_digest=digest, script_sha256=v.b.digest_file(__file__),
                       peak_rss_bytes=memory.peak, source_unchanged=True, upstream_exactly_unchanged=True,
                       timing_scope="Final merge only, including new waveform reads/validation; cached common templates excluded. Not end-to-end.")
            v.b.write_json(dest / "result.json", row)
            rows[mode] = row
            print(f"RESULT {args.case} {mode}: F1={accuracy['f1']:.6f}, high={high['macro_f1']:.6f}, units={accuracy['units']}", flush=True)
        assert before == v.b.source_manifest()
        assert inputs == {name: v.b.digest_file(name) for name in inputs}
        v.b.write_json(output / "comparison.json", rows)
    finally:
        cache.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("replay")
    run.add_argument("--case", choices=["32s1", "32s2"], required=True)
    run.add_argument("--output", required=True)
    dev = sub.add_parser("development")
    dev.add_argument("--output", required=True)
    full = sub.add_parser("full")
    full.add_argument("--case", choices=["32s1", "32s2"], required=True)
    full.add_argument("--output", required=True)
    full.add_argument("--replay-result")
    args = parser.parse_args()
    {"replay": replay, "development": development, "full": full_run}[args.command](args)


if __name__ == "__main__":
    main()
