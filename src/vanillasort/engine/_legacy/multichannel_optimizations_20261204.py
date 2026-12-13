"""Standalone VanillaSort multichannel experiment; never edits either package.

Implements proposals 1--4: task-local models/preprocessing, conservative event
association with ownership fallback, unconstrained iterative template merging,
and bounded per-cluster waveform extraction. Local GMM K remains fixed.

Use the existing benchmark environment:
  .venv/Scripts/python.exe -B multichannel_optimizations_20261204.py selfcheck
  .venv/Scripts/python.exe -B multichannel_optimizations_20261204.py benchmark

The sort_optimized() entry point accepts a SpikeInterface recording and never
accepts ground truth. Evaluation runs only after sorting and timing finish.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import heapq
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parent
SOURCE = Path(__file__).resolve().parents[3]

import numpy as np
import psutil
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits
import torch
import spikeinterface as si
import vanillasort
from vanillasort import ops, pipeline
from contextvars import ContextVar
from vanillasort.checkpoints import resolve_model as _pkg_resolve_model, load_detector, load_huidurep

_MODEL_OVERRIDE: ContextVar[tuple[str, object] | None] = ContextVar('_vs_model_override', default=None)

@contextlib.contextmanager
def model_context(model='default', model_path=None):
    token = _MODEL_OVERRIDE.set((model, model_path))
    try:
        yield
    finally:
        _MODEL_OVERRIDE.reset(token)

def resolve_model(model='default', model_path=None):
    override = _MODEL_OVERRIDE.get()
    if override is not None:
        ov_model, ov_path = override
        if model_path is None:
            model_path = ov_path
        if model == 'default':
            model = ov_model
    return _pkg_resolve_model(model=model, model_path=model_path)
from vanillasort.gating import resolve_gate, select_candidates
from vanillasort.geometry import local_neighborhoods, deduplicate_events

MODEL_PATH = None
DEFAULT_OUTPUT = ROOT / "multichannel_optimizations_20261204"
PARAMETERS = dict(
    components=22, seed=0, profile="d1", detector_batch=8, embedding_batch=128,
    neighborhood_mode="dense", cpu_threads=8, cache_memory_mb=256,
    association_jitter=2, association_cosine=0.995,
    association_amplitude_ratio=1.15, association_wave_cosine=0.98,
    merge_cosine=0.95, merge_amplitude_ratio=1.5, merge_distance_um=75.0,
    merge_min_events=20, merge_min_coherence=0.5,
    merge_refractory_ms=1.5, merge_max_violations=0.02,
    merge_max_violation_increase=0.005, template_sample_cap=500,
)


def jsonable(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [jsonable(v) for v in value]
    return value


def write_json(path, value):
    Path(path).write_text(json.dumps(jsonable(value), indent=2, allow_nan=False), encoding="utf-8")


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def source_manifest():
    paths = sorted((SOURCE / "src/vanillasort").rglob("*.py"))
    paths += sorted((SOURCE / "src/vanillasort/configs").glob("*.json"))
    pass
    return {str(p): digest_file(p) for p in paths}


def synchronize(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


class MemoryMonitor:
    """Process RSS sampled during sorting only; GPU uses PyTorch peak counters."""
    def __init__(self):
        self.process = psutil.Process()
        self.initial = self.process.memory_info().rss
        self.peak = self.initial
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._sample, daemon=True)

    def _sample(self):
        while not self.stop_event.wait(0.02):
            self.peak = max(self.peak, self.process.memory_info().rss)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.peak = max(self.peak, self.process.memory_info().rss)
        self.stop_event.set()
        self.thread.join()


class PreprocessingCache:
    """Exact whole-segment channel filtering; bounded RAM or per-channel files.

    Disk arrays are opened only while reading them, not held as resident full
    recording memmaps. All cache files are new, explicitly tracked, and removed
    individually on close. No recursive deletion is used.
    """
    def __init__(self, recording, segment, config, profile, folder, memory_mb=256):
        self.recording, self.segment = recording, segment
        self.frames = recording.get_num_samples(segment_index=segment)
        self.channels = recording.get_num_channels()
        self.fs = recording.get_sampling_frequency()
        self.profile = profile
        self.folder = Path(folder)
        self.paths = []
        self.scale = np.empty(self.channels, np.float32)
        self.memory = self.frames * self.channels * 4 * 3 <= memory_mb * 1024**2
        self.values = {k: {} for k in ("physical", "canonical", "detector")}
        if not self.memory:
            self.folder.mkdir(parents=True, exist_ok=False)
        self.peak_window_bytes = 0
        self.filter_channel_passes = 0
        channel_ids = np.asarray(recording.channel_ids)
        started = time.perf_counter()
        try:
            for first in range(0, self.channels, 4):
                channels = np.arange(first, min(first + 4, self.channels))
                raw = np.empty((self.frames, len(channels)), np.float32)
                for start in range(0, self.frames, 300_000):
                    stop = min(start + 300_000, self.frames)
                    raw[start:stop] = recording.get_traces(
                        segment_index=segment, start_frame=start, end_frame=stop,
                        channel_ids=channel_ids[channels])
                if recording.has_scaleable_traces():
                    raw *= recording.get_channel_gains()[channels]
                    raw += recording.get_channel_offsets()[channels]
                canonical_raw = pipeline.filtered_signal(raw, self.fs, config["profiles"]["canonical"]["filter"])
                canonical, canonical_stats = pipeline.normalize(canonical_raw)
                self.filter_channel_passes += len(channels)
                if profile == "canonical":
                    physical, detector = canonical_raw, canonical
                    stats = canonical_stats
                else:
                    physical = pipeline.filtered_signal(raw, self.fs, config["profiles"][profile]["filter"])
                    detector, stats = pipeline.normalize(physical)
                    self.filter_channel_passes += len(channels)
                self.scale[channels] = np.asarray(stats["robust_scale"])
                for kind, array in (("physical", physical), ("canonical", canonical), ("detector", detector)):
                    for j, channel in enumerate(channels):
                        self._put(kind, int(channel), array[:, j])
            self.seconds = time.perf_counter() - started
        except BaseException:
            self.close()
            raise

    def _put(self, kind, channel, value):
        if self.memory:
            self.values[kind][channel] = np.array(value, dtype=np.float32, copy=True)
        else:
            path = self.folder / f"{kind}_{channel}.npy"
            np.save(path, np.asarray(value, np.float32))
            self.paths.append(path)
            self.values[kind][channel] = path

    @contextlib.contextmanager
    def channel(self, kind, channel):
        value = self.values[kind][int(channel)]
        if self.memory:
            yield value
        else:
            array = np.load(value, mmap_mode="r")
            try:
                yield array
            finally:
                array._mmap.close()

    def read(self, kind, channels):
        result = np.empty((self.frames, len(channels)), np.float32)
        for j, channel in enumerate(channels):
            with self.channel(kind, channel) as values:
                result[:, j] = values
        return result

    def windows(self, samples, before, after, channels=None, kind="physical", scaled=False):
        channels = np.arange(self.channels) if channels is None else np.asarray(channels)
        samples = np.asarray(samples, np.int64)
        indices = samples[:, None] + np.arange(-before, after)
        valid = (indices >= 0) & (indices < self.frames)
        indices = np.clip(indices, 0, self.frames - 1)
        result = np.empty((len(samples), before + after, len(channels)), np.float32)
        for j, channel in enumerate(channels):
            with self.channel(kind, channel) as values:
                result[:, :, j] = values[indices]
            if scaled:
                result[:, :, j] /= self.scale[channel]
        result[~valid] = 0
        self.peak_window_bytes = max(self.peak_window_bytes, result.nbytes)
        return result

    def close(self):
        self.values.clear()
        for path in self.paths:
            path.unlink(missing_ok=True)
        self.paths.clear()
        if not self.memory and self.folder.exists():
            self.folder.rmdir()


class InferenceContext:
    def __init__(self, config, device, params):
        self.config, self.device, self.params = config, torch.device(device), params
        self.detector = load_detector(config, self.device)
        self.embedder = load_huidurep(config, self.device)
        self.detector_batch = params["detector_batch"]
        self.embedding_batch = params["embedding_batch"]


def detect_patch(context, cache, coords, channels, owners, patch_index, segment):
    config = context.config
    signal = cache.read("detector", channels)
    times, scores, detector_audit = pipeline.infer_candidates(
        context.detector, signal, coords - coords.mean(axis=0, keepdims=True),
        config, context.device, context.detector_batch, verbose=False)
    context.detector_batch = detector_audit["final_batch_size"]
    del signal
    canonical = cache.read("canonical", channels)
    snrs = ops.estimate_candidate_event_snrs_by_channel(canonical, times, np.ones(4, np.float32), config["event_snr_radius"])
    del canonical
    settings = resolve_gate(config, context.params["profile"])
    positions, gate_audit = select_candidates(
        times, scores, snrs, settings, fs_hz=cache.fs, channel_ids=channels,
        channel_locations=coords, segment_index=segment, neighborhood_index=patch_index,
        profile=context.params["profile"], event_snr_radius=config["event_snr_radius"])
    times, scores, snrs = times[positions], scores[positions], snrs[positions]
    complete = (times >= 30) & (times < cache.frames - 30)
    times, scores, snrs = times[complete], scores[complete], snrs[complete]
    main = channels[np.argmax(snrs, axis=1)]
    sorted_snrs = np.sort(snrs, axis=1)
    fallback = (sorted_snrs[:, -1] >= config["primary_snr"]) & (
        (snrs >= config["secondary_snr"]).sum(axis=1) >= config["min_secondary_channels"] + 1)
    return dict(samples=times, scores=scores, main_channels=main,
                patches=np.full(len(times), patch_index, np.int32),
                owned=np.isin(main, owners), fallback_eligible=fallback), {
                    "detector": detector_audit, "gate": gate_audit,
                    "before_ownership": len(times), "owned": int(np.isin(main, owners).sum())}


def cluster_patch(context, cache, channels, samples, scores):
    """The unchanged pretrained embedding + fixed-K GMM + residual algorithm."""
    if not len(samples):
        return np.empty(0, np.int32), {"events": 0}
    if len(samples) < context.params["components"]:
        raise ValueError(f"Patch has {len(samples)} events below fixed K={context.params['components']}; K was not changed")
    kind = "detector" if context.params["profile"] == "canonical" else "physical"
    waves = cache.windows(samples, 30, 30, channels, kind=kind)
    amplitudes = np.ptp(waves, axis=1)
    auxiliary, _ = ops.amplitude_contrasts(amplitudes.astype(np.float64))
    ids = np.flatnonzero((samples >= 32) & (samples + 32 <= cache.frames))
    padded = cache.windows(samples[ids], 32, 32, channels, kind=kind)
    inputs = ops.preprocess_spikeforest_data(waves, normalize=True, interpolate=90, repeat=True, repeat_times=3, max_channels=11)
    del waves
    features, embedding_audit = pipeline.embeddings(context.embedder, inputs, context.device, context.embedding_batch, verbose=False)
    context.embedding_batch = embedding_audit["final_batch_size"]
    del inputs
    result, audit = pipeline.cluster(features, auxiliary, padded, ids, samples, scores,
                                     cache.fs, context.params["components"], context.params["seed"], context.config)
    main_channels = {int(unit): int(channels[np.argmax(np.median(amplitudes[result["labels"] == unit], axis=0))])
                     for unit in np.unique(result["labels"])}
    return result["labels"], {"events": len(samples), "embedding": embedding_audit,
                             "clustering": audit, "main_channel_indices": main_channels}


def candidate_signatures(cache, candidates, patches, config):
    n = len(candidates["samples"])
    footprint = np.empty((n, cache.channels), np.float32)
    wave = np.empty((n, 25), np.float32)
    owner_of = np.full(cache.channels, -1, np.int32)
    for patch, (_, owners) in enumerate(patches):
        owner_of[owners] = patch
    if np.any(owner_of < 0):
        raise ValueError("Every physical channel must have an owner neighborhood")
    owner_channels = np.asarray([patches[owner_of[c]][0] for c in range(cache.channels)])
    canonical_main = np.empty(n, np.int64)
    fallback = np.empty(n, bool)
    for start in range(0, n, 2048):
        end = min(start + 2048, n)
        windows = cache.windows(candidates["samples"][start:end], 12, 13, kind="canonical")
        spatial = np.maximum(0, -windows.min(axis=1))
        footprint[start:end] = spatial
        main = candidates["main_channels"][start:end].copy()
        rows = np.arange(end - start)
        # A partial patch can call a weak flank the "main" contact. Follow the
        # same per-channel SNR in that contact's OWNER context until a local
        # spatial maximum is reached. Independent local maxima remain distinct.
        # Amplitude strictly increases, or channel index decreases on a tie.
        for _ in range(cache.channels):
            contexts = owner_channels[main]
            best = contexts[rows, np.argmax(spatial[rows[:, None], contexts], axis=1)]
            previous, following = spatial[rows, main], spatial[rows, best]
            move = (following > previous) | ((following == previous) & (best < main))
            if not np.any(move):
                break
            main[move] = best[move]
        canonical_main[start:end] = main
        context_snrs = spatial[rows[:, None], owner_channels[main]]
        fallback[start:end] = (spatial[rows, main] >= config["primary_snr"]) & (
            (context_snrs >= config["secondary_snr"]).sum(axis=1) >= config["min_secondary_channels"] + 1)
        wave[start:end] = windows[np.arange(end - start), :, main]
    return footprint, wave, canonical_main, owner_of[canonical_main], fallback


def associate_candidates(candidates, patches, footprint, waves, params):
    """Conservative grouping; distinct canonical local maxima never collapse.

    Unknown identity is retained. An unowned group can be routed to its observed
    patch only when the existing primary/secondary SNR criteria support it.
    This does not claim to resolve two neurons firing on the same main channel
    at an indistinguishable time, or events lost inside detector NMS.
    """
    samples, scores = candidates["samples"], candidates["scores"]
    n = len(samples)
    assigned = np.full(n, -1, np.int64)
    representatives, route, fallback_groups = [], [], 0
    overlaps = np.array([[len(set(a[0]) & set(b[0])) >= 2 for b in patches] for a in patches])
    context_patches = candidates.get("routing_patches", candidates["patches"])
    norms = np.linalg.norm(footprint, axis=1)
    normalized = footprint / np.maximum(norms[:, None], 1e-8)
    centered = waves - waves.mean(axis=1, keepdims=True)
    event = 0
    for main in np.unique(candidates["main_channels"]):
        ids = np.flatnonzero(candidates["main_channels"] == main)
        chronological = ids[np.argsort(samples[ids], kind="stable")]
        ordered_times = samples[chronological]
        priority = ids[np.lexsort((ids, -scores[ids], ~candidates["owned"][ids]))]
        for index in priority:
            if assigned[index] >= 0:
                continue
            first = np.searchsorted(ordered_times, samples[index] - params["association_jitter"], side="left")
            last = np.searchsorted(ordered_times, samples[index] + params["association_jitter"], side="right")
            neighbors = chronological[first:last]
            neighbors = neighbors[(assigned[neighbors] < 0) & overlaps[context_patches[index], context_patches[neighbors]]]
            members = [int(index)]
            for other in neighbors:
                if other == index:
                    continue
                cosine = float(normalized[index] @ normalized[other])
                ratio = max(norms[index], norms[other]) / max(min(norms[index], norms[other]), 1e-8)
                if cosine < params["association_cosine"] or ratio > params["association_amplitude_ratio"]:
                    continue
                shift = int(samples[other] - samples[index])
                a = centered[index, max(0, shift):min(25, 25 + shift)]
                b = centered[other, max(0, -shift):min(25, 25 - shift)]
                a, b = a - a.mean(), b - b.mean()
                similarity = float(a @ b / max(np.linalg.norm(a) * np.linalg.norm(b), 1e-8))
                if similarity >= params["association_wave_cosine"]:
                    members.append(int(other))
            members = np.asarray(members, np.int64)
            assigned[members] = event
            owned = members[candidates["owned"][members]]
            eligible = owned if len(owned) else members[candidates["fallback_eligible"][members]]
            if len(eligible):
                chosen = eligible[np.argmax(scores[eligible])]
                representatives.append(int(chosen))
                route.append(event)
                fallback_groups += not len(owned)
            event += 1
    representatives = np.asarray(representatives, np.int64)
    order = np.argsort(samples[representatives], kind="stable")
    representatives = representatives[order]
    selected = np.zeros(n, bool)
    selected[representatives] = True
    audit = dict(candidates=n, associated_groups=event, associated_duplicates=n - event,
                 retained_events=len(representatives), ownership_fallback_events=int(fallback_groups),
                 unsupported_unowned_groups=event - len(representatives),
                 jitter_samples=params["association_jitter"], different_canonical_main_channels_never_associated=True,
                 routing="Canonical local SNR maximum via owner contexts; cluster in its owner patch, including fallback detections")
    return representatives, assigned, selected, audit


def within_unit_keep(samples, scores, labels, radius=12):
    keep = np.zeros(len(samples), bool)
    for unit in np.unique(labels):
        ids = np.flatnonzero(labels == unit)
        accepted = set()
        for index in ids[np.argsort(-scores[ids], kind="stable")]:
            sample = int(samples[index])
            if not any(t in accepted for t in range(sample - radius, sample + radius + 1)):
                accepted.add(sample)
                keep[index] = True
    return keep


class StreamingTemplates:
    """At most cap x 72 x C waveforms; aggregate arrays scale with units, not N."""
    def __init__(self, cache, samples, scores, locations, params):
        self.cache, self.samples, self.scores = cache, samples, scores
        self.locations, self.params = locations, params
        self.peak_waveform_bytes = 0
        self.extractions = 0

    def summarize(self, ids):
        ids = np.asarray(ids, np.int64)
        ids = ids[np.argsort(self.samples[ids], kind="stable")]
        # Duplicate views should not increase template counts or sampling weight.
        keep = within_unit_keep(self.samples[ids], self.scores[ids], np.zeros(len(ids), int),
                                self.params["association_jitter"])
        unique_ids = ids[keep]
        selected = unique_ids
        cap = self.params["template_sample_cap"]
        if len(selected) > cap:
            selected = selected[np.linspace(0, len(selected) - 1, cap).astype(int)]
        waves = self.cache.windows(self.samples[selected], 36, 36, scaled=True)
        waves -= waves.mean(axis=1, keepdims=True)
        self.extractions += 1
        self.peak_waveform_bytes = max(self.peak_waveform_bytes, waves.nbytes)
        median = np.median(waves, axis=0)
        peak = 30 + np.argmax(np.max(np.abs(median[30:43]), axis=1))
        center = int(np.clip(peak - 36, -4, 4))
        template = median[6 + center:66 + center].copy()
        template -= template.mean(axis=0, keepdims=True)
        flat = template.ravel()
        norm2 = float(flat @ flat)
        values = waves[:, 6 + center:66 + center].copy()
        values -= values.mean(axis=1, keepdims=True)
        values = values.reshape(len(values), -1)
        dot = values @ flat
        energy = np.sum(values * values, axis=1)
        signal_energy = np.maximum(energy - values.shape[1], 0.25 * norm2)
        corrected = dot / np.maximum(np.sqrt(signal_energy * norm2), 1e-8)
        amplitude = dot / max(norm2, 1e-8)
        coherence = float(((corrected >= 0.9) & (amplitude >= 2 / 3) & (amplitude <= 1.5)).mean())
        spatial = np.square(template).sum(axis=0)
        # Remove the weak tail only for localization, not for template comparison.
        localization_weights = np.where(spatial >= spatial.max() * 0.1, spatial, 0)
        location = (localization_weights @ self.locations) / max(localization_weights.sum(), 1e-12)
        offset = int(np.unravel_index(np.abs(median).argmax(), median.shape)[0]) - 36
        return dict(ids=ids, unique_ids=unique_ids, template=template, norm=np.sqrt(norm2),
                    count=len(unique_ids), coherence=coherence, peak=float(np.abs(median).max()),
                    offset=offset, location=location, main_channel=int(np.argmax(spatial)))


def template_similarity(a, b):
    best = -1.0
    for shift in range(-3, 4):
        left = a[max(0, shift):min(60, 60 + shift)].ravel()
        right = b[max(0, -shift):min(60, 60 - shift)].ravel()
        cosine = float(left @ right / max(np.linalg.norm(left) * np.linalg.norm(right), 1e-12))
        best = max(best, cosine)
    return best


def refractory_fraction(samples, scores, fs, params):
    if len(samples) < 2:
        return 0.0
    keep = within_unit_keep(samples, scores, np.zeros(len(samples), int), params["association_jitter"])
    ordered = np.sort(samples[keep])
    if len(ordered) < 2:
        return 0.0
    return float(np.mean(np.diff(ordered) < fs * params["merge_refractory_ms"] / 1000))


def merge_local_units(cache, samples, scores, labels, locations, unit_groups, params):
    """Greedy pair merging with a newly measured template after EACH merge.

    No target count, GT, noise-unit removal, connected-component merging, or
    independent-patch embedding concatenation is used.
    """
    store = StreamingTemplates(cache, samples, scores, locations, params)
    active = {int(unit): store.summarize(np.flatnonzero(labels == unit)) for unit in np.unique(labels)}
    parents = {unit: unit for unit in active}
    versions = {unit: 0 for unit in active}
    events = []
    heap = []
    rejected_refractory = 0

    def reliable(s):
        return (s["count"] >= params["merge_min_events"] and s["peak"] >= 2.5 and
                abs(s["offset"]) <= 8 and s["coherence"] >= params["merge_min_coherence"] and s["norm"] > 1e-8)

    def enqueue(a, b):
        if a > b:
            a, b = b, a
        aa, bb = active[a], active[b]
        if unit_groups[a] != unit_groups[b] or not reliable(aa) or not reliable(bb):
            return
        distance = float(np.linalg.norm(aa["location"] - bb["location"]))
        ratio = max(aa["norm"], bb["norm"]) / min(aa["norm"], bb["norm"])
        if distance > params["merge_distance_um"] or ratio > params["merge_amplitude_ratio"]:
            return
        cosine = template_similarity(aa["template"], bb["template"])
        if cosine >= params["merge_cosine"]:
            cost = 1 - cosine + 0.25 * abs(np.log(ratio))
            heapq.heappush(heap, (cost, a, b, versions[a], versions[b], cosine, ratio, distance))

    units = sorted(active)
    for i, a in enumerate(units):
        for b in units[i + 1:]:
            enqueue(a, b)
    while heap:
        cost, a, b, va, vb, cosine, ratio, distance = heapq.heappop(heap)
        if a not in active or b not in active or versions[a] != va or versions[b] != vb:
            continue
        aa, bb = active[a], active[b]
        ids = np.concatenate((aa["ids"], bb["ids"]))
        fa = refractory_fraction(samples[aa["ids"]], scores[aa["ids"]], cache.fs, params)
        fb = refractory_fraction(samples[bb["ids"]], scores[bb["ids"]], cache.fs, params)
        combined = refractory_fraction(samples[ids], scores[ids], cache.fs, params)
        parent = (fa * aa["count"] + fb * bb["count"]) / (aa["count"] + bb["count"])
        if combined > params["merge_max_violations"] or combined > parent + params["merge_max_violation_increase"]:
            rejected_refractory += 1
            continue
        proposed = store.summarize(ids)
        # A pair must remain compatible with the recomputed union template.
        if not reliable(proposed) or min(template_similarity(proposed["template"], s["template"])
                                        for s in (aa, bb)) < params["merge_cosine"]:
            continue
        events.append(dict(survivor=a, absorbed=b, cosine=cosine, amplitude_ratio=ratio,
                           distance_um=distance, refractory_before=parent, refractory_after=combined,
                           count_a=aa["count"], count_b=bb["count"]))
        active[a] = proposed
        del active[b]
        versions[a] += 1
        parents[b] = a
        for other in sorted(active):
            if other != a:
                enqueue(a, other)
    def root(unit):
        while parents[unit] != unit:
            unit = parents[unit]
        return unit
    output = np.asarray([root(int(unit)) for unit in labels], np.int64)
    audit = dict(initial_units=len(units), final_units=len(active), merges=events,
                 rejected_by_refractory=rejected_refractory, target_units=None,
                 template_extractions=store.extractions, peak_waveform_buffer_bytes=store.peak_waveform_bytes,
                 avoided_dense_waveform_bytes=len(samples) * 72 * cache.channels * 4,
                 template_sample_cap=params["template_sample_cap"], noise_unit_filter=False,
                 final_main_channels={int(unit): int(s["main_channel"]) for unit, s in active.items()})
    return output, audit


def patch_partition_keys(recording, patches):
    group = recording.get_property("group")
    contacts = recording.get_property("contact_vector")
    keys = []
    for channels, _ in patches:
        channel = channels[0]
        key = [0 if group is None else str(group[channel])]
        if contacts is not None:
            for name in ("probe_index", "shank_ids"):
                if name in contacts.dtype.names:
                    key.append(str(contacts[name][channel]))
        keys.append(tuple(key))
    return keys


def sort_optimized(recording, work_folder, *, model_path=MODEL_PATH, device="cuda", params=None, legacy=False):
    """Return (BaseSorting, audit, per-segment event arrays); no GT input.

    legacy=True is an equivalence ablation: cache/model reuse but original
    ownership, local clustering, and cross-patch temporal NMS.
    """
    params = {**PARAMETERS, **(params or {})}
    if not np.isclose(recording.get_sampling_frequency(), 30000, rtol=0, atol=1):
        raise ValueError("This experiment preserves the checked-out model's 30 kHz contract")
    if params["components"] < 2:
        raise ValueError("Fixed local K must be at least 2")
    work_folder = Path(work_folder)
    work_folder.mkdir(parents=True, exist_ok=True)
    config, model_info = resolve_model(model_path=model_path)
    locations, patches = local_neighborhoods(recording, mode=params["neighborhood_mode"])
    partitions = patch_partition_keys(recording, patches)
    device = torch.device(device)
    old_threads = torch.get_num_threads()
    results, segment_audits, output_main_channels = [], [], {}
    next_unit = 0
    cuda_devices = [] if device.type != "cuda" else [device.index or 0]
    try:
        torch.set_num_threads(min(params["cpu_threads"], old_threads))
        with torch.random.fork_rng(devices=cuda_devices):
            torch.manual_seed(params["seed"])
            context = InferenceContext(config, device, params)
            for segment in range(recording.get_num_segments()):
                stage = time.perf_counter()
                cache = PreprocessingCache(recording, segment, config, params["profile"],
                                           work_folder / f"cache_segment{segment}", params["cache_memory_mb"])
                audit = dict(segment=segment, cache_mode="memory" if cache.memory else "per_channel_disk",
                             preprocessing_seconds=time.perf_counter() - stage,
                             filter_channel_passes=cache.filter_channel_passes, patches=[])
                try:
                    stage = time.perf_counter()
                    pieces = []
                    for patch, (channels, owners) in enumerate(patches):
                        part, det_audit = detect_patch(context, cache, locations[channels], channels, owners, patch, segment)
                        pieces.append(part)
                        audit["patches"].append(det_audit)
                        if patch % 5 == 0 or patch == len(patches) - 1:
                            print(f"Detection {patch + 1}/{len(patches)}: {len(part['samples'])} candidates", flush=True)
                    candidates = {key: np.concatenate([p[key] for p in pieces]) for key in pieces[0]}
                    audit["detection_seconds"] = time.perf_counter() - stage
                    stage = time.perf_counter()
                    if legacy:
                        representative_ids = np.flatnonzero(candidates["owned"])
                        event_ids = np.arange(len(candidates["samples"]), dtype=np.int64)
                        selected = candidates["owned"].copy()
                        audit["association"] = {"legacy_ownership": True, "retained_events": len(representative_ids)}
                    else:
                        footprint, signatures, canonical_main, routing_patches, fallback = candidate_signatures(cache, candidates, patches, config)
                        candidates["detector_main_channels"] = candidates["main_channels"].copy()
                        candidates["detector_owned"] = candidates["owned"].copy()
                        candidates["main_channels"] = canonical_main
                        candidates["routing_patches"] = routing_patches
                        candidates["owned"] = candidates["patches"] == routing_patches
                        candidates["fallback_eligible"] = fallback
                        representative_ids, event_ids, selected, audit["association"] = associate_candidates(
                            candidates, patches, footprint, signatures, params)
                        del footprint, signatures
                    audit["association_seconds"] = time.perf_counter() - stage
                    samples = candidates["samples"][representative_ids]
                    scores = candidates["scores"][representative_ids]
                    patch_ids = candidates.get("routing_patches", candidates["patches"])[representative_ids]
                    labels = np.full(len(samples), -1, np.int64)
                    unit_groups = {}
                    stage = time.perf_counter()
                    for patch, (channels, _) in enumerate(patches):
                        ids = np.flatnonzero(patch_ids == patch)
                        ids = ids[np.argsort(samples[ids], kind="stable")]
                        local_labels, cluster_audit = cluster_patch(context, cache, channels, samples[ids], scores[ids])
                        labels[ids] = local_labels.astype(np.int64) + next_unit
                        for label in np.unique(labels[ids]):
                            unit_groups[int(label)] = partitions[patch]
                        for unit, channel in cluster_audit.get("main_channel_indices", {}).items():
                            output_main_channels[next_unit + int(unit)] = channel
                        next_unit += params["components"]
                        audit["patches"][patch]["clustering"] = cluster_audit
                        if patch % 5 == 0 or patch == len(patches) - 1:
                            print(f"Clustering {patch + 1}/{len(patches)}: {len(ids)} events, K={params['components']}", flush=True)
                    audit["embedding_clustering_seconds"] = time.perf_counter() - stage
                    local_labels = labels.copy()
                    stage = time.perf_counter()
                    if legacy:
                        keep = deduplicate_events(samples, scores, patch_ids, patches, config["refractory_samples"])
                        audit["merge"] = {"legacy_temporal_nms": True}
                    else:
                        with threadpool_limits(limits=params["cpu_threads"]):
                            labels, audit["merge"] = merge_local_units(cache, samples, scores, labels, locations, unit_groups, params)
                        output_main_channels.update(audit["merge"]["final_main_channels"])
                        keep = within_unit_keep(samples, scores, labels, config["refractory_samples"])
                    audit["merging_dedup_seconds"] = time.perf_counter() - stage
                    audit["peak_window_bytes"] = cache.peak_window_bytes
                    audit["before_final_dedup"] = len(samples)
                    audit["output_events"] = int(keep.sum())
                    order = np.argsort(samples, kind="stable")
                    results.append(dict(samples=samples[order], scores=scores[order], labels=labels[order],
                                        local_labels=local_labels[order], patches=patch_ids[order], keep=keep[order],
                                        representative_candidate_ids=representative_ids[order],
                                        candidate_samples=candidates["samples"], candidate_scores=candidates["scores"],
                                        candidate_patches=candidates["patches"], candidate_main_channels=candidates["main_channels"],
                                        candidate_detector_main_channels=candidates.get("detector_main_channels", candidates["main_channels"]),
                                        candidate_routing_patches=candidates.get("routing_patches", candidates["patches"]),
                                        candidate_owned=candidates["owned"], candidate_event_ids=event_ids,
                                        candidate_fallback_eligible=candidates["fallback_eligible"],
                                        candidate_selected=selected))
                    segment_audits.append(audit)
                finally:
                    cache.close()
            del context
    finally:
        torch.set_num_threads(old_threads)
    all_units = np.unique(np.concatenate([r["labels"][r["keep"]] for r in results]))
    segments = [si.NumpySorting.from_unit_dict(
        {int(u): r["samples"][(r["labels"] == u) & r["keep"]] for u in all_units},
        sampling_frequency=recording.get_sampling_frequency()) for r in results]
    sorting = segments[0] if len(segments) == 1 else si.append_sortings(segments)
    channel_ids = np.asarray(recording.channel_ids)
    sorting.set_property("main_channel_id", channel_ids[[output_main_channels[int(unit)] for unit in sorting.unit_ids]])
    sorting.annotate(ground_truth_used=False, experimental_multichannel=True, fixed_local_components=params["components"])
    return sorting, dict(parameters=params, model=model_info, config=config, segments=segment_audits,
                         channel_ids=channel_ids, locations=locations, sampling_frequency=recording.get_sampling_frequency(),
                         neighborhoods=[dict(channels=c, owners=o) for c, o in patches],
                         source=str(SOURCE), legacy_equivalence_mode=legacy, ground_truth_used=False), results


def evaluate(gt, sorting):
    from spikeinterface.comparison import compare_sorter_to_ground_truth
    comparison = compare_sorter_to_ground_truth(gt, sorting, exhaustive_gt=True, delta_time=0.4)
    agreement = comparison.agreement_scores.to_numpy()
    rows, columns = linear_sum_assignment(-agreement)
    tp = int(comparison.match_event_count.to_numpy()[rows, columns].sum())
    n_gt, n_out = len(gt.to_spike_vector()), len(sorting.to_spike_vector())
    accuracy = np.zeros(gt.get_num_units())
    accuracy[rows] = agreement[rows, columns]
    metrics = dict(units=sorting.get_num_units(), spikes=n_out, gt_units=gt.get_num_units(),
                   gt_spikes=n_gt, matched_tp=tp, precision=tp / max(n_out, 1), recall=tp / max(n_gt, 1),
                   f1=2 * tp / max(n_gt + n_out, 1), mean_jaccard=float(accuracy.mean()),
                   well_detected=int((accuracy >= 0.8).sum()), per_gt_jaccard=accuracy,
                   categories={k: int(v) for k, v in comparison.count_units_categories().items()},
                   matching_tolerance_ms=0.4, matching="Hungarian maximizing Jaccard; all output spikes in denominator")
    return metrics, agreement


def sorting_digest(sorting):
    digest = hashlib.sha256(sorting.to_spike_vector().tobytes())
    digest.update(np.asarray(sorting.unit_ids).tobytes())
    return digest.hexdigest()


def warmup(recording, model_path, device):
    config, _ = resolve_model(model_path=model_path)
    torch.set_num_threads(PARAMETERS["cpu_threads"])
    torch.manual_seed(0)
    model = load_detector(config, torch.device(device))
    coords = np.asarray(recording.get_channel_locations()[:4], np.float32)
    rng = np.random.default_rng(20261204)
    signal = rng.normal(size=(8 * 2500, 4)).astype(np.float32)
    pipeline.infer_candidates(model, signal, coords - coords.mean(axis=0), config, torch.device(device), 8)
    del model
    model = load_huidurep(config, torch.device(device))
    inputs = torch.from_numpy(rng.normal(size=(128, 90, 11)).astype(np.float32))
    pipeline.embeddings(model, inputs, torch.device(device), 128)
    del model, inputs, signal
    synchronize(device)
    gc.collect()
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()


def run_worker(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    dataset = ROOT / "gmm_benchmark" / args.case / "dataset"
    recording = si.load(dataset / "recording")
    if recording.get_num_channels() != 32 or recording.get_num_segments() != 1:
        raise ValueError("Benchmark worker expects the existing 32-channel single-segment recordings")
    if args.seconds is not None:
        recording = recording.frame_slice(start_frame=0, end_frame=int(args.seconds * recording.get_sampling_frequency()))
    manifest_before = source_manifest()
    print(f"WORKER {args.case} {args.mode}; channels=32, duration={recording.get_total_duration():.3f}s, K=22", flush=True)
    warmup(recording, args.model_path, args.device)
    synchronize(args.device)
    if torch.device(args.device).type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    audit, events = {}, []
    with MemoryMonitor() as memory:
        started = time.perf_counter()
        if args.mode == "baseline":
            sorting = vanillasort.sort(
                recording, model_path=args.model_path, device=args.device,
                components=PARAMETERS["components"], seed=PARAMETERS["seed"],
                profile=PARAMETERS["profile"], detector_batch=PARAMETERS["detector_batch"],
                embedding_batch=PARAMETERS["embedding_batch"],
                neighborhood_mode=PARAMETERS["neighborhood_mode"], verbose=True)
        else:
            sorting, audit, events = sort_optimized(recording, output, model_path=args.model_path,
                                                    device=args.device, legacy=args.mode == "cached")
        synchronize(args.device)
        elapsed = time.perf_counter() - started
    measured = dict(seconds=elapsed, peak_rss_bytes=memory.peak,
                    initial_rss_bytes=memory.initial, additional_peak_rss_bytes=memory.peak - memory.initial,
                    gpu_peak_allocated_bytes=int(torch.cuda.max_memory_allocated()) if torch.device(args.device).type == "cuda" else 0,
                    gpu_peak_reserved_bytes=int(torch.cuda.max_memory_reserved()) if torch.device(args.device).type == "cuda" else 0)
    # Export and GT evaluation are deliberately outside the measured interval.
    saved = sorting.save(folder=output / "sorting")
    reloaded = si.load(output / "sorting")
    if sorting_digest(reloaded) != sorting_digest(sorting):
        raise AssertionError("Saved sorting changed when reloaded")
    for segment, arrays in enumerate(events):
        np.savez_compressed(output / f"events_segment{segment}.npz", **arrays)
    gt = si.load(dataset / "ground_truth")
    if args.seconds is not None:
        gt = gt.frame_slice(start_frame=0, end_frame=int(args.seconds * recording.get_sampling_frequency()))
    metrics, agreement = evaluate(gt, sorting)
    np.save(output / "agreement.npy", agreement)
    manifest_after = source_manifest()
    if manifest_before != manifest_after:
        raise AssertionError("A source file changed during the experiment")
    result = dict(case=args.case, mode=args.mode, duration_seconds=recording.get_total_duration(),
                  parameters=PARAMETERS, measurements=measured, accuracy=metrics, audit=audit,
                  output_digest=sorting_digest(sorting), source_unchanged=True, export_roundtrip_equal=True,
                  script_sha256=digest_file(__file__), source_sha256=manifest_after,
                  environment=dict(python=sys.version, platform=platform.platform(),
                                   package_paths=dict(spikeinterface=si.__file__, vanillasort=vanillasort.__file__),
                                   versions={p: importlib.metadata.version(p) for p in ("torch", "numpy", "scipy", "scikit-learn", "spikeinterface")},
                                   device=str(args.device), gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None),
                  timing_scope="Sorting API only after explicit kernel warmup; includes model load, filtering/cache I/O, detection, features, GMM and merging; excludes imports, warmup, export and GT evaluation")
    write_json(output / "result.json", result)
    print(f"RESULT {args.case} {args.mode}: {elapsed:.3f}s, F1={metrics['f1']:.6f}, units={metrics['units']}, RSS={memory.peak / 2**30:.3f} GiB", flush=True)


def selfcheck(output=None):
    """Three compact checks for the changed decisions, not a new test suite."""
    from vanillasort.postprocessing import _characteristics, _coherence
    from vanillasort.checkpoints import load_config
    checks = {}
    params = dict(PARAMETERS)
    patches = [(np.array([0, 1, 2, 3]), np.array([0])),
               (np.array([0, 1, 2, 4]), np.array([4]))]
    candidates = dict(samples=np.array([100, 101, 100, 300, 400]),
                      scores=np.array([0.8, 0.9, 0.85, 0.7, 0.7]),
                      main_channels=np.array([0, 0, 4, 0, 0]),
                      patches=np.array([0, 1, 1, 1, 1]),
                      owned=np.array([True, False, True, False, False]),
                      fallback_eligible=np.array([True, True, True, True, False]))
    t = np.arange(-12, 13)
    waves = np.array([-np.exp(-((t + shift) / 3)**2) for shift in (0, 1, 0, 0, 0)], np.float32)
    footprints = np.array([[8, 5, 1, 0, 0], [8, 5, 1, 0, 0], [0, 1, 1, 0, 8],
                           [8, 5, 1, 0, 0], [8, 5, 1, 0, 0]], np.float32)
    representatives, groups, selected, audit = associate_candidates(candidates, patches, footprints, waves, params)
    assert groups[0] == groups[1] and groups[0] != groups[2]
    assert set(representatives) == {0, 2, 3} and audit["ownership_fallback_events"] == 1
    checks["duplicate_association_sync_preservation_and_ownership_fallback"] = True

    rng = np.random.default_rng(17)
    raw = rng.normal(0, 1, (32_000, 8)).astype(np.float32)
    ta = np.arange(200, 30_200, 150)
    tb = ta + 60
    tb[3] = ta[3]  # One simultaneous event from a spatially different neuron.
    pulse_t = np.arange(-36, 36)
    pulse = -np.exp(-(pulse_t / 3)**2) + 0.3 * np.exp(-((pulse_t - 7) / 4)**2)
    for times, spatial in ((ta, np.array([9, 6, 2, 0, 0, 0, 0, 0])),
                           (tb, np.array([0, 0, 0, 0, 0, 2, 6, 9]))):
        for sample in times:
            raw[sample - 36:sample + 36] += (pulse[:, None] * spatial).astype(np.float32)
    samples = np.concatenate((ta, tb))
    labels = np.concatenate((np.arange(len(ta)) % 2, np.full(len(tb), 2)))
    scores = np.full(len(samples), 0.9)
    order = np.argsort(samples, kind="stable")
    samples, labels, scores = samples[order], labels[order], scores[order]
    locations = np.column_stack((np.zeros(8), np.arange(8) * 20)).astype(np.float32)

    class ArrayCache:
        fs, channels, frames = 30000.0, 8, len(raw)
        def windows(self, sample_indices, before, after, channels=None, kind="physical", scaled=False):
            channels = np.arange(8) if channels is None else channels
            indices = np.asarray(sample_indices)[:, None] + np.arange(-before, after)
            return raw[indices][:, :, channels].copy()

    cache = ArrayCache()
    store = StreamingTemplates(cache, samples, scores, locations, params)
    streamed = [store.summarize(np.flatnonzero(labels == u)) for u in range(3)]
    dense = cache.windows(samples, 36, 36)
    dense -= dense.mean(axis=1, keepdims=True)
    data = dict(samples=samples, labels=labels, scores=scores, waves=dense)
    templates, counts, centers, indices, units, peaks, offsets, similarity, logratio = _characteristics(data)
    coherence = _coherence(data, templates, centers, indices, np.ones(3, bool), {"rank_quality": "coherence"})
    for u, summary in enumerate(streamed):
        np.testing.assert_allclose(summary["template"], templates[u], rtol=0, atol=1e-6)
        assert summary["count"] == counts[u]
        np.testing.assert_allclose(summary["coherence"], coherence[u], rtol=0, atol=1e-6)
    merged, merge_audit = merge_local_units(cache, samples, scores, labels, locations, {0: (0,), 1: (0,), 2: (0,)}, params)
    assert len(np.unique(merged)) == 2, merge_audit
    assert len(np.unique(merged[labels < 2])) == 1
    assert merged[labels == 2][0] != merged[labels == 0][0]
    keep = within_unit_keep(samples, scores, merged)
    assert keep[samples == ta[3]].sum() == 2
    capped = StreamingTemplates(cache, samples, scores, locations, {**params, "template_sample_cap": 20})
    capped.summarize(np.flatnonzero(labels == 2))
    assert capped.peak_waveform_bytes <= 20 * 72 * 8 * 4
    checks["streamed_templates_equal_dense_and_merge_preserves_distinct_sync_units"] = True

    # Exact whole-channel preprocessing equivalence, including disk-backed reads.
    recording = si.NumpyRecording([raw[:10_000]], sampling_frequency=30_000)
    recording.set_dummy_probe_from_locations(locations)
    config = load_config()
    _, routing_patches = local_neighborhoods(recording)
    partial = next(i for i, (channels, _) in enumerate(routing_patches) if 1 in channels and 0 not in channels)
    route_probe = dict(samples=np.array([ta[0], ta[0] + 1, tb[0]]),
                       main_channels=np.array([0, 1, 6]), patches=np.array([0, partial, len(routing_patches) - 1]))
    _, _, canonical_main, routed_to, _ = candidate_signatures(cache, route_probe, routing_patches, config)
    np.testing.assert_array_equal(canonical_main, [0, 0, 7])
    assert routed_to[0] == routed_to[1] and routed_to[0] != routed_to[2]
    checks["partial_patch_flanks_route_to_common_owner_distinct_peaks_remain_distinct"] = True
    temporary_parent = ROOT / ("selfcheck_cache_" + str(os.getpid()))
    cache = PreprocessingCache(recording, 0, config, "d1", temporary_parent, memory_mb=0)
    try:
        for channels in (np.array([0, 1, 2, 3]), np.array([2, 4, 5, 7])):
            physical = pipeline.filtered_signal(raw[:10_000, channels], 30_000, config["profiles"]["d1"]["filter"])
            detector, _ = pipeline.normalize(physical)
            canonical, _ = pipeline.normalize(pipeline.filtered_signal(raw[:10_000, channels], 30_000, config["profiles"]["canonical"]["filter"]))
            np.testing.assert_array_equal(cache.read("physical", channels), physical)
            np.testing.assert_array_equal(cache.read("detector", channels), detector)
            np.testing.assert_array_equal(cache.read("canonical", channels), canonical)
    finally:
        cache.close()
    assert not temporary_parent.exists()
    checks["channel_cache_exact_and_cleanup_bounded"] = True
    result = dict(passed=True, checks=checks, parameters=params, script_sha256=digest_file(__file__))
    if output is not None:
        write_json(output, result)
    print(json.dumps(result, indent=2), flush=True)
    return result


def dataset_manifest(cases):
    manifest = {}
    for case in cases:
        dataset = ROOT / "gmm_benchmark" / case / "dataset"
        if not dataset.is_dir():
            raise FileNotFoundError(dataset)
        manifest[case] = {str(p): digest_file(p) for p in sorted(dataset.rglob("*")) if p.is_file()}
    return manifest


def write_report(folder):
    import csv
    folder = Path(folder)
    results = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*/result.json"))]
    comparisons = []
    for case in sorted({r["case"] for r in results}):
        case_results = [r for r in results if r["case"] == case]
        baseline = next((r for r in case_results if r["mode"] == "baseline"), None)
        cached = next((r for r in case_results if r["mode"] == "cached"), None)
        improved = next((r for r in case_results if r["mode"] == "optimized"), None)
        comparison = dict(case=case)
        if baseline and cached:
            comparison["cache_only_exact_output_match"] = baseline["output_digest"] == cached["output_digest"]
            comparison["cache_only_f1_delta"] = cached["accuracy"]["f1"] - baseline["accuracy"]["f1"]
        if baseline and improved:
            comparison.update(f1_delta=improved["accuracy"]["f1"] - baseline["accuracy"]["f1"],
                              recall_delta=improved["accuracy"]["recall"] - baseline["accuracy"]["recall"],
                              speed_ratio=baseline["measurements"]["seconds"] / improved["measurements"]["seconds"])
        comparisons.append(comparison)
    write_json(folder / "summary.json", dict(parameters=PARAMETERS, results=results, comparisons=comparisons,
                                              interpretation="Single full-recording run per case/mode unless repeated folders are present. No GT tuning; all units/events included."))
    rows = []
    for result in results:
        a, m = result["accuracy"], result["measurements"]
        rows.append(dict(case=result["case"], mode=result["mode"], units=a["units"], spikes=a["spikes"],
                         precision=a["precision"], recall=a["recall"], f1=a["f1"], mean_jaccard=a["mean_jaccard"],
                         well_detected=a["well_detected"], seconds=m["seconds"], peak_rss_gib=m["peak_rss_bytes"] / 2**30,
                         peak_gpu_allocated_gib=m["gpu_peak_allocated_bytes"] / 2**30))
    if rows:
        with (folder / "comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    lines = ["VanillaSort 多通道优化 1–4：既有 32 通道数据对照", "",
             "数据：gmm_benchmark/32s1、32s2；32 channels、60 s、30 kHz。未重新生成数据。",
             "局部 GMM K=22，模型/阈值/批大小/随机种子保持一致；没有自动选 K，也不指定全局 unit 数。",
             "baseline：未经修改的本机 VanillaSort API；cached：仅模型/逐通道缓存复用；optimized：完整 1–4。",
             "优化版不删除未合并的低质量簇；可靠性条件只用于是否合并。",
             "无 owner 的候选组只有满足原 primary/secondary SNR 条件才允许回退。",
             "GT 只用于排序结束后的评价，不用于参数选择、事件关联、合并或停止条件。", "",
             "case mode units precision recall F1 Jaccard well_detected seconds peak_RSS_GiB peak_GPU_GiB"]
    for row in rows:
        lines.append(f"{row['case']} {row['mode']} {row['units']} {row['precision']:.4f} {row['recall']:.4f} {row['f1']:.4f} {row['mean_jaccard']:.4f} {row['well_detected']} {row['seconds']:.3f} {row['peak_rss_gib']:.3f} {row['peak_gpu_allocated_gib']:.3f}")
    lines += ["", "计时：显式预热后，包含模型加载、预处理/缓存 I/O、检测、embedding、GMM、合并及去重。",
              "不包含导入、预热、保存和 GT 评价。不同模式按独立进程串行运行，第二组调换执行顺序。",
              "RSS 为排序期间每 20 ms 采样的进程峰值；显存为 PyTorch peak allocated。",
              "主精度：±0.4 ms，按 Jaccard 做 Hungarian 一对一匹配，全部输出 spikes 计入 precision 分母。",
              "每模式/数据集单次完整测量，速度比不代表稳定多次统计或跨机器性能。", "",
              "局限：仍保留 detector 内部 NMS，无法恢复早期漏检；同主通道近同步事件仍可能难以区分。",
              "固定局部 K=22 仍可能产生碎片；此实验不实现第 5 项自动 K，也不处理漂移跟踪。",
              "合并阈值在正式比较前固定；这两组数据仅代表既有静态合成场景。",
              "工程开发使用了 32s1 的前 10 秒：初版回退按局部主通道分组导致重复视图过多，随后修正为共同 owner 上下文路由。",
              "初版和修正版 smoke 的结果均保存在同级 multichannel_smoke_20261204_* 目录；正式测试前没有修改数值阈值。",
              "32s1 因此不是完全未见的盲测数据；32s2 未参与本次实现调试。", "",
              json.dumps(comparisons, ensure_ascii=False, indent=2)]
    (folder / "REPORT_ZH.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)


def benchmark(args):
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    cases = args.cases.split(",")
    if any(case not in ("32s1", "32s2") for case in cases):
        raise ValueError("Use existing cases 32s1,32s2")
    selfcheck(output / "selfcheck.json")
    manifest = dict(script_sha256=digest_file(__file__), source_sha256=source_manifest(),
                    datasets=dataset_manifest(cases), parameters=PARAMETERS,
                    model_path=str(args.model_path), cases=cases,
                    protocol="Frozen before full-data runs; no GT calibration; fixed local K=22; separate serial worker processes; explicit warmup; original API baseline")
    write_json(output / "manifest_before.json", manifest)
    for index, case in enumerate(cases):
        modes = ["baseline", "cached", "optimized"] if index == 0 else ["optimized", "cached", "baseline"]
        for mode in modes:
            destination = output / f"{case}_{mode}"
            command = [sys.executable, "-B", str(Path(__file__).resolve()), "worker", "--case", case,
                       "--mode", mode, "--output", str(destination), "--model-path", str(args.model_path),
                       "--device", args.device]
            print(f"START {case} {mode}; log={output / (case + '_' + mode + '.log')}", flush=True)
            with (output / f"{case}_{mode}.log").open("w", encoding="utf-8", buffering=1) as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True,
                               creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
            result = json.loads((destination / "result.json").read_text())
            print(f"DONE {case} {mode}: {result['measurements']['seconds']:.2f}s F1={result['accuracy']['f1']:.4f}", flush=True)
            write_report(output)
    after = dict(source_sha256=source_manifest(), datasets=dataset_manifest(cases))
    unchanged = after["source_sha256"] == manifest["source_sha256"] and after["datasets"] == manifest["datasets"]
    write_json(output / "integrity_after.json", dict(unchanged=unchanged, **after))
    if not unchanged:
        raise AssertionError("Source or original datasets changed")
    write_report(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    check = sub.add_parser("selfcheck")
    check.add_argument("--output", type=Path)
    bench = sub.add_parser("benchmark")
    bench.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    bench.add_argument("--cases", default="32s1,32s2")
    bench.add_argument("--model-path", type=Path, default=MODEL_PATH)
    bench.add_argument("--device", default="cuda")
    worker = sub.add_parser("worker")
    worker.add_argument("--case", choices=("32s1", "32s2"), required=True)
    worker.add_argument("--mode", choices=("baseline", "cached", "optimized"), required=True)
    worker.add_argument("--output", type=Path, required=True)
    worker.add_argument("--model-path", type=Path, default=MODEL_PATH)
    worker.add_argument("--device", default="cuda")
    worker.add_argument("--seconds", type=float, help="Optional smoke prefix, never used for the main benchmark")
    report = sub.add_parser("report")
    report.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.action == "selfcheck":
        selfcheck(args.output)
    elif args.action == "benchmark":
        benchmark(args)
    elif args.action == "worker":
        run_worker(args)
    elif args.action == "report":
        write_report(args.output)


if __name__ == "__main__":
    main()
