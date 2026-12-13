"""VanillaSort with configurable detector batch, precision and spatial coverage.

sort_recording(recording, work_folder) returns the same sorting, audit and
event-array interface as the drift release. The default keeps FP32 inference.
Set VANILLASORT_EXPERIMENT_ROOT when moving this file outside the experiment.
"""

import argparse
import hashlib
import inspect
import json
import os
import sys
import tempfile
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch
from joblib.externals.loky import ProcessPoolExecutor
from joblib.externals.loky.process_executor import BrokenProcessPool
from numba import njit
from threadpoolctl import threadpool_limits

ROOT = Path(os.environ.get("VANILLASORT_EXPERIMENT_ROOT", Path(__file__).resolve().parent.parent)).resolve()
from vanillasort.engine._legacy import vanillasort_drift_fixed as previous
from vanillasort.engine._legacy.vanillasort_drift_fixed import v

b = v.b


@contextmanager
def detector_precision(mode, device):
    """Keep changes in precision confined to neural detection."""
    if mode in ("fp16", "bf16", "bf16-head32"):
        dtype = torch.float16 if mode == "fp16" else torch.bfloat16
        with torch.autocast(device.type, dtype=dtype, cache_enabled=False):
            yield
    elif mode == "tf32":
        old = torch.get_float32_matmul_precision()
        try:
            torch.set_float32_matmul_precision("high")
            yield
        finally:
            torch.set_float32_matmul_precision(old)
    else:
        yield


class FloatPredictionHead(torch.nn.Module):
    """Keep the original trained scalar prediction head in FP32 under BF16 autocast."""

    def __init__(self, head):
        super().__init__()
        self.head = head

    def forward(self, features):
        with torch.autocast(features.device.type, enabled=False):
            return self.head(features.float())


class ProbabilityCache:
    """Content-addressed, atomic FP32 probability files, upstream of any cutoff or GMM."""

    header = b"VSPROB1\n"
    prefix_size = len(header) + 32 + 32

    def __init__(self, folder, context, model_info, precision):
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        dev = context.device
        props = torch.cuda.get_device_properties(dev) if dev.type == "cuda" else None
        model_type = type(context.detector.fn)
        self.identity = {
            "network_source": b.digest_file(inspect.getfile(model_type)),
            "weights": model_info["sha256"]["detector_checkpoint"],
            "architecture": context.config["detector_architecture"],
            "chunk": context.config["chunk_len"],
            "torch_version": torch.__version__,
            "cuda_version": torch.version.cuda,
            "cudnn_version": torch.backends.cudnn.version(),
            "device": str(dev),
            "gpu": getattr(props, "name", None),
            "gpu_uuid": str(getattr(props, "uuid", None)),
            "precision": precision,
            "matmul_precision": torch.get_float32_matmul_precision(),
            "tf32_conv": torch.backends.cudnn.allow_tf32,
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "deterministic": torch.are_deterministic_algorithms_enabled(),
            "float_dtype": str(torch.get_default_dtype()),
            "threads": torch.get_num_threads(),
            "cublas_workspace": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "float16_reduced_precision": str(
                torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction
            ),
        }
        self.hits = self.misses = self.invalid = 0
        if precision in ("bf16", "bf16-head32"):
            self.identity["bf16_reduced_precision"] = str(
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
            )
        if precision == "bf16-head32":
            self.identity["head_source"] = hashlib.sha256(
                inspect.getsource(FloatPredictionHead).encode()
            ).hexdigest()

    def key(self, signal, coords, batch):
        h = hashlib.sha256(json.dumps({**self.identity, "effective_batch": batch}, sort_keys=True).encode())
        for array in (signal, coords):
            arr = np.ascontiguousarray(array)
            h.update(str((arr.shape, arr.dtype.str)).encode("ascii"))
            h.update(memoryview(arr))
        return h.digest()

    @contextmanager
    def read(self, key, frames):
        path = self.folder / (key.hex() + ".prob")
        mapped = None
        try:
            try:
                with path.open("rb") as stream:
                    prefix = stream.read(self.prefix_size)
                    size = os.fstat(stream.fileno()).st_size
                    if (
                        size != self.prefix_size + frames * 4
                        or prefix[: len(self.header) + 32] != self.header + key
                    ):
                        raise ValueError("incomplete or mismatched probability cache entry")
                    mapped = np.memmap(
                        stream, dtype="<f4", mode="r", offset=self.prefix_size, shape=(frames,)
                    )
                    if hashlib.sha256(memoryview(mapped)).digest() != prefix[-32:]:
                        raise ValueError("probability checksum mismatch")
            except FileNotFoundError:
                pass
            except (ValueError, EOFError):
                if mapped is not None:
                    mapped._mmap.close()
                    mapped = None
                self.invalid += 1
            if mapped is None:
                self.misses += 1
            else:
                self.hits += 1
            yield mapped
        finally:
            if mapped is not None:
                mapped._mmap.close()

    @contextmanager
    def writer(self, key, frames, cacheable):
        # Writers own only their temporary file. Readers see a complete old or
        # new entry, including when a run fails or two processes share a cache.
        with tempfile.NamedTemporaryFile(dir=self.folder, prefix=".partial_", delete=False) as handle:
            temp = Path(handle.name)
        try:
            digest = hashlib.sha256()
            with temp.open("wb") as stream:
                stream.write(self.header + key + bytes(32))

                def write(values):
                    data = memoryview(np.asarray(values, dtype="<f4", order="C"))
                    stream.write(data)
                    digest.update(data)

                yield write
                if stream.tell() != self.prefix_size + frames * 4 or not cacheable():
                    return
                stream.seek(len(self.header) + 32)
                stream.write(digest.digest())
                stream.flush()
                os.fsync(stream.fileno())
            dest = self.folder / (key.hex() + ".prob")
            try:
                os.replace(temp, dest)
            except PermissionError:
                # Windows can deny replacement while a peer holds its mmap.
                if not dest.is_file():
                    raise
        finally:
            temp.unlink(missing_ok=True)


def _filter_channels(raw, fs, config, profile):
    physical = b.pipeline.filtered_signal(raw, fs, config["profiles"]["canonical"]["filter"])
    canonical, stats = b.pipeline.normalize(physical)
    if profile == "canonical":
        return physical, canonical, canonical, stats["robust_scale"]
    physical = b.pipeline.filtered_signal(raw, fs, config["profiles"][profile]["filter"])
    detector, stats = b.pipeline.normalize(physical)
    return physical, canonical, detector, stats["robust_scale"]


class SharedCache(b.PreprocessingCache):
    """Keep the original four-channel arithmetic and serialize extractor reads."""

    def __init__(self, recording, config, profile, folder, memory_mb, workers):
        self.recording, self.segment, self.profile = recording, 0, profile
        self.channels, self.frames = recording.get_num_channels(), recording.get_num_samples()
        self.fs = recording.get_sampling_frequency()
        self.folder = Path(folder)
        self.paths = []
        available = psutil.virtual_memory().available
        self.memory = self.frames * self.channels * 12 <= min(memory_mb * 1024**2, available // 3)
        self.values = {kind: {} for kind in ("physical", "canonical", "detector")}
        self.scale = np.empty(self.channels, np.float32)
        self.peak_window_bytes = 0
        self.filter_channel_passes = self.channels * (1 if profile == "canonical" else 2)
        # Bound concurrent full-length buffers used by scipy's zero-phase filters.
        self.workers = max(
            1, min(workers, (self.channels + 3) // 4, available // max(1, self.frames * 4 * 96))
        )
        started = perf_counter()
        if not self.memory:
            self.folder.mkdir(parents=True, exist_ok=False)

        def commit(channels, job):
            physical, canonical, detector, scale = job.result()
            self.scale[channels] = scale
            for kind, array in (("physical", physical), ("canonical", canonical), ("detector", detector)):
                for j, channel in enumerate(channels):
                    self._put(kind, int(channel), array[:, j])

        try:
            with ThreadPoolExecutor(self.workers) as executor:
                pending = deque()
                for first in range(0, self.channels, 4):
                    channels = np.arange(first, min(first + 4, self.channels))
                    raw = np.empty((self.frames, len(channels)), np.float32)
                    for start in range(0, self.frames, 300_000):
                        stop = min(self.frames, start + 300_000)
                        raw[start:stop] = recording.get_traces(
                            segment_index=0,
                            start_frame=start,
                            end_frame=stop,
                            channel_ids=recording.channel_ids[channels],
                        )
                    if recording.has_scaleable_traces():
                        raw *= recording.get_channel_gains()[channels]
                        raw += recording.get_channel_offsets()[channels]
                    pending.append(
                        (channels, executor.submit(_filter_channels, raw, self.fs, config, profile))
                    )
                    if len(pending) >= self.workers:
                        commit(*pending.popleft())
                while pending:
                    commit(*pending.popleft())
        except BaseException:
            self.close()
            raise
        self.seconds = perf_counter() - started


@njit(cache=True, nogil=True)
def _eligible_maxima(values, floor, radius):
    result = np.empty(len(values), np.int64)
    count = 0
    for i in range(len(values)):
        if values[i] < floor:
            continue
        for j in range(max(0, i - radius), min(len(values), i + radius + 1)):
            if values[j] > values[i]:
                break
        else:
            result[count] = i
            count += 1
    return result[:count]


@njit(cache=True, nogil=True)
def _keep_peaks(order, length, radius):
    blocked = np.zeros(length, np.bool_)
    times = np.empty(len(order), np.int64)
    count = 0
    for t in order:
        if not blocked[t]:
            times[count] = t
            count += 1
            blocked[max(0, t - radius) : min(length, t + radius + 1)] = True
    return np.sort(times[:count])


def _chunk_peaks(prob, config, threshold):
    floor = config["candidate_floor"]
    radius = config["peak_radius"]
    refractory = config["refractory_samples"]
    peaks = _eligible_maxima(prob, np.float32(max(threshold, floor)), radius)
    if len(peaks) < 2:
        return peaks
    # numpy's reference argsort has an unstable tie order. Retain the full
    # reference list whenever equal eligible scores could change that order.
    order = peaks[np.argsort(prob[peaks])[::-1]]
    if np.any(prob[order[1:]] == prob[order[:-1]]):
        selected = b.ops.detect_spikes_from_prob_vectorized(prob, floor, radius, refractory)
        return selected[prob[selected] >= threshold]
    return _keep_peaks(order, len(prob), refractory)


@torch.inference_mode()
def _probabilities(context, signal, coords, precision):
    if context.detector_execution != "serial":
        yield from _staged_probabilities(context, signal, coords, precision)
        return
    config = context.config
    chunk = config["chunk_len"]
    device = context.device
    coords = torch.from_numpy(coords).unsqueeze(0).to(device)
    start = 0
    # Enqueue a bounded group of same-shape forwards; copy their probabilities
    # together. Preserve every original model chunk and partial final batch.
    while start < len(signal):
        stored = []
        valid = []
        for _ in range(8):
            if start >= len(signal):
                break
            remaining = len(signal) - start
            count = min(context.detector_batch, remaining // chunk)
            length = chunk if count else remaining
            count = max(1, count)
            stop = start + count * length
            x = logits = None
            try:
                x = torch.from_numpy(signal[start:stop].reshape(count, length, 4)).to(device)
                with detector_precision(precision, device):
                    logits = context.detector(x, coords.expand(count, -1, -1))
                if logits.shape != (count, length):
                    raise ValueError("Invalid detector output shape")
                valid.append(torch.isfinite(logits).all())
                stored.append(logits.float().sigmoid().reshape(-1))
            except torch.cuda.OutOfMemoryError:
                del x, logits
                if count <= 1:
                    raise RuntimeError("One detector chunk does not fit on the selected device") from None
                context.detector_batch = max(1, count // 2)
                torch.cuda.empty_cache()
                break
            start = stop
        if not stored:
            continue
        prob = torch.cat(stored).cpu().numpy()
        if not bool(torch.stack(valid).all()):
            raise ValueError("Invalid detector output")
        yield prob


@torch.inference_mode()
def _infer_tile(context, flat_signal, coords, length, precision):
    """One host-to-device copy; each lane owns its captured input/output buffers."""
    device = context.device
    data = torch.from_numpy(flat_signal).to(device).reshape(-1, length, 4)
    batch = context.detector_batch
    main = torch.cuda.current_stream(device)
    graphs = [context.detector]
    streams = [main]
    if context.second_graph is not None:
        graphs.append(context.second_graph)
        streams.append(context.second_stream)
        context.second_stream.wait_stream(main)
    probabilities = torch.empty(data.shape[:2], dtype=torch.float32, device=device)
    checks = torch.empty((len(data) + batch - 1) // batch, dtype=torch.bool, device=device)
    try:
        with detector_precision(precision, device):
            # Capture before either lane is replaying its neighbor's work.
            if len(graphs) > 1 and len(data) >= batch and length == context.config["chunk_len"]:
                for stream, graph in zip(streams, graphs):
                    if graph.graph is None and not graph.disabled:
                        with torch.cuda.stream(stream):
                            graph(data[:batch], coords.expand(batch, -1, -1))
                        stream.synchronize()
            for i, start in enumerate(range(0, len(data), batch)):
                stop = min(start + batch, len(data))
                lane = i % len(graphs)
                with torch.cuda.stream(streams[lane]):
                    logits = graphs[lane](data[start:stop], coords.expand(stop - start, -1, -1))
                    if logits.shape != (stop - start, length):
                        raise ValueError("Invalid detector output shape")
                    probabilities[start:stop].copy_(logits.float().sigmoid())
                    checks[i].copy_(torch.isfinite(logits).all())
    finally:
        for stream in streams[1:]:
            main.wait_stream(stream)
    values = probabilities.reshape(-1).cpu().numpy()
    if not bool(checks.all()):
        raise ValueError("Non-finite detector output")
    return values


def _staged_probabilities(context, signal, coords, precision):
    chunk = context.config["chunk_len"]
    coords = torch.from_numpy(coords).unsqueeze(0).to(context.device)
    start = 0
    while start < len(signal):
        remaining = len(signal) - start
        chunks = min(context.detector_batch * 8, remaining // chunk)
        length = chunk if chunks else remaining
        stop = start + max(chunks, 1) * length
        try:
            values = _infer_tile(context, signal[start:stop], coords, length, precision)
        except torch.cuda.OutOfMemoryError:
            context.detector_oom_retries += 1
            if context.second_graph is not None:
                context.second_stream.synchronize()
                context.second_graph = context.second_stream = None
            elif context.detector_batch > 1:
                context.detector_batch = max(1, context.detector_batch // 2)
            else:
                raise RuntimeError("One detector window does not fit on the selected GPU") from None
        else:
            start = stop
            yield values
            continue
        torch.cuda.empty_cache()


def _event_snrs(cache, channels, sample, radius):
    """Canonical voltage on the requested contacts, with the original edge convention."""
    snr = np.empty((len(sample), len(channels)), np.float32)
    for i in range(0, len(sample), 65536):
        part = slice(i, i + 65536)
        waves = cache.windows(sample[part], radius, radius + 1, channels, kind="canonical")
        snr[part] = np.maximum(0.0, -waves.min(axis=1))
    return snr


def _detect(context, cache, coords, channels, owners, precision, prob_cache, return_primary=False):
    config = context.config
    settings = b.resolve_gate(config, context.params["profile"])
    threshold = settings["threshold"]
    chunk = config["chunk_len"]
    signal = cache.read("detector", channels)
    coords = np.ascontiguousarray(coords - coords.mean(axis=0, keepdims=True))
    batch = context.detector_batch
    key = prob_cache.key(signal, coords, batch) if prob_cache else None
    times, scores = [], []
    position = 0

    def consume(block):
        nonlocal position
        for first in range(0, len(block), chunk):
            row = block[first : first + chunk]
            local = _chunk_peaks(row, config, threshold)
            times.append(local + first + position)
            # Take a copy, so there is no reference to a closed cache mmap.
            scores.append(row[local])
        position += len(block)

    with prob_cache.read(key, len(signal)) if prob_cache else nullcontext(None) as saved:
        if saved is not None:
            consume(saved)
        else:
            cacheable = lambda: (
                context.detector_batch == batch
                and not context.detector.disabled
                and not context.detector_oom_retries
                and (context.second_graph is None or not context.second_graph.disabled)
            )
            writer = prob_cache.writer(key, len(signal), cacheable) if prob_cache else nullcontext(None)
            with writer as save:
                for block in _probabilities(context, signal, coords, precision):
                    if save is not None:
                        save(block)
                    consume(block)
    del signal
    sample, score, _ = b.ops.global_refractory_nms(
        np.concatenate(times), np.concatenate(scores), config["refractory_samples"], cache.frames
    )
    radius = config["event_snr_radius"]
    # With nonnegative SNR, zero outside a clipped window gives the same
    # max(0, -min) as the reference's +inf padding. Noise scale is one here.
    snr = _event_snrs(cache, channels, sample, radius)
    positions, _ = b.select_candidates(sample, score, snr, settings)
    sample, score, snr = sample[positions], score[positions], snr[positions]
    primary = channels[snr.argmax(axis=1)]
    keep = (sample >= 30) & (sample < cache.frames - 30) & np.isin(primary, owners)
    if return_primary:
        return sample[keep], score[keep], primary[keep]
    return sample[keep], score[keep]


def detector_neighborhoods(recording, dense, locations, mode):
    if mode == "dense":
        return dense
    _, cover = b.local_neighborhoods(recording, mode="cover")
    if mode == "cover":
        return cover
    # Start with complete physical coverage. Add dense patches which most
    # improve agreement with each owner's native four-channel input.
    by_channels = {tuple(channels): i for i, (channels, _) in enumerate(dense)}
    selected = {by_channels[tuple(channels)] for channels, _ in cover}
    native = {int(ch): set(channels) for channels, owners in dense for ch in owners}
    cost = np.full((len(dense), len(native)), np.inf)
    for i, (channels, _) in enumerate(dense):
        support = set(channels)
        for ch in channels:
            missing = len(native[int(ch)] - support)
            distances = np.sum((locations[channels] - locations[ch]) ** 2, axis=1)
            native_dist = np.sum((locations[sorted(native[int(ch)])] - locations[ch]) ** 2)
            cost[i, ch] = missing + 0.01 * min(10.0, distances.sum() / max(float(native_dist), 1e-12))
    # A probe group with abundant sites cannot consume another group's budget.
    partitions = b.patch_partition_keys(recording, dense)
    for key in dict.fromkeys(partitions):
        group = [i for i, item in enumerate(partitions) if item == key]
        chosen = sorted(selected.intersection(group))
        target = min(len(group), 2 * len(chosen))
        contacts = np.unique(np.concatenate([dense[i][0] for i in group]))
        best = cost[chosen][:, contacts].min(axis=0)
        for _ in range(target - len(chosen)):
            candidates = [i for i in group if i not in selected]
            improved = np.minimum(best, cost[candidates][:, contacts])
            gains = (best - improved).sum(axis=1)
            j = int(np.argmax(gains))
            if gains[j] <= 0:
                break
            selected.add(candidates[j])
            best = improved[j]
    chosen = sorted(selected)
    assigned = np.argmin(cost[chosen], axis=0)
    return [
        (dense[i][0], np.flatnonzero(assigned == j)) for j, i in enumerate(chosen) if np.any(assigned == j)
    ]


def detect_and_route(context, cache, locations, chosen, dense, precision, prob_cache):
    """Detect on the selected patches. Embed and cluster on the original patches."""
    destination = np.empty(cache.channels, np.int32)
    for i, (_, owners) in enumerate(dense):
        destination[owners] = i
    pieces = [[] for _ in dense]
    settings = b.resolve_gate(context.config, context.params["profile"])
    radius = context.config["event_snr_radius"]
    before = after = 0
    for channels, owners in chosen:
        samples, scores, primary = _detect(
            context, cache, locations[channels], channels, owners, precision, prob_cache, return_primary=True
        )
        target = destination[primary]
        for i in np.unique(target):
            use = target == i
            t, p = samples[use], scores[use]
            before += len(t)
            native, native_owners = dense[i]
            if not np.array_equal(channels, native):
                # The strongest channel in a truncated spatial view may be a
                # weaker neighbor of a spike centered outside that view.
                snr = _event_snrs(cache, native, t, radius)
                accepted, _ = b.select_candidates(t, p, snr, settings)
                owned = np.isin(native[snr[accepted].argmax(axis=1)], native_owners)
                indices = accepted[owned]
                t, p = t[indices], p[indices]
            after += len(t)
            if len(t):
                pieces[i].append((t, p))
    routed = []
    for parts in pieces:
        if not parts:
            routed.append((np.empty(0, np.int64), np.empty(0, np.float32)))
        elif len(parts) == 1:
            routed.append(parts[0])
        else:
            sample, score = [np.concatenate(a) for a in zip(*parts)]
            sample, score, _ = b.ops.global_refractory_nms(
                sample, score, context.config["refractory_samples"], cache.frames
            )
            routed.append((sample, score))
    return routed, before, after


def _cluster_job(features, auxiliary, padded, ids, samples, scores, fs, params, config):
    from vanillasort.pipeline import cluster

    result, _ = cluster(
        features, auxiliary, padded, ids, samples, scores, fs, params["components"], params["seed"], config
    )
    return result["labels"]


def _embedding_inputs(context, cache, channels, samples):
    kind = "detector" if context.params["profile"] == "canonical" else "physical"
    waves = cache.windows(samples, 30, 30, channels, kind=kind)
    aux, _ = b.ops.amplitude_contrasts(np.ptp(waves, axis=1).astype(np.float64))
    ids = np.flatnonzero((samples >= 32) & (samples + 32 <= cache.frames))
    padded = cache.windows(samples[ids], 32, 32, channels, kind=kind)
    inputs = b.ops.preprocess_spikeforest_data(
        waves, normalize=True, interpolate=90, repeat=True, repeat_times=3, max_channels=11
    )
    features, _ = context.embeddings(inputs)
    return features, aux, padded, ids


def _patch_events(
    context, cache, locations, patches, partitions, precision, workers, timings, prob_cache, selected=None
):
    groups = {}
    pieces = []
    pending = deque()
    routed = None
    if selected is not None:
        start = perf_counter()
        routed, proposed, confirmed = detect_and_route(
            context, cache, locations, selected, patches, precision, prob_cache
        )
        timings.update(proposed_on_cover=proposed, confirmed_on_native=confirmed)
        timings["detection_seconds"] += perf_counter() - start
    pool = None
    use_worker = workers > 1 and len(patches) > 1 and context.device.type == "cuda"
    if use_worker:
        try:
            pool = ProcessPoolExecutor(max_workers=1)
        except OSError as exc:
            timings["gmm_worker_fallback"] = str(exc)
            use_worker = False

    def submit(job):
        nonlocal use_worker
        if use_worker:
            try:
                return pool.submit(_cluster_job, *job)
            except (BrokenProcessPool, OSError) as exc:
                timings["gmm_worker_fallback"] = str(exc)
                use_worker = False
        return None

    def collect(item):
        nonlocal use_worker
        patch, samples, scores, job, future = item
        if job is None:
            labels = np.empty(0, np.int32)
        elif future is None:
            labels = _cluster_job(*job)
        else:
            try:
                labels = future.result()
            except BrokenProcessPool as exc:
                # Only a lost worker is retried. Algorithm exceptions still propagate.
                timings["gmm_worker_fallback"] = str(exc)
                use_worker = False
                labels = _cluster_job(*job)
        labels = labels.astype(np.int64) + patch * context.params["components"]
        groups.update({int(u): partitions[patch] for u in np.unique(labels)})
        pieces.append(
            {
                "samples": samples,
                "scores": scores,
                "labels": labels,
                "patches": np.full(len(samples), patch, np.int32),
            }
        )

    # One isolated CPU worker prevents the GMM library's BLAS thread limits
    # and warning filters from changing the neural inference thread.
    try:
        for patch, (channels, owners) in enumerate(patches):
            started = perf_counter()
            if routed is None:
                samples, scores = _detect(
                    context, cache, locations[channels], channels, owners, precision, prob_cache
                )
                timings["detection_seconds"] += perf_counter() - started
            else:
                samples, scores = routed[patch]
            if 0 < len(samples) < context.params["components"]:
                raise ValueError("Fewer events than the fixed local GMM component count")
            started = perf_counter()
            job = future = None
            if len(samples):
                features = _embedding_inputs(context, cache, channels, samples)
                job = (*features, samples, scores, cache.fs, context.params, context.config)
                future = submit(job)
            timings["embedding_and_submit_seconds"] += perf_counter() - started
            pending.append((patch, samples, scores, job, future))
            if not use_worker or len(pending) >= 2:
                collect(pending.popleft())
        while pending:
            collect(pending.popleft())
    finally:
        if pool:
            pool.shutdown(wait=True, kill_workers=False)
    timings["gmm_worker_used"] = use_worker
    return {k: np.concatenate([p[k] for p in pieces]) for k in pieces[0]}, groups


def _summarize(cache, samples, scores, labels, locations, workers):
    units, indices = np.unique(labels, return_inverse=True)
    if workers == 1 or not len(units):
        return v.summarize_clusters(cache, samples, scores, labels, locations)

    def one(i):
        store = v.LocalQualityTemplates(cache, samples, scores, locations, b.PARAMETERS)
        return store.summarize(np.flatnonzero(indices == i)), store.peak_waveform_bytes

    # Only the independent median waveform extractions run in parallel.
    with ThreadPoolExecutor(workers) as executor:
        summaries = list(executor.map(one, range(len(units))))
    rows = [row for row, _ in summaries]
    templates = np.asarray([s["template"] for s in rows])
    similarity = np.eye(len(units), dtype=np.float32)
    for shift in range(-3, 4):
        left = templates[:, max(0, shift) : min(60, 60 + shift)].reshape(len(units), -1)
        right = templates[:, max(0, -shift) : min(60, 60 - shift)].reshape(len(units), -1)
        cos = (
            left
            @ right.T
            / np.maximum(
                np.linalg.norm(left, axis=1)[:, None] * np.linalg.norm(right, axis=1)[None, :], 1e-12
            )
        )
        similarity = np.maximum(similarity, cos)
    norms = np.linalg.norm(templates.reshape(len(units), -1), axis=1)
    lognorm = np.log(np.maximum(norms, 1e-8))
    fields = {
        "counts": "count",
        "coherence": "coherence",
        "coherence_full": "coherence_full",
        "quality_channels": "quality_channels",
        "peaks": "peak",
        "offsets": "offset",
        "main_channels": "main_channel",
    }
    return dict(
        units=units,
        indices=indices,
        templates=templates,
        norms=norms,
        similarity=similarity,
        logratio=lognorm[:, None] - lognorm[None, :],
        peak_waveform_bytes=max(n for _, n in summaries),
        **{key: np.asarray([row[name] for row in rows]) for key, name in fields.items()},
    )


def _backend(
    recording,
    work,
    device,
    model_path,
    precision,
    workers,
    memory_mb,
    detector_cache,
    threshold,
    components,
    batch_size,
    neighborhood_mode,
    execution,
):
    params = {
        **b.PARAMETERS,
        "components": components,
        "neighborhood_mode": "dense",
        "accelerate": True,
        "detection_threshold": threshold,
        "detector_batch": batch_size,
    }
    config, model_info = b.resolve_model(model_path=model_path)
    profile = params["profile"]
    config["profiles"][profile]["base_threshold"] = params["detection_threshold"]
    locations, patches = b.local_neighborhoods(recording, mode="dense")
    selected = detector_neighborhoods(recording, patches, locations, neighborhood_mode)
    owned_channels = np.concatenate([owners for _, owners in selected])
    if not np.array_equal(np.sort(owned_channels), np.arange(recording.get_num_channels())):
        raise ValueError("Detector patches must assign every physical channel exactly once")
    partitions = b.patch_partition_keys(recording, patches)
    durations = {"detection_seconds": 0.0, "embedding_and_submit_seconds": 0.0, "neighborhoods": len(patches)}
    durations.update(
        detector_neighborhoods=len(selected),
        clustering_neighborhoods=len(patches),
        detector_geometry=neighborhood_mode,
        detector_batch_requested=batch_size,
        detector_patches=[{"channels": ch, "owners": own} for ch, own in selected],
    )
    torch.manual_seed(params["seed"])
    context = v.AcceleratedContext(config, device, params)
    if precision == "bf16-head32":
        context.detector.fn.head = FloatPredictionHead(context.detector.fn.head).eval()
    context.detector_execution = execution
    context.detector_oom_retries = 0
    context.second_stream = torch.cuda.Stream(device=device) if execution == "streams2" else None
    context.second_graph = (
        v.FixedBatchGraph(context.detector.fn, batch_size) if execution == "streams2" else None
    )
    prob_cache = (
        ProbabilityCache(detector_cache, context, model_info, precision)
        if detector_cache is not None
        else None
    )
    if prob_cache is not None and execution != "serial":
        prob_cache.identity["detector_execution"] = execution
    with tempfile.TemporaryDirectory(prefix="sort_cache_", dir=work) as temp:
        cache = SharedCache(recording, config, profile, Path(temp) / "channels", memory_mb, workers)
        try:
            durations.update(
                cache_build_seconds=[cache.seconds], cache_in_ram=cache.memory, filter_workers=cache.workers
            )
            start = perf_counter()
            events, groups = _patch_events(
                context,
                cache,
                locations,
                patches,
                partitions,
                precision,
                workers,
                durations,
                prob_cache,
                selected if neighborhood_mode != "dense" else None,
            )
            durations["neighborhood_wall_seconds"] = perf_counter() - start
            durations.update(
                detector_batch_final=context.detector_batch, detector_graph=context.detector.audit()
            )
            durations.update(
                detector_execution=execution,
                secondary_graph=context.second_graph.audit() if context.second_graph else None,
                staged_oom_retries=context.detector_oom_retries,
            )
            if prob_cache:
                durations.update(
                    probability_cache_hits=prob_cache.hits,
                    probability_cache_misses=prob_cache.misses,
                    probability_cache_invalid=prob_cache.invalid,
                )
            owned = len(events["samples"])
            valid = b.deduplicate_events(
                events["samples"], events["scores"], events["patches"], patches, config["refractory_samples"]
            )
            order = np.flatnonzero(valid)[np.argsort(events["samples"][valid], kind="stable")]
            events = {k: value[order] for k, value in events.items()}
            start = perf_counter()
            stats = _summarize(
                cache, events["samples"], events["scores"], events["labels"], locations, workers
            )
            durations["template_summary_seconds"] = perf_counter() - start
            start = perf_counter()
            labels, keep, quality = previous.merged.quality_merge(
                events["samples"],
                events["scores"],
                stats,
                cache,
                cache.fs,
                v.DEFAULT_QUALITY,
                groups,
                config["refractory_samples"],
            )
            durations["verified_merge_seconds"] = perf_counter() - start
            events["local_labels"] = events.pop("labels")
            events.update(labels=labels, keep=keep)
            start = perf_counter()
            extra = ()
            if len(quality["anchor_local_units"]):
                labels, keep, extra, _ = previous.recovery.recover(
                    events, stats, quality, cache, patches, partitions, previous.recovery.PARAMETERS
                )
            durations["recovery_seconds"] = perf_counter() - start
            events.update(labels=labels, keep=keep)
            sorting = v.sorting_from_events(events["samples"], labels, keep, cache.fs)
            sorting.set_property(
                "main_channel_id", recording.channel_ids[np.asarray(quality["main_channels"], int)]
            )
        finally:
            cache.close()
    return (
        sorting,
        {
            "recovery_added": len(extra),
            "anchor_local_units": quality["anchor_local_units"],
            "owned": owned,
            "detector_seconds": durations["detection_seconds"],
            "speed": durations,
        },
        events,
    )


def sort_recording(
    recording,
    work_folder,
    *,
    device="cuda",
    model_path=b.MODEL_PATH,
    precision="exact",
    workers=3,
    cache_memory_mb=768,
    detector_cache=None,
    detection_threshold=0.139,
    components=10,
    detector_batch=8,
    detector_geometry="dense",
    detector_execution="serial",
):
    """Use dense FP32 as the reference; precision and geometry affect only the detector."""
    device = torch.device(device)
    if precision == "fp32":
        precision = "exact"
    if precision not in ("exact", "fp16", "bf16", "bf16-head32", "tf32") or (
        precision != "exact" and device.type != "cuda"
    ):
        raise ValueError("Use FP32 on CPU, or FP32, TF32, FP16 or BF16 on CUDA.")
    if precision in ("bf16", "bf16-head32"):
        with torch.cuda.device(device):
            if not torch.cuda.is_bf16_supported(including_emulation=False):
                raise ValueError("The selected CUDA device needs native BF16 support")
    if (
        not isinstance(detector_batch, int)
        or detector_batch < 1
        or detector_geometry not in ("dense", "cover", "balanced")
    ):
        raise ValueError("Choose a positive detector batch and dense, balanced or cover geometry")
    if detector_execution not in ("serial", "staged", "streams2") or (
        device.type != "cuda" and detector_execution != "serial"
    ):
        raise ValueError("Choose serial on CPU, or serial, staged or streams2 on CUDA")
    if not isinstance(workers, int) or workers < 1 or cache_memory_mb < 0:
        raise ValueError("workers must be positive and cache_memory_mb nonnegative.")
    if (
        not np.isfinite(detection_threshold)
        or not 0 <= detection_threshold <= 1
        or not isinstance(components, int)
        or components < 1
    ):
        raise ValueError("Use a score threshold in [0,1] and a positive integer component count.")
    work = Path(work_folder)
    work.mkdir(parents=True, exist_ok=True)
    workers = min(workers, max(1, os.cpu_count() or 1))
    started = perf_counter()
    with threadpool_limits(limits=8), torch.cuda.device(device) if device.type == "cuda" else nullcontext():
        motion = previous.estimate_recording(recording)
        estimate_seconds = perf_counter() - started
        with previous.registered_recording(recording, motion, work) as corrected:
            cuda_devices = (
                []
                if device.type != "cuda"
                else [device.index if device.index is not None else torch.cuda.current_device()]
            )
            old_threads = torch.get_num_threads()
            try:
                torch.set_num_threads(b.PARAMETERS["cpu_threads"])
                with torch.random.fork_rng(devices=cuda_devices):
                    initial, audit, events = _backend(
                        corrected,
                        work,
                        device,
                        model_path,
                        precision,
                        workers,
                        cache_memory_mb,
                        detector_cache,
                        detection_threshold,
                        components,
                        detector_batch,
                        detector_geometry,
                        detector_execution,
                    )
            finally:
                torch.set_num_threads(old_threads)
        start = perf_counter()
        sorting = initial
        detail = []
        if any(m["active"] for m in motion) and initial.get_num_units():
            with previous.normalized_signal(recording, work, model_path) as signal:
                events, _, detail = previous.refine(signal, recording, initial, motion, device)
            sorting = v.sorting_from_events(
                events["samples"], events["labels"], events["keep"], recording.get_sampling_frequency()
            )
            main = {
                int(u): ch
                for item in detail
                for u, ch in zip(item["output_ids"], item["output_main_channel_indices"])
            }
            sorting.set_property(
                "main_channel_id", recording.channel_ids[[main[int(u)] for u in sorting.unit_ids]]
            )
        sorting.annotate(
            ground_truth_used=False,
            fixed_local_components=components,
            detector_threshold=detection_threshold,
            motion_tracking=bool(detail),
            detector_precision=precision,
            detector_geometry=detector_geometry,
            detector_batch=detector_batch,
            detector_execution=detector_execution,
        )
        audit.update(
            motion=motion,
            estimate_seconds=estimate_seconds,
            registered_seed_units=initial.get_num_units(),
            tracking=detail,
            tracking_seconds=perf_counter() - start,
            full_sort_seconds=perf_counter() - started,
        )
        return sorting, audit, events


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("output", type=Path, help="A new output directory")
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--precision", choices=("exact", "fp32", "tf32", "bf16", "bf16-head32", "fp16"), default="exact"
    )
    parser.add_argument("--detector-batch", type=int, default=8)
    parser.add_argument("--detector-geometry", choices=("dense", "balanced", "cover"), default="dense")
    parser.add_argument("--detector-execution", choices=("serial", "staged", "streams2"), default="serial")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--cache-memory-mb", type=int, default=768)
    parser.add_argument(
        "--detector-cache", type=Path, help="Reuse threshold-independent detector probabilities across runs"
    )
    parser.add_argument("--threshold", type=float, default=0.139)
    parser.add_argument("--components", type=int, default=10)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    sorting, audit, _ = sort_recording(
        v.si.load(args.recording),
        args.output / "work",
        device=args.device,
        precision=args.precision,
        workers=args.workers,
        cache_memory_mb=args.cache_memory_mb,
        detector_cache=args.detector_cache,
        detection_threshold=args.threshold,
        components=args.components,
        detector_batch=args.detector_batch,
        detector_geometry=args.detector_geometry,
        detector_execution=args.detector_execution,
    )
    sorting.save(folder=args.output / "sorting")
    b.write_json(args.output / "audit.json", audit)
