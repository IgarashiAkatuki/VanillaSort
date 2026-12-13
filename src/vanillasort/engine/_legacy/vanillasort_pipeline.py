"""Default multichannel VanillaSort with ready GMM and shared pre-whitening voltage.

python vanillasort_pipeline.py RECORDING NEW_OUTPUT

--cpu-threads sets the drift process limit and the thread limit for the other
CPU stages, including whole-channel filtering and normalization (default 4).
--gmm-workers controls independent local GMM fits on the ready GPU schedule (default 4).
--gmm-seed sets only the local GMM initialization (default 0).
Local GMMs fit once by default. --gmm-retry-every 10 enables one selective refit per ten neighborhoods.
After the final correction, spikes compete against nearby templates before high-confidence recall.
The detector probability floor for probes with 20 µm spacing is 0.044.
CUDA detector inference uploads groups of windows and uses two streams. CPU inference
uses the serial detector. Both schedules retain the model's original batch and window sizes.
The audit records the worker count actually used under the available memory budget.
"""

import argparse
import copy
import inspect
import json
import shutil
import sys
import tempfile
import weakref
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from functools import lru_cache, partial
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import psutil
import torch
import torch.nn.functional as F
from numba import njit

HERE = Path(__file__).resolve().parent
from . import detector_buffers, sort_progress, template_summary, voltage_cache
from . import peak_processing as peaks
from . import recall_postprocessing
from . import registration_and_gmm as cpu_io
from vanillasort.engine._legacy import detector_layout, drift_prefetch, native_ops

from vanillasort.engine._legacy import vanillasort_selective_gmm as retry

from vanillasort.engine._legacy import vanillasort_shared_voltage as previous

engine = previous.backend
parallel = engine.parallel
physical_reader = parallel.voltage.release.motion_backend.normalized_signal
DEFAULT_CPU_THREADS = 4
DEFAULT_GMM_WORKERS = 4
DEFAULT_GMM_SEED = 0
DEFAULT_GMM_RETRY_EVERY = 0
DEFAULT_DETECTOR_ATTENTION = "auto"
DEFAULT_DEVICE = "auto"
ATTENTION_CHOICES = ("auto", "reference", "flash2", "flash2-packed")
DEFAULT_TEMPLATE_RECALL_Z = 5.2
DEFAULT_REFINEMENT_PASSES = 2
DEFAULT_SCHEDULE = previous.DEFAULT_SCHEDULE
DEFAULT_REUSE_VOLTAGE = previous.DEFAULT_REUSE_VOLTAGE
DEFAULT_OVERLAP_VOLTAGE = True
DEFAULT_EXACT_KERNELS = True
MiB = 1024**2


@njit(cache=True, nogil=True)
def _channel_snrs(values, samples, radius, output):
    for i, t in enumerate(samples):
        lo, hi = t - radius, t + radius + 1
        # Match the zero padding and NaN propagation of PreprocessingCache.windows.
        lowest = np.float32(0 if lo < 0 or hi > len(values) else np.inf)
        for j in range(max(0, lo), min(hi, len(values))):
            lowest = np.minimum(lowest, values[j])
        output[i] = np.float32(0) if lowest > 0 else -lowest


def _event_snrs(original, report, cache, channels, sample, radius):
    if (
        getattr(cache.windows, "__func__", None)
        is not parallel.mixed.fast.b.PreprocessingCache.windows
    ):
        return original(cache, channels, sample, radius)
    sample = np.asarray(sample, np.int64)
    out = np.empty((len(sample), len(channels)), np.float32)
    if len(sample):
        for i, ch in enumerate(channels):
            with cache.channel("canonical", ch) as values:
                _channel_snrs(values, sample, radius, out[:, i])
    report["snr_events"] = report.get("snr_events", 0) + len(sample)
    return out


_ROTARY_SOURCE = r"""
extern "C" __global__ void rotary(const float* x, const float* cosine, const float* sine,
                                  float* out, int length, int heads, int dim,
                                  int s_batch, int s_head, int s_time, int pairs) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= pairs) return;
    int d = (i % (dim / 2)) * 2;
    int row = i / (dim / 2);
    int t = row % length;
    int h = (row / length) % heads;
    int b = row / (length * heads);
    int src = b * s_batch + h * s_head + t * s_time + d;
    int pos = t * (dim / 2) + d / 2;
    float even = x[src], odd = x[src + 1], c = cosine[pos], s = sine[pos];
    out[2*i]   = __fsub_rn(__fmul_rn(even,c), __fmul_rn(odd,s));
    out[2*i+1] = __fadd_rn(__fmul_rn(even,s), __fmul_rn(odd,c));
}
"""


@lru_cache(maxsize=4)
def _rotary_kernel(device):
    with torch.cuda.device(device):
        return torch.cuda._compile_kernel(
            _ROTARY_SOURCE, "rotary", nvcc_options=["--fmad=false"]
        )


def _apply_rotary(kernel, original, x, cosine, sine):
    # Keep the original three FP32 roundings per result. Inputs may be views of QKV.
    if (
        x.ndim != 4
        or x.dtype != torch.float32
        or not x.is_cuda
        or x.stride(-1) != 1
        or x.shape[-1] % 2
        or x.numel() >= 2**31
        or sum((n - 1) * s for n, s in zip(x.shape, x.stride())) >= 2**31
        or cosine.shape != (1, 1, x.shape[2], x.shape[3] // 2)
        or cosine.shape != sine.shape
        or any(
            t.dtype != x.dtype or t.device != x.device or not t.is_contiguous()
            for t in (sine, cosine)
        )
    ):
        return original(x, cosine, sine)
    _, heads, length, dim = x.shape
    result = torch.empty(x.shape, dtype=x.dtype, device=x.device)
    pairs = x.numel() // 2
    if pairs:
        kernel(
            grid=((pairs + 255) // 256, 1, 1),
            block=(256, 1, 1),
            args=[x, cosine, sine, result, length, heads, dim, *x.stride()[:3], pairs],
            stream=torch.cuda.current_stream(x.device),
        )
    return result


def _cache_attention_masks(model, chunk_length, *, rotary_device=None, report=None, attention="reference"):
    """Keep immutable local-attention masks on the inference device for graph replay."""
    layers = getattr(getattr(model, "transformer_encoder", None), "layers", ())
    from vanillasort.models import detector

    target = getattr(getattr(detector, "RotarySelfAttention", None), "forward", None)
    if target is None:
        return 0
    packed_kernel = None
    if attention == "flash2-packed":
        from vanillasort.engine._legacy import packed_attention
        packed_kernel = packed_attention.check_layers(layers, chunk_length)
    forward_globals = dict(target.__globals__)
    if rotary_device is not None:
        try:
            rotary_device = torch.device(rotary_device)
            if rotary_device.index is None:
                rotary_device = torch.device("cuda", torch.cuda.current_device())
            kernel = _rotary_kernel(rotary_device)
        except (AttributeError, ImportError, OSError, RuntimeError, TypeError) as exc:
            if report is not None:
                report["rotary_fallback"] = type(exc).__name__
        else:
            forward_globals["apply_rotary_embedding"] = partial(
                _apply_rotary, kernel, detector.apply_rotary_embedding
            )
            if report is not None:
                report["detector_rotary"] = "fused_fp32"

    # Captured graphs keep tensor addresses. Pin the full-window geometries for
    # the model's lifetime and leave variable-length tails to the eager path.
    @lru_cache(maxsize=None)
    def mask(rows, columns, offset, window, causal, device, dtype):
        delta = (
            torch.arange(rows, device=device)[:, None]
            + offset
            - torch.arange(columns, device=device)
        )
        allowed = delta.abs() <= window
        if causal:
            allowed &= delta >= 0
        return torch.zeros(allowed.shape, dtype=dtype, device=device).masked_fill_(
            ~allowed, float("-inf")
        )

    def local_attention(query, key, value, window, causal, key_padding_mask):
        if key_padding_mask is not None or query.shape[-2] != chunk_length:
            return detector._local_attention(
                query, key, value, window, causal, key_padding_mask
            )
        if attention in ("flash2", "flash2-packed"):
            from vanillasort.engine._legacy.flash_local import attend
            if report is not None:
                report["flash2_python_calls"] = report.get("flash2_python_calls", 0) + 1
            return attend(query, key, value, window, causal)
        length = query.shape[-2]
        outputs = []
        for start in range(0, length, 256):
            end = min(start + 256, length)
            left = max(0, start - window)
            right = end if causal else min(length, end + window)
            bias = mask(
                end - start,
                right - left,
                start - left,
                window,
                causal,
                query.device,
                query.dtype,
            )
            outputs.append(
                F.scaled_dot_product_attention(
                    query[..., start:end, :],
                    key[..., left:right, :],
                    value[..., left:right, :],
                    attn_mask=bias,
                    dropout_p=0.0,
                )
            )
        return torch.cat(outputs, dim=-2)

    count = 0
    for layer in layers:
        module = getattr(layer, "self_attn", None)
        forward = getattr(getattr(module, "forward", None), "__func__", None)
        if forward is target:
            private = parallel.clone(
                forward, {**forward_globals, "_local_attention": local_attention}
            )
            module.forward = partial(private, weakref.proxy(module))
            if packed_kernel is not None:
                module.forward = packed_attention.bind(module, module.forward, chunk_length, packed_kernel, report)
            count += 1
    return count


def _eval_if_training(ref):
    model = ref()
    if any(layer.training for layer in model.modules()):
        return torch.nn.Module.eval(model)
    return model


@torch.inference_mode()
def _embedding_tiles(context, inputs, backend, report, *, compact=False):
    original = context.embeddings
    if (
        context.device.type != "cuda"
        or getattr(original, "__func__", None)
        is not backend.v.AcceleratedContext.embeddings
    ):
        return original(inputs)[0]

    def extract():
        rows = []
        batch = context.embedding_batch
        for start in range(0, len(inputs), 8 * batch):
            tile = inputs[start : start + 8 * batch].to(context.device)
            if compact:
                if not hasattr(context, "_rep_channel_map"):
                    model = context.embedder
                    if type(model).eval is torch.nn.Module.eval and "eval" not in vars(
                        model
                    ):
                        model.eval()
                        model.eval = partial(_eval_if_training, weakref.ref(model))
                    # Center crop of three copies of each of the four physical channels.
                    context._rep_channel_map = torch.tensor(
                        [0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3], device=context.device
                    )
                tile = tile.index_select(2, context._rep_channel_map)
            raw = None
            for offset in range(0, len(tile), batch):
                part = tile[offset : offset + batch]
                values = context.embedding_graph(part)
                if values.shape != (len(part), 32):
                    raise ValueError("Invalid accelerated HuiduRep output")
                if raw is None:
                    raw = values.new_empty((len(tile), 32))
                # The CUDA graph overwrites its static output on each replay.
                raw[offset : offset + len(part)].copy_(values)
            rows.append(raw.cpu().numpy())
            if not np.isfinite(rows[-1]).all():
                raise ValueError("Invalid accelerated HuiduRep output")
        return np.concatenate(rows)

    try:
        raw = extract()
    except torch.cuda.OutOfMemoryError:
        pass
    else:
        report["embedding_tiled_patches"] = report.get("embedding_tiled_patches", 0) + 1
        if compact:
            report["embedding_compact_patches"] = (
                report.get("embedding_compact_patches", 0) + 1
            )
        scaler = backend.b.pipeline.StandardScaler().fit(raw)
        return scaler.transform(raw).astype(np.float32)
    # The original implementation retries individual batches with its own limit.
    torch.cuda.empty_cache()
    if compact:
        inputs = backend.b.ops.repeat_channels(inputs, 3)[:, :, 1:12]
    return original(inputs)[0]


def _embedding_inputs(original, backend, report, context, cache, channels, samples):
    eligible = (samples >= 32) & (samples + 32 <= cache.frames)
    if (
        not eligible.any()
        or getattr(cache.windows, "__func__", None)
        is not backend.b.PreprocessingCache.windows
    ):
        return original(context, cache, channels, samples)
    kind = "detector" if context.params["profile"] == "canonical" else "physical"
    ids = np.flatnonzero(eligible)
    padded = cache.windows(samples[ids], 32, 32, channels, kind=kind)
    # The 60-sample embedding waveform is the middle of the GMM's 64-sample
    # window. Retain the original contiguous layout for all downstream reductions.
    if len(ids) == len(samples):
        waves = np.ascontiguousarray(padded[:, 2:-2])
    else:
        waves = np.empty((len(samples), 60, len(channels)), dtype=np.float32)
        waves[ids] = padded[:, 2:-2]
        waves[~eligible] = cache.windows(
            samples[~eligible], 30, 30, channels, kind=kind
        )
    ops = backend.b.ops
    aux, _ = ops.amplitude_contrasts(np.ptp(waves, axis=1).astype(np.float64))
    compact = (
        len(channels) == 4
        and context.device.type == "cuda"
        and getattr(context.embeddings, "__func__", None)
        is backend.v.AcceleratedContext.embeddings
    )
    if compact:
        normalized = ops._zscore_normalize(torch.from_numpy(waves))
        inputs = ops.interpolate_spike_pytorch(
            normalized, target_length=90, mode="linear"
        )
        del normalized
    else:
        inputs = ops.preprocess_spikeforest_data(
            waves,
            normalize=True,
            interpolate=90,
            repeat=True,
            repeat_times=3,
            max_channels=11,
        )
    features = _embedding_tiles(context, inputs, backend, report, compact=compact)
    report["embedding_windows_reused"] = report.get(
        "embedding_windows_reused", 0
    ) + len(ids)
    return features, aux, padded, ids


def _spatial_kernel(original):
    """Cache only the source-side kriging inverse for the fixed contact geometry."""
    interpolate = original.__globals__["get_spatial_interpolation_kernel"]
    distance = interpolate.__globals__["get_kriging_kernel_distance"]

    @lru_cache(maxsize=4)
    def source(shape, dtype, packed, pitch):
        x = np.frombuffer(packed, dtype=dtype).reshape(shape)
        gram = distance(x, x, pitch, 2)
        inverse = np.linalg.pinv(gram + 1e-6 * np.eye(len(x)))
        return inverse, np.min(x, axis=0), np.max(x, axis=0)

    def kernel(positions, displacement, pitch):
        if (
            np.max(np.abs(displacement)) < 1e-5
            or not np.isscalar(pitch)
            or 8 * len(positions) ** 2 > 16 * MiB
        ):
            return original(positions, displacement, pitch)
        inverse, low, high = source(
            positions.shape, positions.dtype.str, positions.tobytes(), pitch
        )
        target = positions.copy()
        target[:, 1] += displacement
        inside = ((target >= low) & (target <= high)).all(axis=1)
        out = (distance(target, positions, pitch, 2) @ inverse).T.copy()
        totals = np.sum(out, axis=0)
        out[:, inside] /= totals[inside].reshape(1, -1)
        return out.astype("float32")

    return kernel, source.cache_info


@contextmanager
def _patch_windows(cache, support):
    base_windows = parallel.mixed.fast.b.PreprocessingCache.windows
    if (
        getattr(cache, "memory", True)
        or getattr(cache, "_physical_views", {})
        or getattr(cache.windows, "__func__", None) is not base_windows
    ):
        yield partial(cache.windows, channels=support, scaled=True)
        return
    # Pin only this patch's read-only files for its event batches. All padding,
    # scaling and gathering still go through the established window reader.
    with ExitStack() as stack:
        views = {
            int(ch): stack.enter_context(cache.channel("physical", ch))
            for ch in support
        }
        reader = SimpleNamespace(
            frames=cache.frames,
            channels=cache.channels,
            scale=cache.scale,
            channel=lambda kind, ch: nullcontext(views[int(ch)]),
            peak_window_bytes=0,
        )
        yield partial(base_windows, reader, channels=support, scaled=True)
        cache.peak_window_bytes = max(cache.peak_window_bytes, reader.peak_window_bytes)


def _recover(original, report, events, stats, quality, cache, patches, partitions, cfg):
    sort_progress.stage("Merge / drift", "spike recovery")
    samples = events["samples"]
    old_labels, old_keep = events["labels"], events["keep"]
    anchors = np.asarray(quality["anchor_local_units"])
    rows = np.searchsorted(stats["units"], anchors)
    np.testing.assert_array_equal(stats["units"][rows], anchors)
    templates = stats["templates"][rows]
    strong = stats["quality_channels"][rows]
    main = stats["main_channels"][rows]
    local_units, first = np.unique(events["local_labels"], return_index=True)
    anchor_patches = events["patches"][first[np.searchsorted(local_units, anchors)]]
    labels, keep = old_labels.copy(), old_keep.copy()
    priority = np.zeros(len(samples), np.float32)
    eligible = old_labels < 0
    eligible_ids = np.flatnonzero(eligible)
    if len(samples) - 1 <= np.iinfo(np.int32).max:
        eligible_ids = eligible_ids.astype(np.int32, copy=False)
    by_patch = eligible_ids[np.argsort(events["patches"][eligible_ids], kind="stable")]
    edges = np.searchsorted(events["patches"][by_patch], np.arange(len(patches) + 1))
    half = templates.shape[1] // 2 + cfg["max_shift"]
    full_columns = selected_columns = gathered = 0
    reader_setup_s = window_s = matching_s = 0.0

    for patch_id, (channels, owners) in enumerate(patches):
        ids = by_patch[edges[patch_id] : edges[patch_id + 1]]
        if not len(ids):
            continue
        spatial = np.isin(main, channels) | np.isin(strong, owners).any(axis=1)
        same = np.array(
            [partitions[int(other)] == partitions[patch_id] for other in anchor_patches]
        )
        candidates = np.flatnonzero(spatial & same)
        if not len(candidates):
            continue
        support = np.union1d(channels, strong[candidates].ravel())
        local_templates = np.ascontiguousarray(templates[candidates][:, :, support])
        local_strong = np.searchsorted(support, strong[candidates])
        local_units = np.arange(len(candidates))
        bank = original.shifted_bank(local_templates, cfg["max_shift"])
        energy = np.maximum(np.sum(local_templates**2, axis=(1, 2)), 1e-10)[
            None, :, None
        ]
        gathered += len(ids)
        full_columns += len(ids) * cache.channels
        selected_columns += len(ids) * len(support)
        opening = perf_counter()
        with _patch_windows(cache, support) as windows:
            reader_setup_s += perf_counter() - opening
            for start in range(0, len(ids), cfg["block_size"]):
                batch = ids[start : start + cfg["block_size"]]
                began = perf_counter()
                waves = windows(samples[batch], half, half)
                ready = perf_counter()
                window_s += ready - began
                units, accepted, margin = original.match_block(
                    waves,
                    slice(None),
                    local_units,
                    bank,
                    energy,
                    local_templates,
                    local_strong,
                    cfg,
                )
                matching_s += perf_counter() - ready
                labels[batch[accepted]] = candidates[units[accepted]]
                priority[batch[accepted]] = margin[accepted]

    proposed = np.flatnonzero(eligible & (labels >= 0))
    radius = cfg["refractory_samples"]
    for unit in np.unique(labels[proposed]):
        ids = proposed[labels[proposed] == unit]
        published = np.sort(samples[old_keep & (old_labels == unit)])
        left = np.searchsorted(published, samples[ids] - radius, side="left")
        right = np.searchsorted(published, samples[ids] + radius, side="right")
        ids = ids[left == right]
        keep[ids] = original.v.b.within_unit_keep(
            samples[ids], priority[ids], labels[ids], radius
        )
    added = np.flatnonzero(keep & ~old_keep)
    labels[eligible & ~keep] = -1
    np.testing.assert_array_equal(labels[old_keep], old_labels[old_keep])
    assert keep[old_keep].all() and (old_labels[added] < 0).all()
    report["recovery"] = dict(
        events=gathered,
        original_event_channels=full_columns,
        selected_event_channels=selected_columns,
        added=len(added),
        reader_setup_s=reader_setup_s,
        window_read_s=window_s,
        matching_s=matching_s,
    )
    return labels, keep, added, len(proposed)


def _merge_evidence(base, pool, report):
    standard = parallel._merge_evidence(base, pool) if pool is not None else base
    windows = parallel.mixed.fast.b.PreprocessingCache.windows
    within_unit_keep = parallel.mixed.fast.b.within_unit_keep

    class PairEvidence(standard):
        def _pair_waves(self, unit, channels):
            entry = self.wave_cache.get(unit)
            if entry is None:
                ids = self.ids[unit]
                ids = ids[np.argsort(self.samples[ids], kind="stable")]
                ids = ids[
                    within_unit_keep(
                        self.samples[ids], self.scores[ids], np.zeros(len(ids), int), 2
                    )
                ]
                cap = self.params["waveform_cap"]
                if len(ids) > cap:
                    ids = ids[np.linspace(0, len(ids) - 1, cap).astype(int)]
                times = self.samples[ids]
                known = np.empty(0, dtype=int)
                self.extractions += 1
            else:
                times, known, data = entry
            missing = np.setdiff1d(channels, known, assume_unique=True)
            audit = report.setdefault(
                "merge_waveforms",
                dict(
                    physical_reads=0,
                    channel_windows=0,
                    dense_channel_windows=0,
                    equivalent_dense_peak_bytes=0,
                ),
            )
            if entry is None:
                audit["dense_channel_windows"] += len(times) * self.cache.channels
            if len(missing):
                # With a single missing column retain a strided time axis, as in
                # the original multichannel float32 mean.
                read = (
                    np.repeat(missing, 2)
                    if len(missing) == 1 and self.cache.channels > 1
                    else missing
                )
                fresh = self.cache.windows(times, 36, 36, read, scaled=True)
                fresh -= fresh.mean(axis=1, keepdims=True)
                audit["channel_windows"] += len(times) * len(read)
                audit["physical_reads"] += 1
                if len(read) != len(missing):
                    fresh = fresh[:, :, :1].copy()
                if entry is None:
                    data, known = fresh, missing
                else:
                    merged = np.union1d(known, missing)
                    combined = np.empty((len(times), 72, len(merged)), np.float32)
                    combined[:, :, np.searchsorted(merged, known)] = data
                    combined[:, :, np.searchsorted(merged, missing)] = fresh
                    data, known = combined, merged
                self.wave_cache[unit] = (times, known, data)
            self.wave_cache.move_to_end(unit)
            while len(self.wave_cache) > self.params["waveform_cache_clusters"]:
                self.wave_cache.popitem(last=False)
            self.peak_cached_bytes = max(
                self.peak_cached_bytes,
                sum(v[2].nbytes for v in self.wave_cache.values()),
            )
            dense_bytes = (
                sum(len(v[0]) for v in self.wave_cache.values())
                * 72
                * self.cache.channels
                * 4
            )
            audit["equivalent_dense_peak_bytes"] = max(
                audit["equivalent_dense_peak_bytes"], dense_bytes
            )
            return data, np.searchsorted(known, channels)

        def waveform_evidence(self, i, j):
            if (
                getattr(self.cache.windows, "__func__", None) is not windows
                or min(len(self.ids[i]), len(self.ids[j]))
                < self.params["min_clean_waveforms"]
            ):
                return super().waveform_evidence(i, j)
            ref, channels = self.common_reference(i, j)
            started = perf_counter()
            raw = {u: self._pair_waves(u, channels) for u in (i, j)}
            measurements = report["merge_waveforms"]
            measurements["window_prepare_s"] = (
                measurements.get("window_prepare_s", 0.0) + perf_counter() - started
            )
            reader = copy.copy(self)
            reader.waves = lambda u: raw[u][0]
            reader.common_reference = lambda a, b: (ref, channels)
            right = None

            def normalized(unit, reference, global_channels):
                nonlocal right
                if unit == i and pool is not None:
                    right = pool.submit(
                        base.normalized_waves, reader, j, reference, raw[j][1]
                    )
                if unit == j and right is not None:
                    return right.result()
                return base.normalized_waves(reader, unit, reference, raw[unit][1])

            reader.normalized_waves = normalized
            # The original implementation still performs both held-out folds,
            # all waveform vetoes, and records the physical channel IDs.
            return base.waveform_evidence(reader, i, j)

    return PairEvidence


def _gpu_fit(module, report, signal, channels, grid, bank, bounds, motion, fs, device, *, workers=1):
    old_fit = module["fit_continuous"]
    if torch.device(device).type != "cuda" or not len(signal) or not bank.shape[1]:
        return old_fit(signal, channels, grid, bank, bounds, motion, fs, device)
    step = max(1, round(0.5 * fs))
    count = min(workers, (len(signal) + step - 1) // step)
    if count > 1:
        from vanillasort_pipeline_speed_20261207.fit_parallel import fit_blocks
        gpu = torch.device(device)
        if gpu.index is None:
            gpu = torch.device("cuda", torch.cuda.current_device())
        try:
            result = fit_blocks(module, report, signal, channels, grid, bank, bounds, motion, fs, gpu, workers=count)
        except torch.cuda.OutOfMemoryError:
            report["parallel_fit_memory_fallbacks"] = report.get("parallel_fit_memory_fallbacks", 0) + 1
        else:
            report.setdefault("parallel_fit_workers", []).append(count)
            return result
        torch.cuda.empty_cache()
    try:
        return _fit_blocks(
            module, report, signal, channels, grid, bank, bounds, motion, fs, device
        )
    except torch.cuda.OutOfMemoryError:
        report["fit_memory_fallbacks"] = report.get("fit_memory_fallbacks", 0) + 1
    # Release temporary tensors before retrying the published CPU peak selection.
    torch.cuda.empty_cache()
    return old_fit(signal, channels, grid, bank, bounds, motion, fs, device)


@njit(cache=True, nogil=True)
def _best_shift(residual, template, support, size, t, u, occupied, before):
    width = template.shape[0]
    start = t - before - 2
    best_t, best = t, 0.0
    if (
        start >= 0
        and start + width + 4 <= len(residual)
        and not occupied[t - 2 : t + 3, u].any()
    ):
        # Five accumulators traverse each waveform in the same order as five
        # scalar dot products. The template value and index are fetched once.
        a = b = c = d = e = 0.0
        for i in range(width):
            row = start + i
            for j in range(size):
                ch = support[j]
                k = template[i, ch]
                a += residual[row, ch] * k
                b += residual[row + 1, ch] * k
                c += residual[row + 2, ch] * k
                d += residual[row + 3, ch] * k
                e += residual[row + 4, ch] * k
        for shift, dot in enumerate((a, b, c, d, e)):
            if dot > best:
                best, best_t = dot, t + shift - 2
    else:
        for shift in range(-2, 3):
            row = t + shift - before
            if row < 0 or row + width > len(residual) or occupied[t + shift, u]:
                continue
            dot = 0.0
            for i in range(width):
                for j in range(size):
                    ch = support[j]
                    dot += residual[row + i, ch] * template[i, ch]
            if dot > best:
                best, best_t = dot, t + shift
    return best_t, best


@njit(cache=True, nogil=True)
def _subtract_candidates(
    residual,
    templates,
    support,
    size,
    quality,
    energy,
    noise,
    bounds,
    times,
    units,
    occupied,
    refractory,
    z_threshold,
    before,
):
    width = templates.shape[1]
    accepted_t = np.empty(len(times), np.int64)
    accepted_u = np.empty(len(times), np.int32)
    accepted_z = np.empty(len(times), np.float32)
    used = 0
    for i in range(len(times)):
        t, u = times[i], units[i]
        if occupied[t, u]:
            continue
        best_t, dot = _best_shift(
            residual, templates[u], support[u], size[u], t, u, occupied, before
        )
        amplitude = dot / max(energy[u], 1e-8)
        if (
            amplitude < bounds[u, 0]
            or amplitude > bounds[u, 1]
            or dot < z_threshold * noise[u]
        ):
            continue
        row = best_t - before
        obs_energy = qdot = template_energy = 0.0
        for k in range(width):
            for j in range(quality.shape[1]):
                ch = quality[u, j]
                value, pattern = residual[row + k, ch], templates[u, k, ch]
                obs_energy += value * value
                qdot += value * pattern
                template_energy += pattern * pattern
        denom = np.sqrt(
            max(obs_energy - width * quality.shape[1], 0.2 * template_energy)
            * template_energy
        )
        if qdot < 0.79 * max(denom, 1e-8):
            continue
        for k in range(width):
            for j in range(size[u]):
                ch = support[u, j]
                residual[row + k, ch] -= amplitude * templates[u, k, ch]
        for j in range(
            max(0, best_t - refractory), min(len(residual), best_t + refractory + 1)
        ):
            occupied[j, u] = True
        accepted_t[used], accepted_u[used], accepted_z[used] = best_t, u, dot / noise[u]
        used += 1
    return accepted_t[:used], accepted_u[:used], accepted_z[:used]


def _row_median(values):
    ordered = values.sort(dim=1).values
    middle = values.shape[1] // 2
    if values.shape[1] % 2:
        return ordered[:, middle]
    return (ordered[:, middle - 1] + ordered[:, middle]) * 0.5


def _gpu_mad(sampled):
    values = sampled.contiguous()
    deviation = (values - _row_median(values)[:, None]).abs()
    noise = (_row_median(deviation) * 1.4826).clamp_min(1e-3)
    # NumPy's median propagates a single NaN in either reduction.
    bad = torch.isnan(values).any(dim=1) | torch.isnan(deviation).any(dim=1)
    return noise.masked_fill(bad, float("nan")).cpu().numpy()


def _fit_noise(dots, report):
    sampled = dots[:, ::5]
    if dots.device.type == "cuda" and len(dots) >= 16 and sampled.shape[1] >= 128:
        try:
            noise = _gpu_mad(sampled)
        except torch.cuda.OutOfMemoryError:
            pass
        else:
            report["gpu_mad_blocks"] = report.get("gpu_mad_blocks", 0) + 1
            return noise, noise.nbytes
    values = sampled.T.contiguous().cpu().numpy()
    noise = np.maximum(1e-3, 1.4826 * np.median(np.abs(values - np.median(values, axis=0)), axis=0))
    return noise, values.nbytes


def _voltage_channels(channels, count):
    """Return a view selector only when it preserves channel identity and order."""
    ids = np.asarray(channels)
    if ids.ndim == 1 and ids.dtype.kind in "iu" and len(ids):
        first, stop = int(ids[0]), int(ids[-1]) + 1
        if (
            0 <= first < stop <= count
            and stop - first == len(ids)
            and np.array_equal(ids, np.arange(first, stop))
        ):
            return slice(first, stop)
    return channels


def _fit_blocks(
    module, report, signal, channels, grid, bank, bounds, motion, fs, device
):
    before, after = module["BEFORE"], module["AFTER"]
    halo, step = 2 * module["WIDTH"], max(1, round(0.5 * fs))
    units = bank.shape[1]
    shape = getattr(signal, "shape", ())
    selection = _voltage_channels(channels, shape[1]) if len(shape) == 2 else channels
    parts = []
    dense_bytes = compact_bytes = 0
    with torch.inference_mode():
        for first in range(0, len(signal), step):
            stop = min(first + step, len(signal))
            lo, hi = max(0, first - halo), min(len(signal), stop + halo)
            # Subtraction mutates this buffer. Even a contiguous view needs one private copy.
            values = np.array(signal[lo:hi, selection], order="C", copy=True)
            q = np.interp(
                (first + stop) / (2 * fs), motion["times"], motion["motion_um"]
            )
            upper = int(np.clip(np.searchsorted(grid, q), 1, len(grid) - 1))
            frac = float(
                np.clip(
                    (q - grid[upper - 1]) / (grid[upper] - grid[upper - 1]), 0.0, 1.0
                )
            )
            templates = np.ascontiguousarray(
                bank[upper - 1] * (1 - frac) + bank[upper] * frac
            )
            limits = bounds[upper - 1] * (1 - frac) + bounds[upper] * frac
            powers = np.sum(templates**2, axis=1)
            top = np.argsort(-powers, axis=1).astype(np.int32)
            sizes = (powers > 0).sum(axis=1).astype(np.int32)
            energy = np.maximum(powers.sum(axis=1), 1e-8)
            quality = np.ascontiguousarray(top[:, : min(4, len(channels))])
            kernels = torch.from_numpy(
                np.ascontiguousarray(templates.transpose(0, 2, 1))
            ).to(device)
            occupied = np.zeros((len(values), units), bool)
            for pass_index in range(2):
                inputs = torch.from_numpy(np.ascontiguousarray(values.T))[None].to(
                    device
                )
                dots = F.conv1d(F.pad(inputs, (before, after - 1)), kernels)[0]
                dense_bytes += dots.numel() * dots.element_size()
                if pass_index == 0:
                    noise, transferred = _fit_noise(dots, report)
                    compact_bytes += transferred
                    gate = torch.from_numpy(np.maximum(4.5 * noise, 0.44 * energy)).to(
                        device
                    )
                # Nine-point peak selection keeps all equal maxima, including endpoints.
                maxima = F.max_pool1d(dots.unsqueeze(0), 9, stride=1, padding=4)[0]
                peaks = (dots == maxima) & (dots >= gate[:, None])
                # Flat time-major order preserves the original stable priority for ties.
                index = torch.nonzero(peaks.T.contiguous().view(-1)).flatten()
                picked = (
                    dots[
                        index.remainder(units),
                        torch.div(index, units, rounding_mode="floor"),
                    ]
                    .cpu()
                    .numpy()
                )
                # The time-major indices are local to this convolution tile.
                if max(peaks.numel() - 1, units) <= np.iinfo(np.int32).max:
                    index = index.int()
                flat = index.cpu().numpy()
                compact_bytes += picked.nbytes + flat.nbytes
                tt, uu = np.divmod(flat, units)
                allowed = ~occupied[tt, uu]
                tt, uu, picked = tt[allowed], uu[allowed], picked[allowed]
                bounded = np.clip(picked / energy[uu], limits[uu, 0], limits[uu, 1])
                score = bounded * (2 * picked - bounded * energy[uu])
                score -= (bounded - 1) ** 2 * energy[uu] * 0.2
                order = np.argsort(-score, kind="stable")
                t, u, s = _subtract_candidates(
                    values,
                    templates,
                    top,
                    sizes,
                    quality,
                    energy,
                    noise,
                    limits,
                    tt[order],
                    uu[order],
                    occupied,
                    12,
                    5.75 if pass_index == 0 else 6.0,
                    before,
                )
                t = t + lo
                use = (t >= first) & (t < stop)
                parts.append((t[use], u[use], s[use]))
    tt, uu, ss = [np.concatenate(column) for column in zip(*parts)]
    keep = module["v"].b.within_unit_keep(tt, ss, uu, 12)
    report.setdefault("fit_transfers", []).append(
        {
            "dense_bytes": dense_bytes,
            "returned_bytes": compact_bytes,
            "voltage_channel_read": "slice"
            if isinstance(selection, slice)
            else "indexed",
            "voltage_blocks": (len(signal) + step - 1) // step,
        }
    )
    return tt[keep], uu[keep], ss[keep]


@contextmanager
def _columns(rec, folder, *, tracking):
    """Read each time tile once. Each channel is contiguous for whole-channel filtering."""
    n, c = rec.get_num_samples(), rec.get_num_channels()
    size = 4 * n * c
    with tempfile.TemporaryDirectory(dir=folder, prefix="columns_") as tmp:
        if size <= voltage_cache.scratch_budget(512 * MiB, 8):
            columns = np.empty((c, n), dtype=np.float32)
        else:
            columns = np.memmap(
                Path(tmp) / "channels.f32", mode="w+", dtype="float32", shape=(c, n)
            )
        try:
            gains = offsets = None
            if rec.has_scaleable_traces():
                gains, offsets = rec.get_channel_gains(), rec.get_channel_offsets()
                if tracking:
                    gains, offsets = (
                        np.asarray(gains, np.float32),
                        np.asarray(offsets, np.float32),
                    )
            step = max(1, min(300_000, 16 * MiB // (4 * c)))
            for first in range(0, n, step):
                last = min(first + step, n)
                traces = rec.get_traces(
                    segment_index=0, start_frame=first, end_frame=last
                )
                if gains is not None:
                    traces = np.array(traces, dtype=np.float32, order="C", copy=True)
                    np.multiply(traces, gains, out=traces)
                    np.add(traces, offsets, out=traces)
                columns[:, first:last] = traces.T
            yield columns
        finally:
            if isinstance(columns, np.memmap):
                columns._mmap.close()


def _lanes(n, c, requested):
    # Include the FP64 forward/backward SciPy filter workspaces, normalization and output.
    budget = voltage_cache.available_bytes() - voltage_cache.RESERVE
    return max(1, min(requested, c, budget // max(1, 3 * n * 96)))


def _map_channels(count, workers, fn):
    if workers == 1:
        for i in range(count):
            yield i, fn(i)
        return
    with ThreadPoolExecutor(workers) as pool:
        pending = deque()
        for i in range(count):
            pending.append((i, pool.submit(fn, i)))
            if len(pending) == workers:
                ch, future = pending.popleft()
                yield ch, future.result()
        while pending:
            ch, future = pending.popleft()
            yield ch, future.result()


def _space_for(folder, size, outputs):
    # If the extra transposed disk buffer would crowd out the legacy outputs, use the legacy path.
    return (
        size <= voltage_cache.scratch_budget(512 * MiB, 8)
        or shutil.disk_usage(folder).free > (outputs + 1) * size + 64 * MiB
    )


@contextmanager
def _normalized(rec, folder, model_path, workers, report, *, filter_signal=None):
    n, c = rec.get_num_samples(), rec.get_num_channels()
    folder = Path(folder)
    size = n * c * 4
    if not _space_for(folder, size, 1):
        with physical_reader(rec, folder, model_path) as data:
            yield data
        return
    lib = parallel.mixed.fast.b
    if filter_signal is None:
        filter_signal = lib.pipeline.filtered_signal
    config, _ = lib.resolve_model(model_path=model_path)
    filt = config["profiles"]["d1"]["filter"]
    with tempfile.TemporaryDirectory(dir=folder, prefix="tracking_") as tmp:
        if size > min(256 * MiB, voltage_cache.available_bytes() - voltage_cache.RESERVE):
            out = np.memmap(
                Path(tmp) / "physical.f32", dtype="float32", mode="w+", shape=(n, c)
            )
        else:
            out = np.empty((n, c), np.float32)
        try:
            started = perf_counter()
            with _columns(rec, folder, tracking=True) as columns:
                ready = perf_counter()
                lanes = _lanes(n, c, workers)

                def process(ch):
                    x = filter_signal(
                        columns[ch, :, None], rec.get_sampling_frequency(), filt
                    )
                    columns[ch] = lib.pipeline.normalize(x)[0][:, 0]

                for _ in _map_channels(c, lanes, process):
                    pass
                filtered = perf_counter()
                step = max(1, 16 * MiB // (4 * c))
                for first in range(0, n, step):
                    out[first : first + step] = columns[:, first : first + step].T
            report["tracking_filter_workers"] = lanes
            report.setdefault("voltage_preprocess", []).append(
                dict(
                    requested_workers=workers,
                    actual_workers=lanes,
                    read_and_transpose_s=ready - started,
                    filter_and_normalize_s=filtered - ready,
                    write_and_close_s=perf_counter() - filtered,
                )
            )
            yield out
        finally:
            if isinstance(out, np.memmap):
                out._mmap.close()


def _cache_class(base, fast, report, requested, handoff=None, *, automatic_budget=False):
    class ColumnCache(voltage_cache.ChannelStorage, base):
        def __init__(self, recording, config, profile, folder, memory_mb, workers):
            n, c = recording.get_num_samples(), recording.get_num_channels()
            folder = Path(folder)
            self._init_storage(memory_mb, automatic_budget, report)
            direct = getattr(recording, "_vanillasort_registered_columns", None)
            if direct is None and not _space_for(folder.parent, n * c * 4, 3):
                report["detector_cache_input_layout"] = "legacy"
                # The legacy extractor owns creation of the disk directory; per-column
                # placement still goes through ChannelStorage._put.
                self._folder_created = True
                lanes = _lanes(n * min(4, c), (c + 3) // 4, workers)
                self._begin_filter(n * min(4, c) * 96 * lanes)
                super().__init__(recording, config, profile, folder, 0, lanes)
                self._end_filter()
                return
            self.recording, self.segment, self.profile = recording, 0, profile
            self.frames, self.channels, self.fs = (
                n,
                c,
                recording.get_sampling_frequency(),
            )
            self.folder, self.paths = folder, []
            self.memory = True
            self.values = {k: {} for k in ("physical", "canonical", "detector")}
            self.scale, self.peak_window_bytes = np.empty(c, np.float32), 0
            self.filter_channel_passes = c * (1 if profile == "canonical" else 2)
            start = perf_counter()
            try:
                report["detector_cache_input_layout"] = (
                    "registered_channel_major"
                    if direct is not None
                    else "staged_columns"
                )
                report["registered_column_bytes_reused"] = (
                    n * c * 4 if direct is not None else 0
                )
                source = (
                    nullcontext(direct)
                    if direct is not None
                    else _columns(recording, folder.parent, tracking=False)
                )
                with source as columns:
                    self.workers = _lanes(n, c, requested)
                    shared, key = (
                        handoff.detector_buffer(
                            recording, config, profile, fast.b.MODEL_PATH
                        )
                        if handoff is not None and direct is None
                        else (None, None)
                    )
                    workspace = n * 96 * self.workers + (shared.nbytes if shared is not None else 0)
                    self._begin_filter(workspace)

                    def process(ch):
                        return fast._filter_channels(
                            columns[ch][:, None], self.fs, config, profile
                        )

                    for ch, (physical, canonical, detector, scale) in _map_channels(
                        c, self.workers, process
                    ):
                        self.scale[ch] = scale[0]
                        if shared is not None:
                            shared[:, ch] = detector[:, 0]
                        for kind, array in (
                            ("physical", physical),
                            ("canonical", canonical),
                            ("detector", detector),
                        ):
                            self._put(kind, ch, array[:, 0])
                    if shared is not None:
                        shared.flags.writeable = False
                        handoff._signal, handoff._key = shared, key
                        handoff.audit.update(
                            detector_cache_retained=True,
                            retained_bytes=shared.nbytes,
                            backing="memory",
                        )
                self.seconds = perf_counter() - start
                report["cache_filter_workers"] = self.workers
                self._end_filter()
            except BaseException:
                self.close()
                raise

    return ColumnCache


@contextmanager
def _writable_voltage(signal, folder):
    """Keep the original time-major signal pristine while curation subtracts spikes."""
    if signal.nbytes <= voltage_cache.scratch_budget(512 * MiB, 6):
        yield np.array(signal, order="C", copy=True)
        return
    with tempfile.TemporaryDirectory(dir=folder, prefix="residual_") as tmp:
        copy = np.memmap(
            Path(tmp) / "residual.f32",
            mode="w+",
            dtype=signal.dtype,
            shape=signal.shape,
        )
        try:
            step = max(1, 16 * MiB // (signal.itemsize * signal.shape[1]))
            for start in range(0, len(signal), step):
                copy[start : start + step] = signal[start : start + step]
            yield copy
        finally:
            copy._mmap.close()


def _curation_policy(reader):
    release = parallel.mixed.release
    motion = SimpleNamespace(
        **{**vars(release.motion_backend), "normalized_signal": reader}
    )
    restore = parallel.clone(
        release.restore, {**release.restore.__globals__, "motion_backend": motion}
    )
    curate = parallel.clone(
        release.curate, {**release.curate.__globals__, "restore": restore}
    )
    local_release = SimpleNamespace(**{**vars(release), "curate": curate})
    # The frozen gate factory binds the gate and precision through a per-call
    # generated function. Keep its original detector hook and inject curation at
    # the one local import, without changing modules seen by another recording.
    gate = parallel.mixed.fx.prior.sort_with_gate
    source = inspect.getsource(gate)
    original_import = "from vanillasort.engine._legacy import vanillasort_curation as release"
    original_upstream = "private=release.sorting_backend(fraction)"
    if source.count(original_import) != 1 or source.count(original_upstream) != 1:
        return parallel.mixed._gate_runner
    source = source.replace(original_import, "release = local_curation_release")
    source = source.replace(
        original_upstream,
        "private=configure_upstream(release.sorting_backend(fraction))",
    )
    code = compile(source, "<isolated curation voltage reader>", "exec")

    def policy(precision, observation, capture):
        runner = parallel.mixed._gate_runner(precision, observation, capture)
        namespace = {**runner.__globals__, "local_curation_release": local_release}
        exec(code, namespace)
        return namespace[gate.__name__]

    return policy


def _refinement_settings(template_recall_z, *, passes=None, additional_spikes=True):
    z = float(template_recall_z)
    if not np.isfinite(z) or z <= 0:
        raise ValueError("template_recall_z must be finite and positive.")
    local = SimpleNamespace(**vars(parallel))
    voltage = SimpleNamespace(**vars(parallel.voltage))
    voltage.on_save_start = partial(sort_progress.stage, "Save results")
    policies = voltage.POLICIES.copy()
    rule = policies.get("calibrated", policies["strict"])
    policies["calibrated"] = (z, *rule[1:])
    calibrated = parallel.clone(
        voltage.materialize, {**voltage.materialize.__globals__, "POLICIES": policies}
    )

    def materialize(*args, **kwargs):
        sorting, changes = calibrated(*args, **kwargs)
        return sorting, {**changes, "template_recall_z": z}

    voltage.POLICIES = policies
    voltage.materialize = materialize
    local.voltage = voltage
    local._voltage_catalog = parallel.clone(
        parallel._voltage_catalog,
        {**vars(parallel), "_voltage_block": partial(peaks.voltage_block, parallel)},
    )
    local._refinement = parallel.clone(parallel._refinement, vars(local))
    if passes is not None:
        return recall_postprocessing.with_recall(
            local, passes=passes, additional_spikes=additional_spikes
        )
    return local


def _sort(
    recording,
    work_folder,
    *,
    stage_workers=DEFAULT_CPU_THREADS,
    gmm_workers=DEFAULT_GMM_WORKERS,
    gmm_seed=DEFAULT_GMM_SEED,
    gmm_retry_every=DEFAULT_GMM_RETRY_EVERY,
    template_recall_z=DEFAULT_TEMPLATE_RECALL_Z,
    passes=DEFAULT_REFINEMENT_PASSES,
    detector_attention=DEFAULT_DETECTOR_ATTENTION,
    detector_encoder_fp16=False,
    exact_kernels=DEFAULT_EXACT_KERNELS,
    overlap_voltage=DEFAULT_OVERLAP_VOLTAGE,
    **options,
):
    if detector_attention not in ATTENTION_CHOICES:
        raise ValueError(f"detector_attention must be one of {ATTENTION_CHOICES}")
    if options.get("device", DEFAULT_DEVICE) == "auto":
        options["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    if detector_encoder_fp16 and (
        torch.device(options.get("device", "cuda")).type != "cuda" or options.get("precision", "fp32") != "fp32"
    ):
        raise ValueError("--detector-encoder-fp16 requires a CUDA device and --precision fp32")
    if detector_attention == "flash2-packed" and (detector_encoder_fp16 or options.get("precision", "fp32") != "fp32"):
        raise ValueError("Packed FlashAttention requires the FP32 detector encoder")
    if detector_attention in ("flash2", "flash2-packed") and (
        torch.device(options.get("device", "cuda")).type != "cuda"
        or options.get("precision", "fp32") not in ("fp32", "bf16-edges32")
    ):
        raise ValueError("Local FlashAttention requires a CUDA fp32 or bf16-edges32 detector")
    every = retry._validate_retry_every(gmm_retry_every, allow_off=True)
    workers = parallel._worker_count(stage_workers)
    requested_gmm = cpu_io.gmm_worker_count(gmm_workers)
    gmm_seed = cpu_io.validate_gmm_seed(gmm_seed)
    gmm_limit = parallel._worker_count(requested_gmm)
    gmm_audit = {}
    report = {
        "detector_attention_requested": detector_attention,
        "detector_device": str(options["device"]),
    }
    kernel_stats = {}
    exact_stats = report["implementation"] = dict(exact_kernels=exact_kernels, overlap_voltage=overlap_voltage)
    local = _refinement_settings(template_recall_z, passes=passes)
    selective = bool(
        every
        and options.get("schedule", DEFAULT_SCHEDULE) == "ready"
        and torch.device(options.get("device", "cuda")).type == "cuda"
        and recording.get_num_channels() > 4
    )
    if selective:
        local.ready = retry._budget_pool(parallel, gmm_limit, gmm_audit, retry_every=every)
    else:
        local.ready = cpu_io.ready_pool(parallel, gmm_limit, gmm_audit)
    owner = None

    @contextmanager
    def residual_voltage(rec, folder, model_path):
        start = perf_counter()
        if (
            owner is not None
            and owner._signal is not None
            and rec is owner.recording
            and owner._key == engine._input_key(physical_reader, rec, model_path)
        ):
            with _writable_voltage(owner._signal, folder) as signal:
                report["curation_voltage"] = dict(
                    reused=True, bytes=signal.nbytes, seconds=perf_counter() - start
                )
                yield signal
        else:
            with normalized(rec, folder, model_path, workers, report) as signal:
                report["curation_voltage"] = dict(
                    reused=False, bytes=signal.nbytes, seconds=perf_counter() - start
                )
                yield signal

    # Both the ready pool and the serial preset receive this recording's CPU kernel.
    backend = parallel.mixed.fast.b
    fit = partial(retry._first_fit if selective else cpu_io.cluster, gmm_seed=gmm_seed)
    pipeline = SimpleNamespace(**dict(vars(backend.pipeline), cluster=fit))
    if exact_kernels:
        exact_stats["native_filter_calls"] = 0
        def filter_signal(raw, fs, config):
            exact_stats["native_filter_calls"] += 1
            return native_ops.filtered(backend.pipeline.filtered_signal, raw, fs, config)
        pipeline.filtered_signal = filter_signal
        normalized = partial(_normalized, filter_signal=filter_signal)
    else:
        normalized = _normalized
    worker_backend = SimpleNamespace(**dict(vars(backend), pipeline=pipeline))
    ready_fast = SimpleNamespace(**dict(vars(parallel.mixed.fast), b=worker_backend))
    local.mixed = SimpleNamespace(
        **dict(
            vars(parallel.mixed),
            fast=ready_fast,
            _gate_runner=_curation_policy(residual_voltage),
        )
    )

    def serial_cluster(*args):
        result = fit(*args)
        gmm_audit["serial_fits"] = gmm_audit.get("serial_fits", 0) + 1
        return result

    serial_pipeline = SimpleNamespace(**dict(vars(pipeline), cluster=serial_cluster))
    local_backend = SimpleNamespace(**dict(vars(backend), pipeline=serial_pipeline))

    def install(upstream, pool, count, stages, observe):
        fast = upstream.__globals__["fast"]
        if fast is parallel.mixed.fast:
            raise RuntimeError("The speed preset requires a per-recording backend.")
        fast.print = sort_progress.native_message
        if exact_kernels:
            fast._filter_channels = parallel.clone(fast._filter_channels, {**fast._filter_channels.__globals__, "b": worker_backend})
        upstream.__globals__["b"] = local_backend
        native_probabilities = fast._probabilities
        peaks.install_detector(fast, parallel.clone, report)
        probabilities = fast._probabilities
        use_buffers = probabilities is native_probabilities

        def resolve_attention(context):
            if hasattr(context, "_resolved_attention"):
                return context._resolved_attention
            sort_progress.stage("Detector + GMM", "first neighborhood")
            backend = "reference"
            if detector_attention != "reference":
                try:
                    from vanillasort.engine._legacy.flash_local import check_support

                    check_support(context, options.get("precision", "fp32"))
                except (ImportError, OSError, RuntimeError, ValueError, AttributeError) as exc:
                    if detector_attention in ("flash2", "flash2-packed"):
                        raise
                    report["detector_attention_fallback"] = str(exc)
                else:
                    backend = "flash2-packed" if detector_attention == "flash2-packed" else "flash2"
            context._resolved_attention = backend
            report["detector_attention"] = backend
            return backend

        if use_buffers:
            bind_detector = fast._bind_chunk_detector
            fast._bind_chunk_detector = lambda ns: detector_buffers.bind_cache(
                bind_detector(ns), fast.b.PreprocessingCache, resolve_attention=resolve_attention,
                encoder_fp16=detector_encoder_fp16,
            )
        transfer_audit = report["detector_double_buffer"] = {"tiles": 0, "oom_fallbacks": 0}

        def detector_probabilities(context, *args):
            attention = resolve_attention(context)
            if context.device.type == "cuda" and not getattr(
                context, "_masks_prepared", False
            ):
                report["detector_rotary"] = "reference"
                if prefetch is not None:
                    prefetch.begin()
                setup = _cache_attention_masks
                if exact_kernels and not detector_encoder_fp16 and options.get("precision", "fp32") == "fp32":
                    setup = partial(detector_layout.detector_setup, setup, exact_stats)
                report["cached_attention_layers"] = setup(
                    context.detector.fn, context.config["chunk_len"],
                    rotary_device=context.device if args[-1] == "exact" else None, report=report,
                    attention=attention,
                )
                if attention in ("flash2", "flash2-packed") and not report["cached_attention_layers"]:
                    raise ValueError("This detector has no supported rotary local-attention layers")
                if detector_encoder_fp16:
                    from vanillasort_pipeline_speed_20261207.detector_encoder import HalfEncoder

                    model = context.detector.fn
                    model.transformer_encoder = HalfEncoder(model.transformer_encoder).eval()
                    report["detector_encoder_precision"] = "fp16"
                context._masks_prepared = True
            if use_buffers:
                yield from detector_buffers.probabilities(
                    probabilities, fast.detector_precision, transfer_audit, context, *args
                )
            else:
                # Installed replay hooks own the full neighborhood and its block boundaries.
                yield from probabilities(context, *args)

        fast._probabilities = detector_probabilities
        fast._event_snrs = partial(_event_snrs, fast._event_snrs, report)
        fast._embedding_inputs = partial(
            _embedding_inputs, fast._embedding_inputs, fast, report
        )
        prior = SimpleNamespace(**vars(fast.previous))
        fast.previous = prior
        discover = peaks.install_motion(prior, parallel.clone, count, report)
        prior.recovery = SimpleNamespace(
            **{
                **vars(prior.recovery),
                "recover": partial(_recover, prior.recovery, report),
            }
        )
        tracking = prior.refine.__globals__
        # Registration and fitting may run under different BLAS thread limits.
        # Keep their geometry caches independent, including across simultaneous sorts.
        reg_kernel, kernel_stats["registration"] = _spatial_kernel(prior.spatial_kernel)
        prior.registered_recording = cpu_io.register_by_channel(
            prior.registered_recording, parallel.clone, reg_kernel
        )
        if prefetch is not None:
            prior.registered_recording = prefetch.observe(prior.registered_recording)
        drift_kernel, kernel_stats["tracking"] = _spatial_kernel(prior.spatial_kernel)
        drift = {
            **tracking,
            "spatial_kernel": drift_kernel,
            "local_peaks": prior.local_peaks,
        }
        if exact_kernels:
            drift["median_template"] = native_ops.template_reader(tracking["median_template"], exact_stats)
        prior.template_bank = parallel.clone(tracking["template_bank"], drift)
        prior.waveform_features = parallel.clone(tracking["waveform_features"], drift)
        drift.update(
            template_bank=prior.template_bank, waveform_features=prior.waveform_features
        )
        prior.discover = parallel.clone(tracking["discover"], drift)
        prior.split_mixtures = parallel.clone(tracking["split_mixtures"], drift)
        prior.refine = parallel.clone(
            prior.refine,
            {
                **drift,
                "discover": prior.discover,
                "split_mixtures": prior.split_mixtures,
                "fit_continuous": partial(_gpu_fit, tracking, report, workers=min(4, workers) if overlap_voltage else 1),
            },
        )
        fast.SharedCache = _cache_class(fast.SharedCache, fast, report, workers, owner, automatic_budget=True)
        if count == 1:
            prior.merged = SimpleNamespace(**vars(prior.merged))
            prior.merged.MergeEvidence = _merge_evidence(
                prior.merged.MergeEvidence, None, report
            )
        install_stages = parallel.clone(
            parallel._install,
            {
                **parallel._install.__globals__,
                "_drift_discovery": discover,
                "_merge_evidence": lambda base, pool: _merge_evidence(
                    base, pool, report
                ),
            },
        )
        native_summary = fast._summarize

        def summarize_physical(cache, samples, scores, labels, locations, workers):
            reader = template_summary.reader(cache, len(samples), fast.b.PreprocessingCache.windows)
            report["template_io"] = {
                "disk_backed": not cache.memory,
                "mapped_physical_channels": sum(isinstance(v, np.memmap)
                                                for v in getattr(cache, "_physical_views", {}).values()),
                "waveform_reader": getattr(reader, "backend", "reference"),
                "contiguous_median": isinstance(reader, template_summary.SummaryWindows),
            }
            return native_summary(reader, samples, scores, labels, locations, workers)

        fast._summarize = summarize_physical
        install_stages(upstream, pool, count, stages, observe)
        summarize = fast._summarize

        def summarize_with_progress(cache, samples, *args, **kwargs):
            sort_progress.stage("Merge / drift", "template summary")
            if hasattr(cache, "prepare_template_storage"):
                cache.prepare_template_storage(count, fast.b.PARAMETERS["template_sample_cap"], len(samples))
            stats = summarize(cache, samples, *args, **kwargs)
            report["template_io"]["local_clusters"] = len(stats["units"])
            sort_progress.stage("Merge / drift", "verified template merge")
            return stats

        fast._summarize = summarize_with_progress

    class Handoff(engine._VoltageHandoff):
        def __init__(self, *args):
            super().__init__(*args)
            nonlocal owner
            owner = self

        def detector_buffer(self, rec, config, profile, model_path):
            n, c = rec.get_num_samples(), rec.get_num_channels()
            if (
                not self.enabled
                or rec is not self.recording
                or profile != "d1"
                or self._signal is not None
                or n * c * 4 > voltage_cache.scratch_budget(512 * MiB, 8)
            ):
                return None, None
            # The tracking reader rounds gains and offsets to float32 before arithmetic.
            if rec.has_scaleable_traces() and any(
                np.asarray(values).dtype != np.float32
                and not np.all(np.asarray(values) == identity)
                for values, identity in (
                    (rec.get_channel_gains(), 1),
                    (rec.get_channel_offsets(), 0),
                )
            ):
                return None, None
            key = engine._input_key(physical_reader, rec, model_path)
            if key is None:
                return None, None
            saved = json.loads(key[2]).get("profiles", {}).get("d1", {})
            if saved.get("filter") != config["profiles"]["d1"]["filter"]:
                return None, None
            try:
                return np.empty((n, c), np.float32), key
            except MemoryError:
                return None, None

        @contextmanager
        def tracking(self, source, rec, folder, model_path):
            sort_progress.stage("Merge / drift", "preparing tracking voltage")
            if (
                self._signal is not None
                and rec is self.recording
                and self._key == engine._input_key(source, rec, model_path)
            ):
                self.audit["tracking_hits"] = self.audit.get("tracking_hits", 0) + 1
                yield self._signal
            else:
                with super().tracking(source, rec, folder, model_path) as signal:
                    yield signal

        def _build(self, stage, source, rec, folder, model_path):
            if source is physical_reader:
                reader = prefetch.read if prefetch is not None else normalized
                source = partial(reader, workers=workers, report=report)
            return super()._build(stage, source, rec, folder, model_path)

    local._install = install
    run = parallel.clone(
        engine.sort_recording,
        {**vars(engine), "parallel": local, "_VoltageHandoff": Handoff},
    )
    with ExitStack() as resources:
        prefetch = None
        if overlap_voltage and options.get("reuse_voltage", DEFAULT_REUSE_VOLTAGE):
            prefetch = drift_prefetch.PhysicalVoltage(recording, work_folder, backend.MODEL_PATH,
                                                     workers, normalized, exact_stats, resources)
        result = run(
            recording, work_folder, stage_workers=workers, passes=passes, **options
        )
    scheduler = result[1]["speed"]["ready_gmm"]
    enabled = scheduler["schedule"] == "ready"
    scheduler.update(
        requested_workers=requested_gmm,
        pool_limit=gmm_limit if enabled else 0,
        workers_used=len(scheduler.get("worker_pids", [])),
        inner_threads_per_fit=1,
        queue_limit=gmm_limit + 1 if enabled else 0,
        **gmm_audit,
    )
    report["local_gmm"] = {
        "assignment": "fit_predict",
        "templates": "trimmed_crossfold",
        "residual_assignment": "bounded_top_components",
        "seed": gmm_seed,
        "fits": result[1]["actual_gmm_fits"],
    }
    result[1]["selective_gmm_retry"] = retry.retry_report(
        result[1]["study_gmm"], every, selective and enabled
    )
    report["geometry_cache"] = {
        stage: info()._asdict() for stage, info in kernel_stats.items()
    }
    result[1]["pipeline_speed"] = report
    if detector_encoder_fp16:
        result[1]["detector_precision"]["mode"] = "fp16-encoder"
        result[0].annotate(detector_encoder_precision="fp16", strict_fp32=False)
    if report.get("detector_attention") in ("flash2", "flash2-packed"):
        result[0].annotate(detector_attention=report["detector_attention"], strict_fp32=False)
    elif "detector_attention" in report:
        result[0].annotate(detector_attention=report["detector_attention"])
    return result


@previous._accept_stage_workers
def sort_recording(
    recording,
    work_folder,
    *,
    cpu_threads: int = DEFAULT_CPU_THREADS,
    gmm_workers: int = DEFAULT_GMM_WORKERS,
    gmm_seed: int = DEFAULT_GMM_SEED,
    gmm_retry_every: int = DEFAULT_GMM_RETRY_EVERY,
    precision="fp32",
    device=DEFAULT_DEVICE,
    passes=DEFAULT_REFINEMENT_PASSES,
    template_recall_z=DEFAULT_TEMPLATE_RECALL_Z,
    capture=None,
    schedule=DEFAULT_SCHEDULE,
    observe=None,
    reuse_voltage=DEFAULT_REUSE_VOLTAGE,
    detector_attention=DEFAULT_DETECTOR_ATTENTION,
    detector_encoder_fp16=False,
    exact_kernels=DEFAULT_EXACT_KERNELS,
    overlap_voltage=DEFAULT_OVERLAP_VOLTAGE,
):
    """Sort a raw recording and return sorting, audit, decisions, ledger and additions.

    cpu_threads caps independent drift processes and other CPU-stage threads.
    gmm_workers sets the number of independent single-threaded ready GMM fits.
    gmm_seed controls only sklearn's initialization for each local GMM.
    Local GMMs fit once by default. A positive gmm_retry_every allows one
    selective PCA refit per N neighborhoods on the ready schedule.
    CUDA batches use two streams with memory-pressure fallback in the detector.
    passes sets the number of template corrections. template_recall_z is the
    minimum residual-template score during those passes. After the last pass,
    spikes compete against neighboring unit templates. A final residual scan
    adds high-confidence spikes to existing units (minimum z score 8).
    The audit records actual worker counts, waveform reads and stage timings.
    """
    return _sort(
        recording,
        work_folder,
        stage_workers=previous._thread_count(cpu_threads),
        gmm_workers=gmm_workers,
        gmm_seed=gmm_seed,
        gmm_retry_every=gmm_retry_every,
        precision=precision,
        device=device,
        passes=passes,
        template_recall_z=template_recall_z,
        capture=capture,
        schedule=schedule,
        observe=observe,
        reuse_voltage=reuse_voltage,
        detector_attention=detector_attention,
        detector_encoder_fp16=detector_encoder_fp16,
        exact_kernels=exact_kernels,
        overlap_voltage=overlap_voltage,
    )


def _cli_gmm_seed(text):
    try:
        return cpu_io.validate_gmm_seed(int(text))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "VanillaSort with a 0.044 detector floor on 20 µm probes. The last "
            "template correction reassigns spikes, then recalls high-confidence "
            "spikes for existing units."
        ),
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("recording", help="SpikeInterface recording folder")
    parser.add_argument("output", help="New output folder")
    threads = parser.add_mutually_exclusive_group()
    threads.add_argument(
        "--cpu-threads",
        type=previous._cli_thread_count,
        default=DEFAULT_CPU_THREADS,
        metavar="N",
        help="Maximum drift processes and maximum threads for the other CPU stages",
    )
    threads.add_argument(
        "--stage-workers",
        dest="cpu_threads",
        type=previous._cli_thread_count,
        default=argparse.SUPPRESS,
        metavar="N",
        help="Alias for --cpu-threads",
    )
    parser.add_argument(
        "--gmm-workers",
        type=previous._cli_thread_count,
        default=DEFAULT_GMM_WORKERS,
        metavar="N",
        help="Concurrent single-threaded CPU fits on the ready GPU schedule",
    )
    parser.add_argument(
        "--gmm-seed",
        type=_cli_gmm_seed,
        default=DEFAULT_GMM_SEED,
        metavar="N",
        help="Local Gaussian mixture initialization seed (0 through 4294967295)",
    )
    parser.add_argument(
        "--schedule",
        choices=("ready", "serial"),
        default=DEFAULT_SCHEDULE,
        help="Local GMM schedule",
    )
    parser.add_argument(
        "--gmm-retry-every",
        type=int,
        choices=range(retry.GROUP_SIZE + 1),
        default=DEFAULT_GMM_RETRY_EVERY,
        metavar="N",
        help="Allow at most one extra local PCA fit per N neighborhoods (1 to 10, or 0 to disable)",
    )
    parser.add_argument(
        "--voltage-reuse",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_REUSE_VOLTAGE,
        help="Reuse voltage for tracking and whitening",
    )
    parser.add_argument("--overlap-voltage", action=argparse.BooleanOptionalAction, default=DEFAULT_OVERLAP_VOLTAGE,
                        help="Prepare physical voltage during registered detection and fit drift blocks concurrently")
    parser.add_argument("--exact-kernels", action=argparse.BooleanOptionalAction, default=DEFAULT_EXACT_KERNELS,
                        help="Use compiled filtering, cached drift templates and eligible FP32 detector kernels")
    parser.add_argument(
        "--precision",
        choices=parallel.mixed.MODES,
        default="fp32",
        help="Detector precision",
    )
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="Inference device (auto prefers CUDA and falls back to CPU)")
    parser.add_argument("--detector-encoder-fp16", action="store_true",
                        help="Use FP16 in the CUDA detector encoder and FP32 in the frontend and head")
    parser.add_argument(
        "--passes",
        type=int,
        default=DEFAULT_REFINEMENT_PASSES,
        help="Template correction passes",
    )
    parser.add_argument(
        "--template-recall-z",
        type=float,
        default=DEFAULT_TEMPLATE_RECALL_Z,
        help="Minimum template z score during correction passes (final high-confidence recall uses 8)",
    )
    parser.add_argument(
        "--seed", help="Existing sorting on the same samples and time origin"
    )
    args = parser.parse_args(argv)
    if args.seed is not None and args.detector_encoder_fp16:
        parser.error("--detector-encoder-fp16 requires raw sorting")
    options = [
        "--stage-workers",
        str(args.cpu_threads),
        "--schedule",
        args.schedule,
        "--precision",
        args.precision,
        "--device",
        args.device,
        "--passes",
        str(args.passes),
    ]
    if args.seed is not None:
        options.extend(["--seed", args.seed])
    if not args.voltage_reuse:
        options.append("--no-voltage-reuse")
    options.extend(["--", args.recording, args.output])
    run = partial(
        _sort,
        overlap_voltage=args.overlap_voltage,
        exact_kernels=args.exact_kernels,
        detector_encoder_fp16=args.detector_encoder_fp16,
        gmm_workers=args.gmm_workers,
        gmm_seed=args.gmm_seed,
        gmm_retry_every=args.gmm_retry_every,
        template_recall_z=args.template_recall_z,
    )
    local = _refinement_settings(args.template_recall_z, passes=args.passes)
    return parallel.clone(
        engine.main, {**vars(engine), "parallel": local, "sort_recording": run}
    )(options)


if __name__ == "__main__":
    main(sys.argv[1:])
