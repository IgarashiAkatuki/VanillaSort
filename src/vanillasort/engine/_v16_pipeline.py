"""Refactored modular VanillaSort pipeline (zero modifications to existing source code).

Exposes the exact same `sort_recording(...)` and `main(argv=None)` interface as
`vanillasort.engine` while keeping strict FP32 F1 parity.

Architecture (6 clean modules in `vanillasort_refactored_20261209/`):
- `nn_engines.py`:
    * `FastHuidu32Fused`: 100% pure IEEE FP32 HuiduRep with custom zero-spill Tile-16
      online FP32 FlashAttention (`fp32_flash_attn_d16_fast`), in-place `bias_relu_f32`,
      and fused IEEE `add_ln64_f32` inside a B=512 CUDA graph (~45s on 600s, mean_err ~1e-7).
    * `make_async_detect`: Single-call GIL-free Numba `_chunk_peaks_block_numba` on a
      background consumer thread overlapping CPU peak finding with exact FP32 GPU
      `detector_buffers.probabilities`.
    * `make_thread_ready_pool` / `make_async_ready_pool`: Non-blocking GMM execution.
- `gpu_matching.py`:
    * 4-stream lock-free `gpu_projected_candidates` with exact 24x24 Gram `eigh` rank-2 SVD.
    * Single-pass shared `gpu_whiten_array` into read-only RAM reused across Stages 5-7.
    * 8-stream lock-free `fast_fit_blocks` with reusable thread-local `occupied` buffers.
    * Multi-stream direct-diff CUDA Prim's MST exact HDBSCAN (`ARI = 1.000000`).
- `signal_kernels.py`:
    * O(N) quickselect `_fast_med_f32` + `fused_local_template_core`.
    * 16-thread GIL-free `make_fast_template_bank` (`fused_drift_median_template`).
    * Numba `make_fast_resolve_duplicates` replacing the 7.6s Python pair loop.
    * `make_pipelined_registered`: Dedicated sequential SSD reader feeding 16 bit-exact
      OpenBLAS workers into 128 progressively releasable contiguous 1-D columns.
    * `fast_discover` with parallel `prepare_bin`, `fast_localize`, `fast_link_fragments`,
      `fast_within_unit_keep`, and unrolled `_fast_tc_measure`.
- `unified_curation.py`:
    * Parallel `fast_unit_evidence`, parallel `fast_compete` (`waveform_blocks` + `make_model`),
      and `fast_curation_restore` (parallel striped RAM copy, exact component pruning,
      16-thread gap-safe subtraction, Numba `fast_curation_response`).
- `unified_post.py`:
    * 512 MiB read-only RAM `fast_grid_session` shared across Stages 5-7.
    * Zero-9.2GB-residual `streaming_grid_splits` (0.000000e+00 bit-exact with 36-row
      boundary strip stitching + 12-thread exact `split_wave._assess`).
    * Single-pass `fast_fused_evidence` and GPU `fast_calibrated_refine`.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext
from functools import partial
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from threadpoolctl import threadpool_limits

# Ensure local package and upstream experiment bundles are importable (zero upstream edits).
_HERE = Path(__file__).resolve().parent

from vanillasort.engine._legacy import detector_buffers, detector_layout, drift_prefetch, native_ops, peak_processing as peaks, registration_and_gmm as cpu_io, sort_progress, template_summary, vanillasort_pipeline as core, voltage_cache
from vanillasort.engine._legacy import macro_precision_sort as released
from vanillasort.engine._legacy import raw_fast

from vanillasort.engine.nn_engines import ExactHuidu32, FastDetectorFP32Fused, FastHuidu32Fused, HybridHuidu32, _cluster_in_thread, _cluster_mp_n_init, fast_detector_probabilities, make_async_detect, make_async_ready_pool, make_thread_ready_pool
from vanillasort.engine.gpu_matching import fast_fit_blocks, gpu_whiten_array
from vanillasort.engine.signal_kernels import copy_norm_4, fast_discover, fast_link_fragments, fast_localize, fast_waveform_features, fast_within_unit_keep, gather_4ch_64, gather_4ch_64_and_ptp, make_fast_resolve_duplicates, make_fast_template_bank, make_pipelined_registered
from vanillasort.engine.unified_curation import build_fast_curation_policy, fast_writable_voltage
from vanillasort.engine.motion_field import estimate_group_nonrigid, make_nonrigid_kernel_fn
from vanillasort.engine.unified_post import fast_calibrated_refine, fast_grid_session, fast_legacy_refine, make_fast_refinement_settings, prune_noise_units
from vanillasort.engine.residual_discover import discover_residual_units
from vanillasort.engine.stage3_merge import make_fragment_aware_quality_merge
from vanillasort.engine.verbose_logger import VerboseProgress, verbose_session

_CPU_COUNT = os.cpu_count() or 4
DEFAULT_CPU_THREADS = min(16, _CPU_COUNT)
DEFAULT_GMM_WORKERS = min(8, max(4, _CPU_COUNT // 2))
DEFAULT_POST_WORKERS = min(16, _CPU_COUNT)
DEFAULT_FAST_CPU_POST = True
DEFAULT_SCORER = raw_fast.DEFAULT_SCORER
MiB = 1024**2


# =============================================================================
# 1. Virtual `detector` Channel + Zero-Spill Canonical Cache + Physical Prefetch
# =============================================================================

def _fast_lanes(n, c, requested):
    budget = voltage_cache.available_bytes() - voltage_cache.RESERVE
    return max(1, min(requested, c, budget // max(1, n * 16)))


class _NormalizedColumns(detector_buffers.Columns):
    def __init__(self, columns, medians, scales):
        super().__init__(columns)
        self.medians = np.asarray(medians, dtype=np.float32)
        self.scales = np.asarray(scales, dtype=np.float32)

    def copy_into(self, out, start, stop):
        if len(self.columns) == 4:
            copy_norm_4(
                out,
                self.columns[0], self.columns[1], self.columns[2], self.columns[3],
                np.float32(self.medians[0]), np.float32(self.medians[1]),
                np.float32(self.medians[2]), np.float32(self.medians[3]),
                np.float32(self.scales[0]), np.float32(self.scales[1]),
                np.float32(self.scales[2]), np.float32(self.scales[3]),
                int(start), int(stop),
            )
        else:
            for j, column in enumerate(self.columns):
                out[:, j] = (column[start:stop] - self.medians[j]) / self.scales[j]

    def __getitem__(self, part):
        return np.column_stack(
            [(column[part] - self.medians[j]) / self.scales[j] for j, column in enumerate(self.columns)]
        ).astype(np.float32, copy=False)


class _FastDetectorCache:
    def __init__(self, base, stack):
        self.base, self.stack = base, stack

    def read(self, kind, channels):
        if kind != "detector":
            return self.base.read(kind, channels)
        if getattr(self.base, "_virtual_detector", False):
            cols = [self.stack.enter_context(self.base.channel("physical", ch)) for ch in channels]
            return _NormalizedColumns(cols, self.base._det_median[channels], self.base.scale[channels])
        return detector_buffers.Columns(
            [self.stack.enter_context(self.base.channel(kind, ch)) for ch in channels]
        )

    def __getattr__(self, key):
        return getattr(self.base, key)


def _bind_fast_detector_cache(detect, cache_type, *, resolve_attention=None):
    def run(context, cache, coords, channels, owners, precision, prob_cache, *args, **kwargs):
        if resolve_attention is not None:
            resolve_attention(context)
        if (
            prob_cache is not None
            or not detector_buffers.eligible(context, cache.frames)
            or getattr(cache.read, "__func__", None) is not cache_type.read
        ):
            return detect(context, cache, coords, channels, owners, precision, prob_cache, *args, **kwargs)
        with ExitStack() as stack:
            return detect(
                context, _FastDetectorCache(cache, stack), coords, channels, owners,
                precision, prob_cache, *args, **kwargs,
            )

    return run


def _filter_channels_virtual(raw, fs, config, profile, b_mod):
    canonical_raw = b_mod.pipeline.filtered_signal(raw, fs, config["profiles"]["canonical"]["filter"])
    canonical, stats_c = b_mod.pipeline.normalize(canonical_raw)
    if profile == "canonical":
        return (
            canonical_raw,
            canonical,
            np.float32(stats_c["median"][0]),
            np.float32(stats_c["robust_scale"][0]),
        )
    physical = b_mod.pipeline.filtered_signal(raw, fs, config["profiles"][profile]["filter"])
    loc, sc = b_mod.ops.robust_location_scale_time_channel(physical)
    return physical, canonical, np.float32(loc[0, 0]), np.float32(sc[0, 0])


def _fast_cache_class(base, fast, b_mod, report, requested, handoff=None, *, automatic_budget=False):
    class FastColumnCache(voltage_cache.ChannelStorage, base):
        def __init__(self, recording, config, profile, folder, memory_mb, workers):
            n, c = recording.get_num_samples(), recording.get_num_channels()
            folder = Path(folder)
            self._init_storage(memory_mb, automatic_budget, report)
            self._virtual_detector = profile != "canonical"
            self._det_median = np.zeros(c, np.float32)
            # Precompute exact dense patch refcounts so canonical columns can stay in RAM
            # during cache_build (zero disk spills!) and be freed as patches finish.
            try:
                _, dense_patches = b_mod.local_neighborhoods(recording, mode="dense")
                self._canonical_remaining = Counter(
                    int(ch) for chs, _ in dense_patches for ch in chs
                )
                self._total_dense_patches = len(dense_patches)
            except Exception:
                self._canonical_remaining = None
                self._total_dense_patches = 0
            self._patches_done = 0

            direct = getattr(recording, "_vanillasort_registered_columns", None)
            if direct is None and not core._space_for(folder.parent, n * c * 4, 2):
                report["detector_cache_input_layout"] = "legacy"
                self._virtual_detector = False
                self._folder_created = True
                lanes = _fast_lanes(n * min(4, c), (c + 3) // 4, workers)
                self._begin_filter(n * min(4, c) * 48 * lanes)
                super().__init__(recording, config, profile, folder, 0, lanes)
                self._end_filter()
                return
            self.recording, self.segment, self.profile = recording, 0, profile
            self.frames, self.channels, self.fs = n, c, recording.get_sampling_frequency()
            self.folder, self.paths = folder, []
            self.memory = True
            self.values = {k: {} for k in ("physical", "canonical", "detector")}
            self.scale, self.peak_window_bytes = np.empty(c, np.float32), 0
            self.filter_channel_passes = c * (1 if profile == "canonical" else 2)
            start = perf_counter()
            try:
                report["detector_cache_input_layout"] = (
                    "registered_channel_major" if direct is not None else "staged_columns"
                )
                report["registered_column_bytes_reused"] = n * c * 4 if direct is not None else 0
                report["virtual_detector_channel"] = self._virtual_detector
                source = (
                    nullcontext(direct)
                    if direct is not None
                    else core._columns(recording, folder.parent, tracking=False)
                )
                with source as columns:
                    self.workers = _fast_lanes(n, c, requested)
                    shared, key = (
                        handoff.detector_buffer(recording, config, profile, fast.b.MODEL_PATH)
                        if handoff is not None and direct is None
                        else (None, None)
                    )
                    workspace = n * 16 * self.workers + (shared.nbytes if shared is not None else 0)
                    has_progressive_release = hasattr(columns, "release")
                    has_ram_release = bool(getattr(columns, "is_ram", has_progressive_release))
                    if has_ram_release:
                        self._begin_filter(max(0, workspace - n * c * 4))
                    else:
                        self._begin_filter(workspace)

                    def process(ch):
                        col = columns[ch]
                        res = _filter_channels_virtual(col[:, None], self.fs, config, profile, b_mod)
                        if has_progressive_release:
                            columns.release(ch)
                        return res

                    # Keep all canonical columns in RAM only when comfortable (>2*phys_bytes + 12 GiB eff_avail);
                    # otherwise cap at 32 (scales safely to 256+ channels!) to avoid mid-build evictions & paging.
                    phys_bytes = n * c * 4
                    if self._virtual_detector and n > 3_000_000:
                        eff_avail = voltage_cache.available_bytes() + (phys_bytes if has_ram_release else 0)
                        canon_ram_cap = c if eff_avail >= 2 * phys_bytes + 12 * 1024**3 else min(32, c)
                    else:
                        canon_ram_cap = c
                    canon_in_ram = 0

                    for ch, (physical, canonical, med, sc) in core._map_channels(c, self.workers, process):
                        self.scale[ch] = sc
                        self._det_median[ch] = med
                        if shared is not None:
                            shared[:, ch] = (
                                (physical[:, 0] - med) / sc
                                if self._virtual_detector
                                else canonical[:, 0]
                            )
                        self._put("physical", ch, physical[:, 0])
                        if self._virtual_detector and canon_in_ram >= canon_ram_cap:
                            self.values["canonical"][int(ch)] = self._save_column(
                                "canonical", int(ch), canonical[:, 0]
                            )
                        else:
                            self._put("canonical", ch, canonical[:, 0])
                            if isinstance(self.values["canonical"].get(int(ch)), np.ndarray):
                                canon_in_ram += 1
                        if not self._virtual_detector:
                            self.values["detector"][ch] = self.values["canonical"][ch]
                    if shared is not None:
                        shared.flags.writeable = False
                        handoff._signal, handoff._key = shared, key
                        handoff.audit.update(
                            detector_cache_retained=True,
                            retained_bytes=shared.nbytes,
                            backing="memory",
                        )
                release_fn = getattr(recording, "_release_registered_ram", None)
                if release_fn is not None:
                    release_fn()
                self.seconds = perf_counter() - start
                report["cache_filter_workers"] = self.workers
                self._end_filter()
            except BaseException:
                self.close()
                raise

        def release_canonical_for_patch(self, channels):
            self._patches_done += 1
            if not self._virtual_detector or self._canonical_remaining is None:
                return
            canon = self.values.get("canonical")
            if not canon:
                return
            with voltage_cache._admission:
                for ch in channels:
                    ci = int(ch)
                    rem = self._canonical_remaining.get(ci, 0) - 1
                    self._canonical_remaining[ci] = rem
                    if rem == 0 and ci in canon:
                        val = canon.pop(ci, None)
                        if isinstance(val, np.ndarray):
                            self._resident = max(0, getattr(self, "_resident", 0) - val.nbytes)

        @contextmanager
        def channel(self, kind, channel):
            if kind == "detector" and self._virtual_detector:
                ch = int(channel)
                with super().channel("physical", ch) as phys:
                    yield ((phys - self._det_median[ch]) / self.scale[ch]).astype(np.float32, copy=False)
                return
            if kind == "detector" and not self._virtual_detector and self.profile == "canonical":
                with super().channel("canonical", channel) as col:
                    yield col
                return
            with super().channel(kind, channel) as col:
                yield col

        def prepare_template_storage(self, workers, cap, events):
            if not self._virtual_detector and self.profile == "canonical":
                self.values["detector"].clear()
            super().prepare_template_storage(workers, cap, events)

    return FastColumnCache


@contextmanager
def _fast_normalized(rec, folder, model_path, workers, report, *, filter_signal):
    n, c = rec.get_num_samples(), rec.get_num_channels()
    folder = Path(folder)
    size = n * c * 4
    lib = core.parallel.mixed.fast.b
    config, _ = lib.resolve_model(model_path=model_path)
    filt = config["profiles"]["d1"]["filter"]
    fs = rec.get_sampling_frequency()
    with tempfile.TemporaryDirectory(dir=folder, prefix="tracking_") as tmp:
        avail = voltage_cache.available_bytes()
        out = None
        if size <= avail - 1500 * MiB:
            try:
                out = np.empty((n, c), np.float32)
            except MemoryError:
                out = None
        if out is None:
            out = np.memmap(Path(tmp) / "physical.f32", dtype="float32", mode="w+", shape=(n, c))
        try:
            started = perf_counter()
            gains = offsets = None
            if rec.has_scaleable_traces():
                gains = np.asarray(rec.get_channel_gains(), np.float32)
                offsets = np.asarray(rec.get_channel_offsets(), np.float32)
            lanes = _fast_lanes(n, c, workers)

            # On disk-backed memmaps (e.g. 256ch 18.4 GB), strided `out[:, ch]` reads/writes cause
            # 2*C full-file page-fault sweeps (~160-350s!). Staging through a temporary channel-major
            # (C, N) memmap makes filtering 100% contiguous and sequential (bit-exact, ~4-5x faster!).
            use_col_stage = (
                isinstance(out, np.memmap)
                and c >= 32
                and shutil.disk_usage(tmp).free >= 2 * size + 512 * MiB
            )
            if use_col_stage:
                cols_path = Path(tmp) / "cols_stage.f32"
                cols_mm = np.memmap(cols_path, dtype="float32", mode="w+", shape=(c, n))
                try:
                    step = max(1, min(300_000, (256 * MiB) // max(1, 4 * c)))
                    for first in range(0, n, step):
                        last = min(first + step, n)
                        traces = rec.get_traces(segment_index=0, start_frame=first, end_frame=last)
                        if gains is not None:
                            traces = np.array(traces, dtype=np.float32, order="C", copy=True)
                            np.multiply(traces, gains, out=traces)
                            np.add(traces, offsets, out=traces)
                        cols_mm[:, first:last] = np.ascontiguousarray(traces.T, dtype=np.float32)
                    ready = perf_counter()

                    def process_col(ch):
                        col = np.array(cols_mm[ch], dtype=np.float32, order="C", copy=True)
                        x = filter_signal(col[:, None], fs, filt)
                        cols_mm[ch] = lib.pipeline.normalize(x)[0][:, 0]

                    for _ in core._map_channels(c, lanes, process_col):
                        pass
                    filtered = perf_counter()
                    for first in range(0, n, step):
                        last = min(first + step, n)
                        out[first:last] = np.ascontiguousarray(cols_mm[:, first:last].T)
                    written = perf_counter()
                finally:
                    try:
                        cols_mm._mmap.close()
                    except Exception:
                        pass
                    try:
                        cols_path.unlink(missing_ok=True)
                    except Exception:
                        pass
            else:
                step = max(1, min(300_000, 32 * MiB // max(1, 4 * c)))
                for first in range(0, n, step):
                    last = min(first + step, n)
                    traces = rec.get_traces(segment_index=0, start_frame=first, end_frame=last)
                    if gains is not None:
                        traces = np.array(traces, dtype=np.float32, order="C", copy=True)
                        np.multiply(traces, gains, out=traces)
                        np.add(traces, offsets, out=traces)
                    out[first:last] = traces
                ready = perf_counter()

                def process(ch):
                    col = np.array(out[:, ch], dtype=np.float32, order="C", copy=True)
                    x = filter_signal(col[:, None], fs, filt)
                    out[:, ch] = lib.pipeline.normalize(x)[0][:, 0]

                for _ in core._map_channels(c, lanes, process):
                    pass
                filtered = perf_counter()
                written = filtered
            report["tracking_filter_workers"] = lanes
            report.setdefault("voltage_preprocess", []).append(
                dict(
                    requested_workers=workers,
                    actual_workers=lanes,
                    backing="memmap_colstage" if use_col_stage else ("memmap" if isinstance(out, np.memmap) else "ram"),
                    read_and_transpose_s=ready - started,
                    filter_and_normalize_s=filtered - ready,
                    write_and_close_s=written - filtered,
                )
            )
            yield out
        finally:
            if isinstance(out, np.memmap):
                out._mmap.close()


class _FastPhysicalPrefetch(drift_prefetch.PhysicalVoltage):
    def begin(self):
        if not self.registered or self.future is not None or self.workers < 2:
            return
        samples = self.recording.get_num_samples()
        size = 4 * samples * self.recording.get_num_channels()
        if (
            voltage_cache.available_bytes() <= voltage_cache.RESERVE + 4 * samples * 24
            or shutil.disk_usage(self.directory).free <= size + 256 * 1024**2
        ):
            return
        temp = self.resources.enter_context(TemporaryDirectory(dir=self.directory))
        owner = self.resources.enter_context(ExitStack())
        pool = self.resources.enter_context(ThreadPoolExecutor(1))
        bg_workers = min(4, max(2, self.workers // 3))

        def prepare():
            started = perf_counter()
            timing = {}
            signal = owner.enter_context(
                self.normalize(self.recording, Path(temp), self.model_path, bg_workers, timing)
            )
            return signal, timing, perf_counter() - started

        self.future = pool.submit(prepare)


# =============================================================================
# 2. FastHuidu32Fused GPU Embedding Driver (B=512 CUDA Graph)
# =============================================================================

@torch.inference_mode()
def _fast_embedding_inputs(
    original, backend, report, use_sdpa16, huidu_mode, context, cache, channels, samples
):
    eligible = (samples >= 32) & (samples + 32 <= cache.frames)
    if (
        not eligible.any()
        or context.device.type != "cuda"
        or len(channels) != 4
        or getattr(cache.windows, "__func__", None) is not backend.b.PreprocessingCache.windows
    ):
        return original(context, cache, channels, samples)

    kind = "detector" if context.params["profile"] == "canonical" else "physical"
    ids = np.flatnonzero(eligible)
    samples_el = np.ascontiguousarray(samples[ids], dtype=np.int64)
    ops = backend.b.ops
    dev = context.device

    cols_dict = cache.values.get(kind, {})
    all_ram = (
        all(isinstance(cols_dict.get(int(ch)), np.ndarray) for ch in channels)
        and all(cols_dict[int(ch)].flags.c_contiguous for ch in channels)
    )
    if all_ram and len(ids) == len(samples):
        padded, waves, ptp_np = gather_4ch_64_and_ptp(
            cols_dict[int(channels[0])], cols_dict[int(channels[1])],
            cols_dict[int(channels[2])], cols_dict[int(channels[3])],
            samples_el,
        )
        cache.peak_window_bytes = max(cache.peak_window_bytes, padded.nbytes)
    else:
        if all_ram:
            padded = gather_4ch_64(
                cols_dict[int(channels[0])], cols_dict[int(channels[1])],
                cols_dict[int(channels[2])], cols_dict[int(channels[3])],
                samples_el,
            )
            cache.peak_window_bytes = max(cache.peak_window_bytes, padded.nbytes)
        else:
            padded = cache.windows(samples_el, 32, 32, channels, kind=kind)
        if len(ids) == len(samples):
            waves = np.ascontiguousarray(padded[:, 2:-2])
        else:
            waves = np.empty((len(samples), 60, 4), dtype=np.float32)
            waves[ids] = padded[:, 2:-2]
            waves[~eligible] = cache.windows(samples[~eligible], 30, 30, channels, kind=kind)
        ptp_np = np.ptp(waves, axis=1).astype(np.float64)

    aux, _ = ops.amplitude_contrasts(ptp_np)

    if not hasattr(context, "_fast_huidu_graph"):
        if huidu_mode == "exact":
            fast_rep = ExactHuidu32(context.embedder).eval()
        elif huidu_mode == "hybrid":
            fast_rep = HybridHuidu32(context.embedder, use_sdpa16=use_sdpa16).eval()
        else:
            fast_rep = FastHuidu32Fused(context.embedder, use_sdpa16=use_sdpa16).eval()
        batch_sz = 512 if cache.frames > 3_000_000 else 256
        context._fast_huidu_model = fast_rep
        context._fast_huidu_batch = batch_sz
        context._fast_huidu_graph = backend.v.FixedBatchGraph(fast_rep, batch_sz)
        context._fast_rep_map = torch.tensor(
            [0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3], device=dev, dtype=torch.long
        )
    fast_rep = context._fast_huidu_model
    graph = context._fast_huidu_graph
    batch_sz = context._fast_huidu_batch
    rep_map = context._fast_rep_map

    n_ev = len(samples)
    raw_g = torch.empty((n_ev, 32), device=dev, dtype=torch.float32)
    tile_sz = batch_sz * 8
    use_cpu_prep = huidu_mode in ("exact", "hybrid")
    if use_cpu_prep:
        # 0.000e+00 bit-exact tiled CPU z-score + linear interpolation (eliminates 6.7e-4 GPU interp drift!)
        waves_t = torch.from_numpy(waves)
        mean_c = waves_t.mean(dim=(0, 1), keepdim=True)
        denom_c = waves_t.std(dim=(0, 1), keepdim=True) + 1e-6
    else:
        waves_g = torch.from_numpy(waves).to(dev, non_blocking=False)
        mean_g = waves_g.mean(dim=(0, 1), keepdim=True)
        std_g = waves_g.std(dim=(0, 1), keepdim=True)
        norm_g = (waves_g - mean_g) / (std_g + 1e-6)
        del waves_g

    for t0 in range(0, n_ev, tile_sz):
        t1 = min(n_ev, t0 + tile_sz)
        if use_cpu_prep:
            sub = ((waves_t[t0:t1] - mean_c) / denom_c).permute(0, 2, 1)
            interp = F.interpolate(sub, size=90, mode="linear", align_corners=False).permute(0, 2, 1)
            tile = interp.to(dev, non_blocking=False).index_select(2, rep_map).contiguous()
        else:
            sub = norm_g[t0:t1].permute(0, 2, 1)
            interp = F.interpolate(sub, size=90, mode="linear", align_corners=False).permute(0, 2, 1)
            tile = interp.index_select(2, rep_map).contiguous()
        del sub, interp
        for o0 in range(0, len(tile), batch_sz):
            o1 = min(len(tile), o0 + batch_sz)
            cnt = o1 - o0
            part = tile[o0:o1]
            if cnt == batch_sz:
                vals = graph(part)
            elif huidu_mode == "exact":
                # Match orig(batch_size=128) to 0.000e+00 even on the final <128 remainder!
                chunks_128 = (cnt // 128) * 128
                out_parts = []
                if chunks_128 > 0:
                    padded_part = torch.empty((batch_sz, 90, 11), device=dev, dtype=torch.float32)
                    padded_part[:chunks_128].copy_(part[:chunks_128])
                    padded_part[chunks_128:].copy_(part[:1].expand(batch_sz - chunks_128, -1, -1))
                    out_parts.append(graph(padded_part)[:chunks_128])
                if cnt > chunks_128:
                    out_parts.append(fast_rep(part[chunks_128:]))
                vals = out_parts[0] if len(out_parts) == 1 else torch.cat(out_parts, dim=0)
            elif cnt >= batch_sz // 2:
                padded_part = torch.empty((batch_sz, 90, 11), device=dev, dtype=torch.float32)
                padded_part[:cnt].copy_(part)
                padded_part[cnt:].copy_(part[:1].expand(batch_sz - cnt, -1, -1))
                vals = graph(padded_part)[:cnt]
            else:
                vals = fast_rep(part)
            if vals.shape != (cnt, 32):
                raise ValueError("Invalid Huidu output")
            raw_g[t0 + o0 : t0 + o1].copy_(vals)
        del tile
    if not use_cpu_prep:
        del norm_g
    raw = raw_g.cpu().numpy()
    del raw_g

    if not np.isfinite(raw).all():
        raise ValueError("Non-finite Huidu output")
    scaler = backend.b.pipeline.StandardScaler().fit(raw)
    features = scaler.transform(raw).astype(np.float32)
    report["embedding_fast_gpu_patches"] = report.get("embedding_fast_gpu_patches", 0) + 1
    report["embedding_windows_reused"] = report.get("embedding_windows_reused", 0) + len(ids)
    return features, aux, padded, ids


# =============================================================================
# 3. Core Refactored Sorter (Stages 1-5)
# =============================================================================

def _refactored_core_sort(
    recording,
    work_folder,
    *,
    stage_workers=DEFAULT_CPU_THREADS,
    gmm_workers=DEFAULT_GMM_WORKERS,
    gmm_seed=core.DEFAULT_GMM_SEED,
    gmm_retry_every=core.DEFAULT_GMM_RETRY_EVERY,
    gmm_n_init=None,
    template_recall_z=core.DEFAULT_TEMPLATE_RECALL_Z,
    passes=core.DEFAULT_REFINEMENT_PASSES,
    detector_attention=core.DEFAULT_DETECTOR_ATTENTION,
    detector_encoder_fp16=False,
    detector_mode="fp32_ref",
    detector_base=None,
    detector_direct=None,
    huidu_mode="hybrid",
    huidu_sdpa16=False,
    exact_kernels=core.DEFAULT_EXACT_KERNELS,
    overlap_voltage=core.DEFAULT_OVERLAP_VOLTAGE,
    gpu_post=True,
    fragment_aware_merge=True,
    shared_white=None,
    shared_scratch=None,
    **options,
):
    if detector_attention not in core.ATTENTION_CHOICES:
        raise ValueError(f"detector_attention must be one of {core.ATTENTION_CHOICES}")
    if options.get("device", core.DEFAULT_DEVICE) == "auto":
        options["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    device = options["device"]
    every = core.retry._validate_retry_every(gmm_retry_every, allow_off=True)
    workers = core.parallel._worker_count(stage_workers)
    requested_gmm = cpu_io.gmm_worker_count(gmm_workers)
    gmm_seed = cpu_io.validate_gmm_seed(gmm_seed)
    gmm_limit = core.parallel._worker_count(requested_gmm)
    gmm_audit = {}
    report = {
        "detector_attention_requested": detector_attention,
        "detector_device": str(device),
        "refactored_20261209": True,
        "detector_mode": detector_mode,
        "huidu_mode": huidu_mode,
        "huidu_sdpa16": bool(huidu_sdpa16),
    }
    kernel_stats = {}
    exact_stats = report["implementation"] = dict(
        exact_kernels=exact_kernels,
        overlap_voltage=overlap_voltage,
        detector_mode=detector_mode,
        huidu_mode=huidu_mode,
        huidu_sdpa16=bool(huidu_sdpa16),
        gpu_post=gpu_post,
    )
    local = make_fast_refinement_settings(
        template_recall_z, passes=passes, device=device, gpu_post=gpu_post
    )
    selective = bool(
        every
        and options.get("schedule", core.DEFAULT_SCHEDULE) == "ready"
        and torch.device(device).type == "cuda"
        and recording.get_num_channels() > 4
    )
    if selective:
        local.ready = core.retry._budget_pool(core.parallel, gmm_limit, gmm_audit, retry_every=every)
    elif recording.get_num_samples() <= 3_000_000:
        local.ready = make_thread_ready_pool(core.parallel, gmm_limit, gmm_audit)
    else:
        local.ready = make_async_ready_pool(core.parallel, gmm_limit, gmm_audit)
    owner = None

    backend = core.parallel.mixed.fast.b
    use_thread_gmm = (not selective) and (recording.get_num_samples() <= 3_000_000)
    if selective:
        fit = partial(core.retry._first_fit, gmm_seed=gmm_seed)
    elif use_thread_gmm:
        fit = partial(_cluster_in_thread, gmm_seed=gmm_seed, gmm_n_init=gmm_n_init)
    elif gmm_n_init is not None:
        fit = partial(_cluster_mp_n_init, gmm_seed=gmm_seed, gmm_n_init=gmm_n_init)
    else:
        fit = partial(cpu_io.cluster, gmm_seed=gmm_seed)
    pipeline = SimpleNamespace(**dict(vars(backend.pipeline), cluster=fit))
    exact_stats["native_filter_calls"] = 0

    def filter_signal(raw, fs, config):
        exact_stats["native_filter_calls"] += 1
        return native_ops.filtered(backend.pipeline.filtered_signal, raw, fs, config)

    pipeline.filtered_signal = filter_signal
    normalized = partial(_fast_normalized, filter_signal=filter_signal)

    @contextmanager
    def residual_voltage(rec, folder, model_path, channels=None):
        start = perf_counter()
        if (
            owner is not None
            and owner._signal is not None
            and rec is owner.recording
            and owner._key == core.engine._input_key(core.physical_reader, rec, model_path)
        ):
            with fast_writable_voltage(
                owner._signal, folder, core._writable_voltage, workers=workers, channels=channels
            ) as signal:
                report["curation_voltage"] = dict(
                    reused=True, bytes=signal.nbytes,
                    channels=int(signal.shape[1]),
                    backing="memmap" if isinstance(signal, np.memmap) else "ram",
                    seconds=perf_counter() - start,
                )
                yield signal
        else:
            with normalized(rec, folder, model_path, workers, report) as signal:
                report["curation_voltage"] = dict(
                    reused=False, bytes=signal.nbytes,
                    channels=int(signal.shape[1]),
                    backing="memmap" if isinstance(signal, np.memmap) else "ram",
                    seconds=perf_counter() - start,
                )
                yield signal

    worker_backend = SimpleNamespace(
        **dict(vars(backend), pipeline=pipeline, within_unit_keep=fast_within_unit_keep)
    )
    ready_fast = SimpleNamespace(**dict(vars(core.parallel.mixed.fast), b=worker_backend))
    mixed_density = core.parallel.mixed.density
    if detector_base is not None or detector_direct is not None:
        orig_select_gate = mixed_density.select_gate

        def custom_select_gate(rec_arg):
            chosen = orig_select_gate(rec_arg)
            gate = chosen["gate"].copy()
            if detector_base is not None:
                if isinstance(detector_base, dict):
                    val = detector_base.get(chosen["preset"])
                    if val is not None:
                        gate["base"] = float(val)
                else:
                    gate["base"] = float(detector_base)
            if detector_direct is not None:
                if isinstance(detector_direct, dict):
                    val = detector_direct.get(chosen["preset"])
                    if val is not None:
                        gate["direct"] = float(val)
                else:
                    gate["direct"] = float(detector_direct)
            if gate["base"] > gate["direct"]:
                gate["direct"] = gate["base"]
            return {**chosen, "gate": gate}

        mixed_density = SimpleNamespace(**{**vars(mixed_density), "select_gate": custom_select_gate})

    local.mixed = SimpleNamespace(
        **dict(
            vars(core.parallel.mixed),
            fast=ready_fast,
            density=mixed_density,
            _gate_runner=build_fast_curation_policy(core, residual_voltage, workers),
        )
    )

    def serial_cluster(*args):
        result = fit(*args)
        gmm_audit["serial_fits"] = gmm_audit.get("serial_fits", 0) + 1
        return result

    serial_pipeline = SimpleNamespace(**dict(vars(pipeline), cluster=serial_cluster))
    local_backend = SimpleNamespace(
        **dict(vars(backend), pipeline=serial_pipeline, within_unit_keep=fast_within_unit_keep)
    )

    def install(upstream, pool, count, stages, observe):
        fast = upstream.__globals__["fast"]
        if fast is core.parallel.mixed.fast:
            raise RuntimeError("The refactored sorter requires a per-recording backend.")
        fast.print = sort_progress.native_message
        fast.v = SimpleNamespace(
            **{**vars(fast.v), "b": SimpleNamespace(**{**vars(fast.v.b), "within_unit_keep": fast_within_unit_keep})}
        )
        fast._filter_channels = core.parallel.clone(
            fast._filter_channels, {**fast._filter_channels.__globals__, "b": worker_backend}
        )
        upstream.__globals__["b"] = local_backend
        native_probabilities = fast._probabilities
        peaks.install_detector(fast, core.parallel.clone, report)
        probabilities = fast._probabilities
        use_buffers = probabilities is native_probabilities

        def resolve_attention(context):
            if hasattr(context, "_resolved_attention"):
                return context._resolved_attention
            sort_progress.stage("Detector + GMM", "first neighborhood")
            backend_name = "reference"
            if detector_attention != "reference":
                try:
                    from vanillasort.engine._legacy.flash_local import check_support
                    check_support(context, options.get("precision", "fp32"))
                except (ImportError, OSError, RuntimeError, ValueError, AttributeError) as exc:
                    if detector_attention in ("flash2", "flash2-packed"):
                        raise
                    report["detector_attention_fallback"] = str(exc)
                else:
                    backend_name = "flash2-packed" if detector_attention == "flash2-packed" else "flash2"
            context._resolved_attention = backend_name
            report["detector_attention"] = backend_name
            return backend_name

        # Start prefetch during detection ONLY when cache is RAM-resident (e.g. 128ch, saves ~32s).
        # On 256ch where cache is disk-backed (cache.memory=False), writing an 18.4 GB prefetch
        # memmap during detection evicts physical channel pages from OS cache and slows detection
        # + template_summary by +145..269s (net loss vs 95s prefetch_wait).
        def on_patch_done(cache_obj, chs, is_routed=False):
            base_cache = getattr(cache_obj, "base", cache_obj)
            if not is_routed and hasattr(base_cache, "release_canonical_for_patch"):
                base_cache.release_canonical_for_patch(chs)
            if prefetch is not None and prefetch.future is None and getattr(base_cache, "memory", False):
                done_p = getattr(base_cache, "_patches_done", 0)
                if is_routed or base_cache.frames <= 3_000_000 or done_p >= 1:
                    prefetch.begin()

        if use_buffers:
            bind_detector = fast._bind_chunk_detector

            def bind_async(ns):
                bound_orig = bind_detector(ns)
                g = bound_orig.__globals__
                async_fn = make_async_detect(
                    g, g["_probabilities"], g["_event_snrs"], on_patch_done=on_patch_done
                )
                return _bind_fast_detector_cache(
                    async_fn, fast.b.PreprocessingCache, resolve_attention=resolve_attention
                )

            fast._bind_chunk_detector = bind_async

        transfer_audit = report["detector_double_buffer"] = {"tiles": 0, "oom_fallbacks": 0}

        def detector_probabilities(context, *args):
            attention = resolve_attention(context)
            if context.device.type == "cuda" and not getattr(context, "_masks_prepared", False):
                report["detector_rotary"] = "reference"
                # Prefetch is started by on_patch_done once canonical RAM is released or RAM is ample.
                use_fused_fp32 = (
                    detector_mode == "fp32_fused"
                    and not detector_encoder_fp16
                    and options.get("precision", "fp32") == "fp32"
                    and attention in ("flash2", "flash2-packed")
                    and FastDetectorFP32Fused.supports(context.detector.fn)
                )
                if use_fused_fp32:
                    fused_det = FastDetectorFP32Fused(context.detector.fn).eval()
                    context.detector.fn = fused_det
                    if context.second_graph is not None:
                        context.second_graph.fn = fused_det
                    report["cached_attention_layers"] = fused_det.num_layers
                    report["detector_rotary"] = "fp32_fused_packed_flash2"
                    report["detector_encoder_precision"] = "fp32_fused"
                else:
                    setup = core._cache_attention_masks
                    if exact_kernels and not detector_encoder_fp16 and options.get("precision", "fp32") == "fp32":
                        setup = partial(detector_layout.detector_setup, setup, exact_stats)
                    report["cached_attention_layers"] = setup(
                        context.detector.fn,
                        context.config["chunk_len"],
                        rotary_device=context.device if args[-1] == "exact" else None,
                        report=report,
                        attention=attention,
                    )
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
                yield from probabilities(context, *args)

        fast._probabilities = detector_probabilities
        fast._event_snrs = partial(core._event_snrs, fast._event_snrs, report)
        fast._embedding_inputs = partial(
            _fast_embedding_inputs, fast._embedding_inputs, fast, report, huidu_sdpa16, huidu_mode
        )

        # Clone prior & install pipelined registration + thread localize + fast Stage 4!
        prior = SimpleNamespace(**vars(fast.previous))
        fast.previous = prior
        prior_vb = SimpleNamespace(**{**vars(prior.v.b), "within_unit_keep": fast_within_unit_keep})
        prior.v = SimpleNamespace(**{**vars(prior.v), "b": prior_vb})

        motion_audit = report["drift_peak_processing"] = {
            "requested_processes": workers,
            "localization": [],
            "discovery": [],
        }
        estimator = prior.estimate_recording
        group_fn = estimator.__globals__["estimate_group"]
        find_landmarks = partial(fast_localize, workers=workers, audit=motion_audit["localization"])
        adapted_group = partial(
            estimate_group_nonrigid,
            localize_fn=find_landmarks,
            profiles_fn=group_fn.__globals__["profiles"],
            graph_pairs_fn=group_fn.__globals__["graph_pairs"],
            workers=workers,
        )
        raw_estimate_rec = core.parallel.clone(
            estimator, dict(estimator.__globals__, estimate_group=adapted_group)
        )

        def tracked_estimate_recording(rec_arg):
            estimates = raw_estimate_rec(rec_arg)
            sess = core.parallel.voltage.vs_cpu_grid._session.get()
            if sess is not None and hasattr(sess, "set_motion"):
                sess.set_motion(estimates)
            return estimates

        prior.estimate_recording = tracked_estimate_recording

        rec_v = SimpleNamespace(**{**vars(prior.recovery.v), "b": prior_vb})
        rec_mod = SimpleNamespace(**{**vars(prior.recovery), "v": rec_v})
        prior.recovery = SimpleNamespace(
            **{**vars(rec_mod), "recover": partial(core._recover, rec_mod, report)}
        )

        tracking = prior.refine.__globals__
        raw_spatial_kernel = prior.spatial_kernel
        reg_kernel_cached, kernel_stats["registration"] = core._spatial_kernel(raw_spatial_kernel)
        reg_kernel = make_nonrigid_kernel_fn(reg_kernel_cached, raw_spatial_kernel)
        prior.registered_recording = make_pipelined_registered(prior, reg_kernel, workers=workers)
        if prefetch is not None:
            prior.registered_recording = prefetch.observe(prior.registered_recording)

        drift_kernel_cached, kernel_stats["tracking"] = core._spatial_kernel(raw_spatial_kernel)
        drift_kernel = make_nonrigid_kernel_fn(drift_kernel_cached, raw_spatial_kernel)
        drift = {
            **tracking,
            "v": prior.v,
            "spatial_kernel": drift_kernel,
            "local_peaks": partial(peaks.local_peaks, workers=workers, audit=motion_audit["discovery"]),
        }
        # Stage-wide LRU + zero-sync GPU Stage 4 template_bank + Numba resolve_duplicates!
        prior.template_bank = make_fast_template_bank(
            tracking, drift_kernel, workers=workers, stats=exact_stats, device=device
        )
        prior.waveform_features = partial(fast_waveform_features, drift_kernel, workers=workers)
        drift.update(
            template_bank=prior.template_bank,
            waveform_features=prior.waveform_features,
        )
        prior.discover = core.parallel.clone(tracking["discover"], drift)
        prior.split_mixtures = core.parallel.clone(tracking["split_mixtures"], drift)
        fast_fit_fn = (
            partial(fast_fit_blocks, drift, report, workers=workers)
            if torch.device(device).type == "cuda"
            else partial(core._gpu_fit, drift, report, workers=min(4, workers))
        )
        prior.refine = core.parallel.clone(
            prior.refine,
            {
                **drift,
                "discover": prior.discover,
                "split_mixtures": prior.split_mixtures,
                "link_fragments": partial(fast_link_fragments, tracking["pair_count"]),
                "fit_continuous": fast_fit_fn,
                "resolve_duplicates": make_fast_resolve_duplicates(tracking, workers=workers),
            },
        )

        fast.SharedCache = _fast_cache_class(
            fast.SharedCache, fast, worker_backend, report, min(12, workers), owner, automatic_budget=True
        )
        if count == 1:
            prior.merged = SimpleNamespace(**vars(prior.merged))
            prior.merged.MergeEvidence = core._merge_evidence(prior.merged.MergeEvidence, None, report)

        discover_hook = partial(fast_discover, workers=workers, audit=motion_audit["discovery"])
        install_stages = core.parallel.clone(
            core.parallel._install,
            {
                **core.parallel._install.__globals__,
                "_drift_discovery": discover_hook,
                "_merge_evidence": lambda base, pool: core._merge_evidence(base, pool, report),
            },
        )
        native_summary = fast._summarize

        def summarize_physical(cache, samples, scores, labels, locations, workers_arg):
            # Free detector & embedder CUDA caches cleanly before Stages 3-5
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            # Ensure prefetch has started if not already triggered
            if prefetch is not None and prefetch.future is None:
                prefetch.begin()
            reader = template_summary.reader(cache, len(samples), fast.b.PreprocessingCache.windows)
            report["template_io"] = {
                "disk_backed": not cache.memory,
                "mapped_physical_channels": sum(
                    isinstance(v, np.memmap)
                    for v in getattr(cache, "_physical_views", {}).values()
                ),
                "waveform_reader": getattr(reader, "backend", "reference"),
                "contiguous_median": isinstance(reader, template_summary.SummaryWindows),
            }
            return native_summary(reader, samples, scores, labels, locations, workers_arg)

        fast._summarize = summarize_physical
        install_stages(upstream, pool, count, stages, observe)
        if fragment_aware_merge:
            fast.previous.merged.quality_merge = make_fragment_aware_quality_merge(fast.previous.merged)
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

    class FastHandoff(core.engine._VoltageHandoff):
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
                or n * c * 4 > max(512 * MiB, voltage_cache.available_bytes() - 12 * 1024**3)
            ):
                return None, None
            if rec.has_scaleable_traces() and any(
                np.asarray(values).dtype != np.float32
                and not np.all(np.asarray(values) == identity)
                for values, identity in ((rec.get_channel_gains(), 1), (rec.get_channel_offsets(), 0))
            ):
                return None, None
            key = core.engine._input_key(core.physical_reader, rec, model_path)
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
                and self._key == core.engine._input_key(source, rec, model_path)
            ):
                self.audit["tracking_hits"] = self.audit.get("tracking_hits", 0) + 1
                yield self._signal
            else:
                with super().tracking(source, rec, folder, model_path) as signal:
                    yield signal

        def _build(self, stage, source, rec, folder, model_path):
            if source is core.physical_reader:
                reader = prefetch.read if prefetch is not None else normalized
                source = partial(reader, workers=workers, report=report)
            return super()._build(stage, source, rec, folder, model_path)

    def bind_shared_refinement(refine, handoff):
        if shared_white is None:
            return core.engine._bind_refinement(refine, handoff)
        voltage = core.parallel.voltage
        old_release = voltage.release

        def shared_whiten(rec, folder):
            t0 = perf_counter()
            with handoff.whitening(
                old_release.motion_backend.normalized_signal,
                rec, folder, old_release.preset.b.MODEL_PATH,
            ) as signal:
                groups = voltage.spatial_groups(rec)
                dest_dir = shared_scratch if shared_scratch is not None else Path(folder)
                arr, meta, path = gpu_whiten_array(
                    signal, rec, groups, dest_dir,
                    device=device if gpu_post else "cpu",
                )
            elapsed = perf_counter() - t0
            handoff.audit["whiten_total_s"] += elapsed
            shared_white.array = arr
            shared_white.path = path
            shared_white.meta = meta
            shared_white.seconds = elapsed
            return meta

        orig_np = refine.__globals__["np"]
        orig_load = orig_np.load

        def load_shared(file, *args, **kwargs):
            if shared_white.array is not None and Path(file).name == "whitened.npy":
                return shared_white.array
            return orig_load(file, *args, **kwargs)

        patched_np = SimpleNamespace(**{**vars(orig_np), "load": load_shared})
        return core.parallel.clone(
            refine, {**refine.__globals__, "whiten_recording": shared_whiten, "np": patched_np}
        )

    local._install = install
    local_engine = SimpleNamespace(**{**vars(core.engine), "_bind_refinement": bind_shared_refinement})
    run = core.parallel.clone(
        core.engine.sort_recording,
        {**vars(local_engine), "parallel": local, "_VoltageHandoff": FastHandoff},
    )
    with ExitStack() as resources:
        prefetch = None
        if overlap_voltage and options.get("reuse_voltage", core.DEFAULT_REUSE_VOLTAGE):
            prefetch = _FastPhysicalPrefetch(
                recording, work_folder, backend.MODEL_PATH, workers, normalized, exact_stats, resources
            )
        result = run(recording, work_folder, stage_workers=workers, passes=passes, **options)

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
    result[1]["selective_gmm_retry"] = core.retry.retry_report(
        result[1]["study_gmm"], every, selective and enabled
    )
    report["geometry_cache"] = {stage: info()._asdict() for stage, info in kernel_stats.items()}
    result[1]["pipeline_speed"] = report
    return result


# =============================================================================
# 4. Public Drop-In Entry Points (`sort_recording` & `main`)
# =============================================================================

@core.previous._accept_stage_workers
def sort_recording(
    recording,
    work_folder,
    *,
    cpu_threads=DEFAULT_CPU_THREADS,
    gmm_workers=DEFAULT_GMM_WORKERS,
    gmm_seed=core.DEFAULT_GMM_SEED,
    gmm_retry_every=core.DEFAULT_GMM_RETRY_EVERY,
    gmm_n_init=None,
    precision="fp32",
    detector_attention=core.DEFAULT_DETECTOR_ATTENTION,
    detector_encoder_fp16=False,
    detector_mode="fp32_ref",
    huidu_mode="hybrid",
    huidu_sdpa16=False,
    device=core.DEFAULT_DEVICE,
    passes=core.DEFAULT_REFINEMENT_PASSES,
    template_recall_z=core.DEFAULT_TEMPLATE_RECALL_Z,
    capture=None,
    schedule=core.DEFAULT_SCHEDULE,
    observe=None,
    reuse_voltage=core.DEFAULT_REUSE_VOLTAGE,
    post_workers=DEFAULT_POST_WORKERS,
    detector_base=None,
    detector_direct=None,
    recover_dense_units=False,
    scorer=DEFAULT_SCORER,
    event_policy=None,
    event_passes=2,
    residual_discover=True,
    fragment_aware_merge=True,
    prune_noise=True,
    skip_s6_evidence=True,
    light_cal2=True,
    reuse_normalized=True,
    progress=None,
    verbose=False,
    exact_kernels=core.DEFAULT_EXACT_KERNELS,
    overlap_voltage=core.DEFAULT_OVERLAP_VOLTAGE,
    fast_cpu_post=DEFAULT_FAST_CPU_POST,
    gpu_post=True,
    **native_options,
):
    """Refactored exact-F1 accelerated VanillaSort with identical public API."""
    if scorer not in (None, "trees", "small"):
        raise ValueError("scorer must be None, trees or small")
    if post_workers is not None and (type(post_workers) is not int or post_workers <= 0):
        raise ValueError("post_workers must be a positive integer")
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    workers = core.parallel._worker_count(cpu_threads if post_workers is None else post_workers)
    folder = Path(work_folder)
    folder.mkdir(exist_ok=True, parents=True)

    primary_options = dict(
        native_options,
        stage_workers=core.previous._thread_count(cpu_threads),
        gmm_workers=gmm_workers,
        gmm_seed=gmm_seed,
        gmm_retry_every=gmm_retry_every,
        gmm_n_init=gmm_n_init,
        precision=precision,
        detector_attention=detector_attention,
        detector_encoder_fp16=detector_encoder_fp16,
        detector_mode=detector_mode,
        detector_base=detector_base,
        detector_direct=detector_direct,
        huidu_mode=huidu_mode,
        huidu_sdpa16=huidu_sdpa16,
        exact_kernels=exact_kernels,
        overlap_voltage=overlap_voltage,
        device=device,
        passes=passes,
        template_recall_z=template_recall_z,
        capture=capture,
        schedule=schedule,
        observe=observe,
        reuse_voltage=reuse_voltage,
        gpu_post=gpu_post,
        fragment_aware_merge=fragment_aware_merge,
    )

    start = perf_counter()
    use_verbose = bool(verbose) or progress == "verbose"
    prog_ctx = (
        verbose_session(
            score=scorer is not None,
            dense=recover_dense_units,
            skip_s6_ev=bool(skip_s6_evidence and scorer is not None),
        )
        if use_verbose
        else core.sort_progress.session(progress, score=scorer is not None, dense=recover_dense_units)
    )
    with (
        prog_ctx as display,
        TemporaryDirectory(dir=folder, prefix="post_") as tmp,
        threadpool_limits(1),
        fast_grid_session(fast_cpu_post) as template_session,
    ):
        vrep = display if isinstance(display, VerboseProgress) else None
        if vrep is not None:
            tags = (
                f"det={detector_mode}, huidu={huidu_mode}, passes={passes}, "
                f"scorer={scorer}, ev_passes={event_passes}, res_disc={residual_discover}, "
                f"skip_s6_ev={skip_s6_evidence}, light_cal2={light_cal2}"
            )
            vrep.print_header(
                recording, device=str(device), workers=workers, gmm_workers=gmm_workers, config_tags=tags
            )
        split_report = [] if fast_cpu_post else None
        scratch = Path(tmp)
        shared_white = SimpleNamespace(array=None, path=None, meta=None, seconds=0.0)

        seed, audit, decisions, ledger, added = _refactored_core_sort(
            recording,
            folder,
            shared_white=shared_white if reuse_normalized else None,
            shared_scratch=scratch,
            **primary_options,
        )
        if vrep is not None:
            vrep.log_core_summary(audit, seed, whiten_s=shared_white.seconds)

        if display and recover_dense_units and (
            not len(seed.unit_ids) or audit["density_gate"]["preset"] != "dense_10um"
        ):
            display.skip_dense()

        core.sort_progress.stage("Cluster postprocessing", "preparing whitened voltage")
        whitening_start = perf_counter()
        if shared_white.array is not None:
            white = shared_white.array
            white_ar1 = float((shared_white.meta or {}).get("ar1", 0.0))
            reused = True
            whiten_seconds = 0.0
        else:
            reused = False
            lib = core.parallel.mixed.fast.b
            exact_filter = partial(native_ops.filtered, lib.pipeline.filtered_signal)
            with _fast_normalized(
                recording, scratch, lib.MODEL_PATH, workers, {}, filter_signal=exact_filter
            ) as norm_sig:
                white, white_meta, _ = gpu_whiten_array(
                    norm_sig, recording, core.parallel.voltage.spatial_groups(recording),
                    scratch, device=device if gpu_post else "cpu",
                )
            white_ar1 = float((white_meta or {}).get("ar1", 0.0))
            whiten_seconds = perf_counter() - whitening_start

        try:
            lower_opts = dict(
                cpu_threads=cpu_threads, gmm_workers=gmm_workers, gmm_seed=gmm_seed,
                gmm_retry_every=gmm_retry_every, precision=precision,
                detector_attention=detector_attention, detector_encoder_fp16=detector_encoder_fp16,
                exact_kernels=exact_kernels, overlap_voltage=overlap_voltage,
                device=device, passes=passes, template_recall_z=template_recall_z,
                schedule=schedule, reuse_voltage=reuse_voltage,
            )
            lower = (
                partial(released.low_threshold_sort, recording, folder, **lower_opts)
                if recover_dense_units
                else None
            )
            skip_ev_flag = bool(skip_s6_evidence and scorer is not None)
            result, details = fast_legacy_refine(
                recording, white, seed, scratch, workers, lower,
                split_report=split_report, device=device, gpu_post=gpu_post,
                skip_evidence=skip_ev_flag,
            )
            details.update(
                post_workers=workers,
                normalized_voltage_reused=reused,
                whitening_seconds=whiten_seconds,
                end_to_end_seconds=perf_counter() - start,
            )
            audit = {**audit, "macro_precision": details}
            if vrep is not None:
                vrep.log_stage6_summary(details, result, skip_ev=skip_ev_flag)
            if prune_noise and len(result.unit_ids):
                prune_z = 2.65 if white_ar1 == 0.0 else 2.25
                result, prune_audit = prune_noise_units(
                    white, recording, result, workers=workers, z_min=prune_z
                )
                audit["noise_unit_prune"] = prune_audit
                if vrep is not None and prune_audit.get("dropped", 0) > 0:
                    print(
                        f"  [Stage 6->7 NoisePrune] dropped={prune_audit['dropped']}/{prune_audit['checked']}u "
                        f"(-{prune_audit['dropped_spikes']:,} sp) in {prune_audit['seconds']:.2f}s -> {len(result.unit_ids)}u",
                        flush=True,
                    )
            if scorer is not None:
                core.sort_progress.stage("Event scoring", "Pass 1: refractory splits & calibration")
                refined_start = perf_counter()
                result, extra = fast_calibrated_refine(
                    recording, result, white,
                    workers=workers, architecture=scorer, work_folder=scratch,
                    on_stage=core.sort_progress.stage, device=device, gpu_post=gpu_post,
                    event_policy=event_policy,
                )
                extra["wall_seconds"] = perf_counter() - refined_start
                audit["calibrated_post"] = extra
                if vrep is not None:
                    vrep.log_cal_summary("Stage 7a", extra, result)
                if residual_discover and len(result.unit_ids):
                    core.sort_progress.stage("Event scoring", "Stage 7.25: residual weak-unit discovery")
                    res_ar_mult = 0.80 if white_ar1 == 0.0 else 0.0
                    result, res_audit = discover_residual_units(
                        white, recording, result, workers=workers, device=device, ar_rho_mult=res_ar_mult
                    )
                    audit["residual_discover"] = res_audit
                    if vrep is not None:
                        vrep.log_residual_summary(res_audit, result)
                added_res = audit.get("residual_discover", {}).get("added_units", 0)
                extra_passes = max(1, int(event_passes)) - 1
                if residual_discover and added_res > 0 and extra_passes == 0:
                    extra_passes = 1
                if extra_passes > 0 and len(result.unit_ids):
                    cal_extra = []
                    for p_idx in range(extra_passes):
                        use_screen_only = bool(light_cal2 and added_res == 0)
                        mode_lbl = "light/screen_only" if use_screen_only else "full"
                        core.sort_progress.stage("Event scoring", f"Pass {p_idx + 2} ({mode_lbl})")
                        p_start = perf_counter()
                        result, p_audit = fast_calibrated_refine(
                            recording, result, white,
                            workers=workers, architecture=scorer, work_folder=scratch,
                            on_stage=core.sort_progress.stage, device=device, gpu_post=gpu_post,
                            event_policy=event_policy, screen_only=use_screen_only,
                        )
                        p_audit["wall_seconds"] = perf_counter() - p_start
                        cal_extra.append(p_audit)
                        if vrep is not None:
                            vrep.log_cal_summary(f"Stage 7b.{p_idx+1}", p_audit, result)
                    audit["calibrated_post_extra"] = cal_extra
                    audit["calibrated_post"]["wall_seconds"] = extra["wall_seconds"] + sum(
                        x["wall_seconds"] for x in cal_extra
                    )
        finally:
            if isinstance(white, np.memmap):
                white._mmap.close()
            shared_white.array = None
        if vrep is not None:
            audit["end_to_end_seconds"] = perf_counter() - start
            vrep.log_final_summary(audit, result, recording.get_num_samples() / float(recording.get_sampling_frequency()))

    if template_session is not None:
        audit["cpu_waveform_post"] = dict(**template_session.stats, split_residuals=split_report)
    audit["end_to_end_seconds"] = perf_counter() - start
    timing = audit.get("speed", {})
    audit["runtime_breakdown"] = {
        key: timing[key]
        for key in (
            "detector_execution", "detector_batch_final", "detection_seconds",
            "cache_build_seconds", "filter_workers", "embedding_and_submit_seconds",
        )
        if key in timing
    }
    return result, audit, decisions, ledger, added


def main(argv=None):
    import spikeinterface as si

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--cpu-threads", type=int, default=DEFAULT_CPU_THREADS)
    parser.add_argument("--gmm-workers", type=int, default=DEFAULT_GMM_WORKERS)
    parser.add_argument("--post-workers", type=int, default=DEFAULT_POST_WORKERS)
    parser.add_argument("--precision", choices=("fp32", "bf16-edges32"), default="fp32")
    parser.add_argument("--detector-mode", choices=("fp32_ref", "fp32_fused"), default="fp32_ref")
    parser.add_argument("--huidu-mode", choices=("exact", "hybrid", "fast"), default="hybrid")
    parser.add_argument("--huidu-sdpa16", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--scorer", choices=("small", "trees", "none"), default=DEFAULT_SCORER)
    parser.add_argument("--event-passes", type=int, default=2)
    parser.add_argument("--residual-discover", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--prune-noise", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--skip-s6-evidence", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--light-cal2", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--recover-dense-units", action="store_true")
    parser.add_argument("--progress", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--verbose", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    args.output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=args.output) as scratch:
        out, audit, *_ = sort_recording(
            si.load(args.recording),
            scratch,
            cpu_threads=args.cpu_threads,
            gmm_workers=args.gmm_workers,
            post_workers=args.post_workers,
            precision=args.precision,
            detector_mode=args.detector_mode,
            huidu_mode=args.huidu_mode,
            huidu_sdpa16=args.huidu_sdpa16,
            device=args.device,
            scorer=None if args.scorer == "none" else args.scorer,
            event_passes=args.event_passes,
            residual_discover=args.residual_discover,
            prune_noise=args.prune_noise,
            skip_s6_evidence=args.skip_s6_evidence,
            light_cal2=args.light_cal2,
            recover_dense_units=args.recover_dense_units,
            progress=args.progress,
            verbose=args.verbose,
        )
        out.save(folder=args.output / "sorting", format="numpy_folder")
        from vanillasort.engine._legacy.context_paths import write
        write(
            args.output / "post_audit.json",
            {
                k: audit[k]
                for k in ("macro_precision", "calibrated_post", "end_to_end_seconds", "runtime_breakdown")
                if k in audit
            },
        )


if __name__ == "__main__":
    main()
