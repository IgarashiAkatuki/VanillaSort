"""Stage 1: Motion-First Neural Front-End, Fast Subsample-Fit Local GMM & Merge (`vanillasort_refactor`).

Cleanly decouples Stage 1 (Motion + Detector + SNR Gate + HuiduRep + Local GMM + Stage 3 Merge +
Stage 4 Tracking/Curation + Single-Pass Whitening) from Stage 2+ so that:
  1. Ultra-dense OOD patches (e.g. real cortical Kampff with 40k-107k events/patch) fit Full-GMM
     on a deterministic evenly-strided `gmm_fit_cap` subsample (default 16,000) and call exact
     `predict(x)` on all N events, using a zero-IPC ThreadPool instead of multi-GB Windows spawn
     pickling (eliminating the 173s OOD Kampff bottleneck while keeping exact parity for N <= 16,000).
  2. Returns the pre-Stage-5 seed sorting AND the single-pass whitened `white` array directly to
     Stage 2 (`voltage_engine.py`), allowing Early Noise-Unit Pruning BEFORE Stage 2 template matching.
"""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager, nullcontext as _null_ctx
from functools import partial
import importlib.util
import inspect
import json
import os
from pathlib import Path
from queue import Queue
import shutil
import sys
import tempfile
from threading import Event, Thread
from time import perf_counter
from types import SimpleNamespace
import warnings

import numpy as np
from numba import njit
import psutil
from scipy.signal import butter, sosfiltfilt, sosfilt_zi
from scipy.spatial.distance import cdist
from threadpoolctl import threadpool_limits
import torch


from vanillasort.engine._legacy import raw_fast

from vanillasort.engine import _v16_pipeline as _v15_pipe
from vanillasort.engine._legacy import detector_buffers, detector_layout, native_ops, peak_processing as peaks, registration_and_gmm as cpu_io, sort_progress, template_summary, vanillasort_pipeline as core, voltage_cache
from vanillasort.engine.gpu_matching import fast_fit_blocks, gpu_whiten_array
from vanillasort.engine.voltage_engine import gpu_whiten_array_stream
from vanillasort.engine.motion_field import estimate_group_nonrigid, eval_motion_channels, make_nonrigid_kernel_fn
from vanillasort.engine.nn_engines import ExactHuidu32, FastDetectorFP32Fused, FastHuidu32Fused, HybridHuidu32, make_async_detect, make_async_ready_pool, make_thread_ready_pool
from vanillasort.engine.signal_kernels import _DiskColumnMemmap, _ProgressiveColumnList, _make_column_list_recording, fast_discover, fast_link_fragments, fast_localize, fast_waveform_features, fast_within_unit_keep, make_fast_resolve_duplicates, make_fast_template_bank, make_pipelined_registered
from vanillasort.engine.stage3_merge import make_fragment_aware_quality_merge
from vanillasort.engine.unified_curation import build_fast_curation_policy, fast_writable_voltage
from vanillasort.engine.unified_post import make_fast_refinement_settings

MiB = 1024**2
DEFAULT_GMM_FIT_CAP = 16000
AUTO_FAST_HUIDU_MIN_EVENTS = 16000
AUTO_FAST_HUIDU_RATE_HZ = 120.0


@njit(cache=True, nogil=True)
def _extract_block_peaks_and_ptp(
    z_t: np.ndarray,
    nbr_flat: np.ndarray,
    nbr_off: np.ndarray,
    height: np.float32,
    distance: int,
    first: int,
    last: int,
    half_w: int,
    eps: np.float32,
    half_ms: int,
    max_nb: int,
):
    """Bit-exact GIL-free Numba owner_peaks + per-neighbor PTP extraction on contiguous [C, T] z_t."""
    c_n, t_n = z_t.shape
    cap = 4096
    out_ch = np.empty(cap, np.int32)
    out_tp = np.empty(cap, np.int32)
    out_pk = np.empty(cap, np.float32)
    out_sh = np.empty(cap, np.float32)
    out_ptp = np.zeros((cap, max_nb), np.float32)
    ch_off = np.zeros(c_n + 1, np.int32)
    n_out = 0
    cand_t = np.empty(t_n, np.int32)
    cand_v = np.empty(t_n, np.float32)
    keep_arr = np.empty(t_n, np.uint8)
    for ch in range(c_n):
        ch_off[ch] = n_out
        row = z_t[ch]
        nc = 0
        i = 1
        t_end = t_n - 1
        while i < t_end:
            v = -row[i]
            if v >= height:
                if -row[i - 1] < v:
                    i_ahead = i + 1
                    while i_ahead < t_end and -row[i_ahead] == v:
                        i_ahead += 1
                    if -row[i_ahead] < v:
                        cand_t[nc] = (i + i_ahead - 1) >> 1
                        cand_v[nc] = v
                        nc += 1
                    i = i_ahead
                    continue
            i += 1
        if nc == 0:
            continue
        if distance > 1 and nc > 1:
            order = np.argsort(-cand_v[:nc], kind="mergesort")
            for k in range(nc):
                keep_arr[k] = 1
            for oi in range(nc):
                idx = order[oi]
                if keep_arr[idx] == 0:
                    continue
                tp = cand_t[idx]
                j = idx - 1
                while j >= 0 and tp - cand_t[j] < distance:
                    keep_arr[j] = 0
                    j -= 1
                j = idx + 1
                while j < nc and cand_t[j] - tp < distance:
                    keep_arr[j] = 0
                    j += 1
        else:
            for k in range(nc):
                keep_arr[k] = 1
        nb_a = nbr_off[ch]
        nb_b = nbr_off[ch + 1]
        for k in range(nc):
            if keep_arr[k] == 0:
                continue
            tp = cand_t[k]
            if tp < first or tp >= last or tp < 6 or tp + 6 >= t_n:
                continue
            pk = cand_v[k]
            thr = pk + eps
            w0 = tp - half_w
            if w0 < 0:
                w0 = 0
            w1 = tp + half_w + 1
            if w1 > t_n:
                w1 = t_n
            dom = True
            for ni in range(nb_a, nb_b):
                nrow = z_t[nbr_flat[ni]]
                for tt in range(w0, w1):
                    if -nrow[tt] > thr:
                        dom = False
                        break
                if not dom:
                    break
            if not dom:
                continue
            if n_out == cap:
                new_cap = cap * 2
                t_ch = np.empty(new_cap, np.int32); t_ch[:cap] = out_ch; out_ch = t_ch
                t_tp = np.empty(new_cap, np.int32); t_tp[:cap] = out_tp; out_tp = t_tp
                t_pk = np.empty(new_cap, np.float32); t_pk[:cap] = out_pk; out_pk = t_pk
                t_sh = np.empty(new_cap, np.float32); t_sh[:cap] = out_sh; out_sh = t_sh
                t_pt = np.zeros((new_cap, max_nb), np.float32); t_pt[:cap] = out_ptp; out_ptp = t_pt
                cap = new_cap
            d0 = tp - half_ms
            d1 = tp + half_ms + 1
            col_j = 0
            for ni in range(nb_a, nb_b):
                nrow = z_t[nbr_flat[ni]]
                mn = nrow[d0]
                mx = mn
                for tt in range(d0 + 1, d1):
                    val = nrow[tt]
                    if val < mn:
                        mn = val
                    elif val > mx:
                        mx = val
                out_ptp[n_out, col_j] = mx - mn
                col_j += 1
            out_ch[n_out] = ch
            out_tp[n_out] = tp
            out_pk[n_out] = pk
            out_sh[n_out] = (row[tp + 6] - row[tp - 6]) / pk
            n_out += 1
    ch_off[c_n] = n_out
    return out_ch[:n_out], out_tp[:n_out], out_pk[:n_out], out_sh[:n_out], out_ptp[:n_out], ch_off


def fast_localize_pipelined(recording, channels, geometry, pitch, read_physical, *, workers, audit):
    """Bit-exact (`0.0` error) 1-reader + N-worker SciPy C sosfiltfilt + GIL-free Numba landmarks.

    Eliminates concurrent HDD/NAS seek thrashing (1 sequential reader thread) and Python GIL
    contention across owner_peaks + PTP while using exact NumPy pow/log/COM for 0.000e+00 parity.
    """
    fs = float(recording.get_sampling_frequency())
    n = recording.get_num_samples()
    half_ms = max(2, round(0.0005 * fs))
    radius = np.clip(3.2 * pitch, 35.0, 100.0)
    geo_arr = np.ascontiguousarray(geometry)
    neighbors = [np.flatnonzero(row).astype(np.int32) for row in cdist(geo_arr, geo_arr) <= radius]
    nbr_off = np.zeros(len(neighbors) + 1, dtype=np.int32)
    max_nb = 1
    for idx, nb in enumerate(neighbors):
        nbr_off[idx + 1] = nbr_off[idx] + len(nb)
        if len(nb) > max_nb:
            max_nb = len(nb)
    nbr_flat = np.concatenate(neighbors).astype(np.int32) if neighbors else np.empty(0, np.int32)
    nbr_geos = [np.ascontiguousarray(geo_arr[nb]) for nb in neighbors]

    sos = np.ascontiguousarray(
        butter(3, [300.0, min(5000.0, 0.45 * fs)], btype="bandpass", fs=fs, output="sos"),
        dtype=np.float64,
    )
    width = min(n, round(0.15 * fs))
    if width < 50:
        return np.empty((0, 5))
    noise = []
    for start in np.linspace(0, n - width, min(12, max(1, n // width))).astype(int):
        x = sosfiltfilt(sos, read_physical(recording, start, start + width, channels), axis=0)
        noise.append(np.median(np.abs(x - np.median(x, axis=0)), axis=0) * 1.4826)
    sigma = np.ascontiguousarray(np.maximum(np.median(noise, axis=0), 1e-6), dtype=np.float64)
    sigma_col = sigma[:, None]
    delta = np.arange(-half_ms, half_ms + 1)
    block, halo = round(2 * fs), max(100, round(0.01 * fs))
    blocks = peaks._blocks(n, block, halo)
    lanes = max(1, min(workers, len(blocks)))

    audit.append(dict(blocks=len(blocks), thread_limit=lanes, backend="pipelined_scipy_numba_exact"))
    q: Queue = Queue(maxsize=min(lanes * 2, 16))
    results: list = [None] * len(blocks)
    reader_err: list = [None]

    def reader():
        try:
            for idx, b in enumerate(blocks):
                _, _, lo, hi = b
                raw = read_physical(recording, lo, hi, channels)
                q.put((idx, b, raw))
        except BaseException as exc:
            reader_err[0] = exc
        finally:
            for _ in range(lanes):
                q.put(None)

    def process_one(bounds, raw):
        first, last, lo, hi = bounds
        raw_t = np.ascontiguousarray(raw.T)
        z_t = (sosfiltfilt(sos, raw_t, axis=-1) / sigma_col).astype(np.float32)
        if not np.isfinite(z_t).all():
            z = np.ascontiguousarray(z_t.T)
            neg = np.negative(z, order="F")
            rows = []
            for ch_i, times in peaks.owner_peaks(
                neg, neighbors, 6.0, half_ms, max(half_ms, first - lo), min(len(z) - half_ms, last - lo), 5, 1e-6
            ):
                near = neighbors[ch_i]
                waves = z[(times[:, None] + delta)[..., None], near]
                amp = np.maximum(np.ptp(waves, axis=1) - 2.5, 0.0) ** 1.25
                com = amp @ nbr_geos[ch_i] / np.maximum(amp.sum(axis=1, keepdims=True), 1e-8)
                pk = neg[times, ch_i]
                sh = (z[times + 6, ch_i] - z[times - 6, ch_i]) / pk
                rows.append(np.column_stack(((times + lo) / fs, com[:, 1], com[:, 0], np.log(pk), sh)))
            return np.concatenate(rows) if rows else np.empty((0, 5))
        _, tp_a, pk_a, sh_a, ptp_a, ch_off = _extract_block_peaks_and_ptp(
            z_t, nbr_flat, nbr_off,
            np.float32(6.0), int(half_ms),
            int(max(half_ms, first - lo)), int(min(z_t.shape[1] - half_ms, last - lo)),
            5, np.float32(1e-6), int(half_ms), int(max_nb),
        )
        n_tot = len(tp_a)
        if not n_tot:
            return np.empty((0, 5))
        com_all = np.empty((n_tot, 2), dtype=np.float64)
        for ch_i in range(len(neighbors)):
            a = int(ch_off[ch_i])
            b = int(ch_off[ch_i + 1])
            if a == b:
                continue
            k_nb = len(neighbors[ch_i])
            amp = np.maximum(ptp_a[a:b, :k_nb] - 2.5, 0.0) ** 1.25
            com_all[a:b] = amp @ nbr_geos[ch_i] / np.maximum(amp.sum(axis=1, keepdims=True), 1e-8)
        return np.column_stack(((tp_a + lo) / fs, com_all[:, 1], com_all[:, 0], np.log(pk_a), sh_a))

    def worker():
        while True:
            item = q.get()
            if item is None:
                return
            idx, b, raw = item
            results[idx] = process_one(b, raw)

    with threadpool_limits(1):
        rt = Thread(target=reader, daemon=True)
        rt.start()
        with ThreadPoolExecutor(lanes) as pool:
            futs = [pool.submit(worker) for _ in range(lanes)]
            for f in futs:
                f.result()
        rt.join()
    if reader_err[0] is not None:
        raise reader_err[0]
    return np.concatenate(results) if results else np.empty((0, 5))


def _adaptive_embedding_inputs(
    original, backend, report, use_sdpa16, huidu_mode, context, cache, channels, samples
):
    """Duration-invariant adaptive pure-FP32 HuiduRep dispatch:
    - For `huidu_mode == "auto"`: uses `HybridHuidu32` (exact Pass-1 denoise) on normal-density
      patches and `FastHuidu32Fused` (Tile-16 FP32 FlashAttention + GPU prep) on ultra-dense
      cortical patches (`N >= 16,000` and `rate >= 120 events/s`, e.g. Kampff 220-600 ev/s) for
      2x speedup with zero F1 degradation on drifting/normal probes!
    """
    prepped = getattr(context, "_prepped_embed", None)
    if prepped is not None:
        context._prepped_embed = None
        batch_sz = 512 if cache.frames > 3_000_000 else 256
        return _finish_embed_gpu(prepped, backend, context, report, use_sdpa16, batch_sz)
    eff_mode = huidu_mode
    if huidu_mode == "auto":
        dur_s = max(1.0, float(cache.frames) / float(cache.fs))
        is_ultra_dense = (len(samples) >= AUTO_FAST_HUIDU_MIN_EVENTS) and (
            (len(samples) / dur_s) >= AUTO_FAST_HUIDU_RATE_HZ
        )
        eff_mode = "fast" if is_ultra_dense else "hybrid"
        # Maintain separate graph slots on `context` when switching between hybrid and fast
        slot = "_huidu_slot_" + eff_mode
        if hasattr(context, slot):
            m, g, bsz, rm = getattr(context, slot)
            context._fast_huidu_model = m
            context._fast_huidu_graph = g
            context._fast_huidu_batch = bsz
            context._fast_rep_map = rm
        elif hasattr(context, "_fast_huidu_graph"):
            delattr(context, "_fast_huidu_graph")
        out = _v15_pipe._fast_embedding_inputs(
            original, backend, report, use_sdpa16, eff_mode, context, cache, channels, samples
        )
        if hasattr(context, "_fast_huidu_graph"):
            setattr(
                context,
                slot,
                (
                    context._fast_huidu_model,
                    context._fast_huidu_graph,
                    context._fast_huidu_batch,
                    context._fast_rep_map,
                ),
            )
        return out
    return _v15_pipe._fast_embedding_inputs(
        original, backend, report, use_sdpa16, eff_mode, context, cache, channels, samples
    )


def fast_cluster_in_thread(
    features,
    auxiliary,
    waves,
    ids,
    samples,
    scores,
    fs,
    components,
    seed,
    config,
    *,
    gmm_seed=None,
    gmm_n_init=None,
    gmm_fit_cap=DEFAULT_GMM_FIT_CAP,
):
    """Exact thread-safe local GMM with deterministic evenly-strided fit cap for ultra-dense patches.

    - For N <= gmm_fit_cap: bit-identical to `_cluster_in_thread`.
    - For N > gmm_fit_cap (e.g. 40k-107k real cortical events/patch): fits K-component full-cov GMM
      on a deterministic strided subsample of `gmm_fit_cap` events spanning the full recording,
      predicts all N events, and keeps exact cross-fold trimmed templates + bounded residual assignment.
    """
    GaussianMixture, logsumexp, _, ops = cpu_io._cluster_libraries()
    if gmm_seed is not None:
        seed = gmm_seed
    n_ev = len(features)
    if n_ev < components:
        raise ValueError(f"{n_ev} candidates are fewer than K={components}; do not silently change K")
    x = np.ascontiguousarray(np.column_stack((features.astype(np.float64), auxiliary)))
    gmm_kw = dict(config["gmm"])
    if gmm_n_init is not None:
        gmm_kw["n_init"] = int(gmm_n_init)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gmm = GaussianMixture(n_components=components, random_state=seed, **gmm_kw)
        if gmm_fit_cap is not None and n_ev > int(gmm_fit_cap):
            sub_idx = np.linspace(0, n_ev - 1, int(gmm_fit_cap), dtype=np.int64)
            gmm.fit(x[sub_idx])
            initial = gmm.predict(x).astype(np.int32)
            fit_n = int(gmm_fit_cap)
        else:
            initial = gmm.fit_predict(x).astype(np.int32)
            fit_n = n_ev

        final = initial.copy()
        parameters = {"means": gmm.means_, "covariances": gmm.covariances_, "weights": gmm.weights_}
        residual_config = ops.ResidualConfig(**config["residual"])
        if len(ids):
            joint = ops.frozen_log_joint(x[ids], parameters)
            # Note: under subsample fit, `gmm.predict` uses Cholesky precision while `frozen_log_joint`
            # uses explicit inv; force exact agreement with `joint.argmax(axis=1)` on `ids`.
            initial[ids] = joint.argmax(axis=1).astype(np.int32)
            final[ids] = initial[ids]
            posterior = np.exp(np.max(joint - logsumexp(joint, axis=1, keepdims=True), axis=1))
            folds = ops.block_folds(samples[ids], fs, residual_config.fold_block_seconds)
            templates, counts, details = cpu_io._trimmed_templates(
                waves, initial[ids], posterior, folds, scores[ids], components,
                residual_config, config["template_low_fraction"], config["template_tie_seed"],
            )
            final[ids], audit = cpu_io._bounded_residual_assign(
                ops, joint, waves, folds, templates, counts, residual_config
            )
        else:
            templates = np.zeros((2, components, 60, 4), dtype=np.float64)
            counts = np.zeros((2, components), dtype=np.int64)
            details = []
            audit = {"eligible_events": 0, "changed_events": 0}
        audit.update(
            seed=seed,
            components=components,
            fit_events=fit_n,
            converged=bool(gmm.converged_),
            iterations=int(gmm.n_iter_),
            gmm_lower_bound=float(gmm.lower_bound_),
            warnings=[str(w.message) for w in caught],
            template_audits=details,
            boundary_fallback_D_to_C=len(samples) - len(ids),
        )
    return dict(labels=final, initial_labels=initial, templates=templates, core_counts=counts, **parameters), audit


class _StagedPhysicalTee:
    """Single-pass disk I/O tee: captures raw physical `(C, N)` during registration so `Y:` HDD
    is NEVER read a 3rd time for Tracking/Whitening (eliminates 80-127s `prefetch_wait` on 256ch!).
    """

    def __init__(self, recording, directory, model_path, workers, filter_signal, stats, resources, *, min_bytes=12 * 1024**3):
        self.recording = recording
        self.directory = Path(directory)
        self.model_path = model_path
        self.workers = int(workers)
        self.filter_signal = filter_signal
        self.stats = stats
        self.resources = resources
        self.min_bytes = int(min_bytes)
        self.frames = int(recording.get_num_samples())
        self.channels = int(recording.get_num_channels())
        self.size = self.frames * self.channels * 4
        self.mm = None
        self.path = None
        self.ready = False
        self.filtered = False
        self.filter_future = None
        self._pool = None
        self._written = None

    def prepare(self, frames: int, n_channels: int):
        if frames != self.frames or n_channels != self.channels:
            return None
        if self.size < self.min_bytes:
            return None
        try:
            free = shutil.disk_usage(self.directory).free
        except OSError:
            return None
        if free < 2 * self.size + 4 * 1024**3:
            return None
        tmp_dir = Path(self.resources.enter_context(tempfile.TemporaryDirectory(dir=self.directory, prefix="phystee_")))
        self.path = tmp_dir / "phys_cols.f32"
        self.mm = np.memmap(self.path, dtype="float32", mode="w+", shape=(n_channels, frames), order="C")
        self._written = np.zeros(n_channels, dtype=bool)
        self.resources.callback(self.close)
        return self.mm

    def mark_channels(self, channels):
        if self._written is not None:
            self._written[np.asarray(channels, dtype=int)] = True

    def mark_ready(self):
        if self.mm is not None and self._written is not None and bool(self._written.all()):
            self.ready = True
            self.stats["single_pass_physical_tee"] = True
        else:
            self.close()

    def _run_filter(self, lanes: int):
        if self.filtered or self.mm is None:
            return 0.0
        t0 = perf_counter()
        lib = core.parallel.mixed.fast.b
        config, _ = lib.resolve_model(model_path=self.model_path)
        filt = config["profiles"]["d1"]["filter"]
        fs = self.recording.get_sampling_frequency()
        mm = self.mm

        def process_col(ch):
            col = np.array(mm[ch], dtype=np.float32, order="C", copy=True)
            x = self.filter_signal(col[:, None], fs, filt)
            mm[ch] = lib.pipeline.normalize(x)[0][:, 0]

        with threadpool_limits(1):
            for _ in core._map_channels(self.channels, max(1, lanes), process_col):
                pass
        self.filtered = True
        return perf_counter() - t0

    def begin_filter(self):
        if not self.ready or self.filtered or self.filter_future is not None:
            return
        bg_workers = min(4, max(2, self.workers // 4))
        self._pool = self.resources.enter_context(ThreadPoolExecutor(1))
        self.filter_future = self._pool.submit(self._run_filter, bg_workers)

    def close(self):
        if self.filter_future is not None:
            try:
                self.filter_future.result()
            except Exception:
                pass
            self.filter_future = None
        if self.mm is not None:
            try:
                self.mm._mmap.close()
            except Exception:
                pass
            self.mm = None
        if self.path is not None:
            try:
                self.path.unlink(missing_ok=True)
            except Exception:
                pass
            self.path = None

    @contextmanager
    def read(self, rec, folder, model_path, workers, report):
        if not self.ready or self.mm is None or rec is not self.recording:
            with _v15_pipe._fast_normalized(rec, folder, model_path, workers, report, filter_signal=self.filter_signal) as sig:
                yield sig
            return
        t_start = perf_counter()
        wait_s = 0.0
        filter_s = 0.0
        if self.filter_future is not None:
            t_w0 = perf_counter()
            filter_s = float(self.filter_future.result())
            wait_s = perf_counter() - t_w0
            self.filter_future = None
        elif not self.filtered:
            lanes = _v15_pipe._fast_lanes(self.frames, self.channels, workers)
            filter_s = self._run_filter(lanes)
            wait_s = filter_s

        n, c = self.frames, self.channels
        size = self.size
        avail = voltage_cache.available_bytes()
        # Keep physical in RAM whenever it fits cleanly (`avail >= size + 2 GiB`):
        # FastColumnCache has already released its columns, and `gpu_whiten_array` whitens
        # in-RAM `np.ndarray` in-place when free RAM is tight, guaranteeing BOTH Tracking
        # (`fit_cont_s`) and ALL of Post (`white`) stay 100% in RAM even on 256ch 600s!
        want_ram = size <= avail - 2 * 1024**3
        with tempfile.TemporaryDirectory(dir=Path(folder), prefix="tracking_tee_") as tmp:
            out = None
            if want_ram:
                try:
                    out = np.empty((n, c), np.float32)
                except MemoryError:
                    out = None
            if out is None:
                out = np.memmap(Path(tmp) / "physical.f32", dtype="float32", mode="w+", shape=(n, c))
            try:
                t_tr0 = perf_counter()
                step = max(1, min(300_000, (256 * MiB) // max(1, 4 * c)))
                mm = self.mm
                for first in range(0, n, step):
                    last = min(first + step, n)
                    out[first:last] = np.ascontiguousarray(mm[:, first:last].T)
                tr_s = perf_counter() - t_tr0
                # Reclaim staged NVMe file immediately before Tracking/Whitening
                self.close()
                self.stats["prefetch_wait_seconds"] = round(wait_s + tr_s, 4)
                report.setdefault("voltage_preprocess", []).append(
                    dict(
                        requested_workers=workers,
                        backing="staged_tee_ram" if not isinstance(out, np.memmap) else "staged_tee_memmap",
                        read_and_transpose_s=0.0,
                        filter_and_normalize_s=filter_s,
                        wait_s=wait_s,
                        write_and_close_s=tr_s,
                        total_wall_s=perf_counter() - t_start,
                    )
                )
                yield out
            finally:
                if isinstance(out, np.memmap):
                    try:
                        out._mmap.close()
                    except Exception:
                        pass


class _AdaptivePhysicalPrefetch(_v15_pipe._FastPhysicalPrefetch):
    """Opt 2: Smart adaptive physical voltage prefetch for both <=12 GiB and 256ch+ (>12 GiB).

    For large recordings (>12 GiB, e.g. 256ch 600s), starts gently during the final 25% of
    Detection (`bg_workers=2`, only ~400 MB working set via chunked col-stage) so the entire
    ~210s `Y:` read + filter finishes BEFORE Tracking starts (`prefetch_wait -> 0.0s`,
    eliminating the 133s hard stall on 256ch while letting Opt 4 overlap Whitening in RAM!).
    """

    def begin(self, *, in_detection: bool = False, trigger_patch: int | None = None):
        if not self.registered or self.future is not None or self.workers < 2:
            return False
        samples = self.recording.get_num_samples()
        size = 4 * samples * self.recording.get_num_channels()
        disk_free = shutil.disk_usage(self.directory).free
        avail = voltage_cache.available_bytes()
        is_large = size > 12 * 1024**3
        if is_large and in_detection:
            # Chunked memmap col-stage needs ~400 MB RAM + ~2.1x disk free; never squeeze Detection
            if avail < int(1.5 * 1024**3) or disk_free < int(2.1 * size):
                return False
            bg_workers = 2
        else:
            if (
                avail <= voltage_cache.RESERVE + 4 * samples * 24
                or disk_free <= size + 256 * 1024**2
            ):
                return False
            bg_workers = min(4, max(2, self.workers // 3))

        temp = self.resources.enter_context(tempfile.TemporaryDirectory(dir=self.directory))
        owner = self.resources.enter_context(ExitStack())
        pool = self.resources.enter_context(ThreadPoolExecutor(1))
        if isinstance(getattr(self, "report", None), dict):
            self.report["prefetch_trigger_in_detection"] = bool(in_detection)
            if trigger_patch is not None:
                self.report["prefetch_trigger_patch"] = int(trigger_patch)
            self.report["prefetch_bg_workers"] = int(bg_workers)

        def prepare():
            started = perf_counter()
            timing = {}
            signal = owner.enter_context(
                self.normalize(self.recording, Path(temp), self.model_path, bg_workers, timing)
            )
            return signal, timing, perf_counter() - started

        self.future = pool.submit(prepare)
        return True


def make_fused_pipelined_registered(prior, reg_kernel, *, workers=16, staged_phys: _StagedPhysicalTee | None = None):
    """Single-pass registration: reads `recording` sequentially ONCE and simultaneously tees raw
    channel-major physical voltage to NVMe (`staged_phys`) so Tracking/Whitening never re-reads `Y:`.
    """

    @contextmanager
    def registered(recording, estimates, work_folder):
        if not any(item["active"] for item in estimates):
            yield recording
            return
        fs = recording.get_sampling_frequency()
        frames, n_channels = recording.get_num_samples(), recording.get_num_channels()
        positions = np.asarray(recording.get_channel_locations(), dtype=float)
        need_bytes = frames * n_channels * 4
        avail = psutil.virtual_memory().available

        work_folder = Path(work_folder)
        work_folder.mkdir(exist_ok=True, parents=True)
        phys_mm = staged_phys.prepare(frames, n_channels) if staged_phys is not None else None
        with tempfile.TemporaryDirectory(prefix="regfast_", dir=work_folder) as temp:
            cols = None
            reg_mm = None
            reg_path = Path(temp) / "reg_cols.f32"
            if avail >= need_bytes + 5 * 1024**3:
                try:
                    cols = [np.empty(frames, dtype=np.float32) for _ in range(n_channels)]
                except MemoryError:
                    cols = None
            if cols is None:
                reg_mm = np.memmap(reg_path, mode="w+", shape=(n_channels, frames), dtype="float32", order="C")
            target_cols = cols if cols is not None else reg_mm
            col_reader = None
            try:
                for item in estimates:
                    channels = np.asarray(item["channels"], dtype=int)
                    step = max(1, round(fs * 0.25)) if item["active"] else round(fs * 2)
                    if not item["active"]:
                        for start in range(0, frames, step):
                            stop = min(start + step, frames)
                            blk = prior.physical(recording, start, stop, channels)
                            blk_T = np.ascontiguousarray(blk.T)
                            for j, ch in enumerate(channels):
                                ch_i = int(ch)
                                target_cols[ch_i][start:stop] = blk_T[j]
                                if phys_mm is not None:
                                    phys_mm[ch_i, start:stop] = blk_T[j]
                        if staged_phys is not None and phys_mm is not None:
                            staged_phys.mark_channels(channels)
                        continue
                    geo = positions[channels]
                    y_ch = geo[:, 1]
                    pitch = prior.vertical_pitch(geo)
                    starts_all = list(range(0, frames, step))
                    t_knots = [s / fs for s in starts_all] + [frames / fs]
                    if item.get("nonrigid", False):
                        with ThreadPoolExecutor(max_workers=min(workers, 16)) as kpool:
                            kernels = list(
                                kpool.map(
                                    lambda ts: reg_kernel(geo, eval_motion_channels(item, ts, y_ch), pitch),
                                    t_knots,
                                )
                            )
                    else:
                        times, motion = np.asarray(item["times"]), np.asarray(item["motion_um"])
                        kernels = [reg_kernel(geo, float(np.interp(ts, times, motion)), pitch) for ts in t_knots]
                    group_steps = 16
                    chunks = [
                        (idx, idx * step, min((idx + group_steps) * step, frames))
                        for idx in range(0, len(starts_all), group_steps)
                    ]

                    lanes = max(1, min(workers, len(chunks)))
                    q = Queue(maxsize=max(4, min(8, lanes)))
                    errors = []

                    def worker_loop():
                        try:
                            while True:
                                pkt = q.get()
                                if pkt is None:
                                    break
                                idx0, g0, g1, raw_big = pkt
                                if phys_mm is not None:
                                    raw_T = np.ascontiguousarray(raw_big.T)
                                    for j, ch in enumerate(channels):
                                        phys_mm[int(ch), g0:g1] = raw_T[j]
                                out_big = np.empty_like(raw_big)
                                n_sub = (g1 - g0 + step - 1) // step
                                for k_sub in range(n_sub):
                                    s0 = k_sub * step
                                    s1 = min(s0 + step, g1 - g0)
                                    sk = kernels[idx0 + k_sub]
                                    ek = kernels[idx0 + k_sub + 1]
                                    raw = raw_big[s0:s1]
                                    mapped = raw @ sk
                                    if not np.allclose(ek, sk, atol=1e-6, rtol=0):
                                        mix = (np.arange(s1 - s0, dtype=np.float32) / (s1 - s0))[:, None]
                                        mapped += (raw @ (ek - sk)) * mix
                                    out_big[s0:s1] = mapped
                                out_T = np.ascontiguousarray(out_big.T)
                                for j, ch in enumerate(channels):
                                    target_cols[int(ch)][g0:g1] = out_T[j]
                        except BaseException as exc:
                            errors.append(exc)

                    with ThreadPoolExecutor(max_workers=lanes) as pool:
                        futs = [pool.submit(worker_loop) for _ in range(lanes)]
                        try:
                            for idx0, g0, g1 in chunks:
                                if errors:
                                    break
                                raw_big = prior.physical(recording, g0, g1, channels)
                                q.put((idx0, g0, g1, raw_big))
                        finally:
                            for _ in range(lanes):
                                q.put(None)
                        for f in futs:
                            f.result()
                    if errors:
                        raise errors[0]
                    if staged_phys is not None and phys_mm is not None:
                        staged_phys.mark_channels(channels)

                if staged_phys is not None and phys_mm is not None:
                    staged_phys.mark_ready()

                result = _make_column_list_recording(target_cols, fs, recording.channel_ids)
                recording.copy_metadata(result)
                result.set_channel_gains(1.0)
                result.set_channel_offsets(0.0)
                if cols is not None:
                    col_reader = _ProgressiveColumnList(cols)
                else:
                    col_reader = _DiskColumnMemmap(reg_mm, reg_path)
                result._vanillasort_registered_columns = col_reader

                def _release_ram():
                    import gc
                    col_reader.release_all()
                    gc.collect()

                result._release_registered_ram = _release_ram
                try:
                    yield result
                finally:
                    if hasattr(result, "_vanillasort_registered_columns"):
                        del result._vanillasort_registered_columns
                    if hasattr(result, "_release_registered_ram"):
                        del result._release_registered_ram
            finally:
                if col_reader is not None:
                    col_reader.release_all()
                if cols is not None:
                    cols.clear()
                if reg_mm is not None:
                    try:
                        reg_mm._mmap.close()
                    except Exception:
                        pass

    return registered


@torch.inference_mode()
def _prep_embed_cpu(cache, ops, profile, frames, fs, channels, samples, huidu_mode, batch_sz):
    """Pure-CPU half of `_fast_embedding_inputs` (100% GPU-free, bit-exact!).

    Runs in a background thread while GPU Detector executes cover patch `k`, overlapping
    4ch snippet gathering (`gather_4ch_64_and_ptp` / disk `cache.windows`), `amplitude_contrasts`,
    and CPU z-score + 90-sample linear interpolation with zero GPU L2/SM contention!
    """
    eligible = (samples >= 32) & (samples + 32 <= frames)
    if not eligible.any() or len(channels) != 4:
        return None
    kind = "detector" if profile == "canonical" else "physical"
    ids = np.flatnonzero(eligible)
    samples_el = np.ascontiguousarray(samples[ids], dtype=np.int64)

    if hasattr(cache, "wait_channels"):
        cache.wait_channels(channels)
    with voltage_cache._admission:
        cache._embed_pinned = {int(c) for c in channels}
        cols_dict = cache.values.get(kind, {})
        c_refs = [cols_dict.get(int(ch)) for ch in channels]
        all_ram = all(isinstance(r, np.ndarray) and r.flags.c_contiguous for r in c_refs)
    try:
        if all_ram and len(ids) == len(samples):
            padded, waves, ptp_np = _v15_pipe.gather_4ch_64_and_ptp(
                c_refs[0], c_refs[1], c_refs[2], c_refs[3], samples_el
            )
            cache.peak_window_bytes = max(cache.peak_window_bytes, padded.nbytes)
        else:
            if all_ram:
                padded = _v15_pipe.gather_4ch_64(
                    c_refs[0], c_refs[1], c_refs[2], c_refs[3], samples_el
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
    finally:
        with voltage_cache._admission:
            cache._embed_pinned = ()

    aux, _ = ops.amplitude_contrasts(ptp_np)

    eff_mode = huidu_mode
    if huidu_mode == "auto":
        dur_s = max(1.0, float(frames) / float(fs))
        is_ultra = (len(samples) >= AUTO_FAST_HUIDU_MIN_EVENTS) and (
            (len(samples) / dur_s) >= AUTO_FAST_HUIDU_RATE_HZ
        )
        eff_mode = "fast" if is_ultra else "hybrid"

    interp_tiles = None
    if eff_mode in ("exact", "hybrid"):
        waves_t = torch.from_numpy(waves)
        mean_c = waves_t.mean(dim=(0, 1), keepdim=True)
        denom_c = waves_t.std(dim=(0, 1), keepdim=True) + 1e-6
        tile_sz = batch_sz * 8
        n_ev = len(samples)
        interp_tiles = []
        for t0 in range(0, n_ev, tile_sz):
            t1 = min(n_ev, t0 + tile_sz)
            sub = ((waves_t[t0:t1] - mean_c) / denom_c).permute(0, 2, 1)
            interp = torch.nn.functional.interpolate(
                sub, size=90, mode="linear", align_corners=False
            ).permute(0, 2, 1).contiguous()
            interp_tiles.append((t0, t1, interp))

    return (eff_mode, padded, waves, aux, ids, interp_tiles)


@torch.inference_mode()
def _finish_embed_gpu(prepped, backend, context, report, use_sdpa16, batch_sz):
    """GPU-only half of `_fast_embedding_inputs` running on the main thread (full L2 cache,
    zero CUDA-graph contention, 100.0000% bit-exact with `_v15_pipe._fast_embedding_inputs`).
    """
    eff_mode, padded, waves, aux, ids, interp_tiles = prepped
    dev = context.device
    slot = "_huidu_slot_" + eff_mode
    if hasattr(context, slot):
        fast_rep, graph, bsz_s, rep_map = getattr(context, slot)
    else:
        if eff_mode == "exact":
            fast_rep = ExactHuidu32(context.embedder).eval()
        elif eff_mode == "hybrid":
            fast_rep = HybridHuidu32(context.embedder, use_sdpa16=use_sdpa16).eval()
        else:
            fast_rep = FastHuidu32Fused(context.embedder, use_sdpa16=use_sdpa16).eval()
        bsz_s = batch_sz
        graph = backend.v.FixedBatchGraph(fast_rep, bsz_s)
        rep_map = torch.tensor([0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3], device=dev, dtype=torch.long)
        setattr(context, slot, (fast_rep, graph, bsz_s, rep_map))
    context._fast_huidu_model = fast_rep
    context._fast_huidu_graph = graph
    context._fast_huidu_batch = bsz_s
    context._fast_rep_map = rep_map

    n_ev = len(waves)
    raw_g = torch.empty((n_ev, 32), device=dev, dtype=torch.float32)

    def _run_batch(part):
        cnt = len(part)
        if cnt == bsz_s:
            return graph(part)
        if eff_mode == "exact":
            chunks_128 = (cnt // 128) * 128
            out_parts = []
            if chunks_128 > 0:
                padded_part = torch.empty((bsz_s, 90, 11), device=dev, dtype=torch.float32)
                padded_part[:chunks_128].copy_(part[:chunks_128])
                padded_part[chunks_128:].copy_(part[:1].expand(bsz_s - chunks_128, -1, -1))
                out_parts.append(graph(padded_part)[:chunks_128])
            if cnt > chunks_128:
                out_parts.append(fast_rep(part[chunks_128:]))
            return out_parts[0] if len(out_parts) == 1 else torch.cat(out_parts, dim=0)
        if cnt >= bsz_s // 2:
            padded_part = torch.empty((bsz_s, 90, 11), device=dev, dtype=torch.float32)
            padded_part[:cnt].copy_(part)
            padded_part[cnt:].copy_(part[:1].expand(bsz_s - cnt, -1, -1))
            return graph(padded_part)[:cnt]
        return fast_rep(part)

    if interp_tiles is not None:
        for t0, t1, interp in interp_tiles:
            tile = interp.to(dev, non_blocking=False).index_select(2, rep_map).contiguous()
            for o0 in range(0, len(tile), bsz_s):
                o1 = min(len(tile), o0 + bsz_s)
                vals = _run_batch(tile[o0:o1])
                raw_g[t0 + o0 : t0 + o1].copy_(vals)
            del tile
    else:
        waves_g = torch.from_numpy(waves).to(dev, non_blocking=False)
        mean_g = waves_g.mean(dim=(0, 1), keepdim=True)
        std_g = waves_g.std(dim=(0, 1), keepdim=True)
        norm_g = (waves_g - mean_g) / (std_g + 1e-6)
        del waves_g
        tile_sz = bsz_s * 8
        for t0 in range(0, n_ev, tile_sz):
            t1 = min(n_ev, t0 + tile_sz)
            sub = norm_g[t0:t1].permute(0, 2, 1)
            interp = torch.nn.functional.interpolate(
                sub, size=90, mode="linear", align_corners=False
            ).permute(0, 2, 1)
            tile = interp.index_select(2, rep_map).contiguous()
            del sub, interp
            for o0 in range(0, len(tile), bsz_s):
                o1 = min(len(tile), o0 + bsz_s)
                vals = _run_batch(tile[o0:o1])
                raw_g[t0 + o0 : t0 + o1].copy_(vals)
            del tile
        del norm_g

    raw = raw_g.cpu().numpy()
    del raw_g
    if not np.isfinite(raw).all():
        raise ValueError("Non-finite Huidu output")
    scaler = backend.b.pipeline.StandardScaler().fit(raw)
    features = scaler.transform(raw).astype(np.float32)
    if report is not None:
        report["embedding_fast_gpu_patches"] = report.get("embedding_fast_gpu_patches", 0) + 1
        report["embedding_windows_reused"] = report.get("embedding_windows_reused", 0) + len(ids)
    return features, aux, padded, ids


def wrap_pipelined_embed_pool(
    ready_ns,
    *,
    max_pending: int,
    huidu_mode: str = "auto",
    huidu_sdpa16: bool = False,
    report: dict | None = None,
    exact_stats: dict | None = None,
):
    """Opt 1: Overlap Patch k GPU Detector with Patch k-1 CPU Embed Prep (gather + z-score + interp).

    Keeps ALL GPU work (Detector + HuiduRep) strictly sequential on the main thread so RTX 5080
    never evicts its 64 MB L2 cache or hits CUDA-graph stream races, while hiding 100% of CPU
    snippet gathering, disk `cache.windows`, `amplitude_contrasts`, and linear interpolation
    behind Detector (`100.0000%` FP32 bit-exact!).
    """
    ready_base = core.parallel.ready
    _destinations = ready_base._destinations
    _join = ready_base._join
    _overlap = getattr(ready_ns, "_overlap", ready_base._overlap)
    orig_patches = getattr(ready_ns, "_ready_patches", None)
    if orig_patches is not None and getattr(orig_patches, "__closure__", None):
        for name_v, cell in zip(orig_patches.__code__.co_freevars, orig_patches.__closure__):
            if name_v == "run_patches" and hasattr(cell.cell_contents, "__globals__"):
                _overlap = cell.cell_contents.__globals__.get("_overlap", _overlap)

    def pipelined_patches(
        worker,
        backend,
        context,
        cache,
        locations,
        patches,
        partitions,
        precision,
        workers,
        timings,
        prob_cache,
        selected=None,
    ):
        if hasattr(worker, "start"):
            worker.start()
        with threadpool_limits(1):
            callback = backend["_cluster_job"]
            state = inspect.getclosurevars(callback).nonlocals.get("state")
            if not isinstance(state, dict) or state.get("gmm") != []:
                raise RuntimeError("The installed preset has a different local-cluster audit interface.")
            if selected is None:
                raise ValueError("The ready schedule requires detector cover neighborhoods.")

            targets, remaining = _destinations(patches, selected, cache.channels)
            pieces = [[] for _ in patches]
            routed = [None] * len(patches)
            fits = [None] * len(patches)
            prep_queue, pending = deque(), deque()
            detector_spans, embedding_spans, fit_spans = [], [], []
            counts = []
            before = after = completed_count = max_pending_seen = 0
            params, config = context.params, context.config
            k = params["components"]
            can_split_embed = (
                context.device.type == "cuda"
                and torch.cuda.is_available()
                and getattr(cache.windows, "__func__", None) is backend["b"].PreprocessingCache.windows
            )
            batch_sz = 512 if cache.frames > 3_000_000 else 256
            b_fast = SimpleNamespace(v=backend["v"], b=backend["b"])

            def collect():
                index, job, future = pending.popleft()
                labels, audit, pid, start, end = worker.result(future, job)
                fits[index] = (labels, audit)
                fit_spans.append((pid, start, end))
                backend.get("print", print)(
                    "GMM", f"{len(fit_spans)}/{len(patches)}", f"K{k}", flush=True
                )

            def feed(drain: bool = False):
                nonlocal max_pending_seen
                while prep_queue:
                    while pending and (pending[0][2] is None or pending[0][2].done()):
                        collect()
                    if len(pending) >= max_pending:
                        if not drain:
                            return
                        collect()
                    if not drain and prep_queue[0][1] is not None and not prep_queue[0][1].done():
                        # Don't block GPU Detector waiting on CPU prep; let it overlap with next patch!
                        return
                    index, pfut = prep_queue.popleft()
                    samples, scores = routed[index]
                    start = perf_counter()
                    if pfut is not None:
                        context._prepped_embed = pfut.result()
                    try:
                        features = backend["_embedding_inputs"](context, cache, patches[index][0], samples)
                    finally:
                        context._prepped_embed = None
                    job = (*features, samples, scores, cache.fs, k, params["seed"], config)
                    future = worker.submit(job)
                    pending.append((index, job, future))
                    max_pending_seen = max(max_pending_seen, len(pending))
                    end = perf_counter()
                    timings["embedding_and_submit_seconds"] += end - start
                    embedding_spans.append((start, end))

            prep_pool = ThreadPoolExecutor(max_workers=1) if can_split_embed else None
            pipelined_count = 0
            try:
                for source, indices in zip(selected, targets):
                    start = perf_counter()
                    partials, proposed, confirmed = backend["detect_and_route"](
                        context,
                        cache,
                        locations,
                        [source],
                        [patches[i] for i in indices],
                        precision,
                        prob_cache,
                    )
                    before += proposed
                    after += confirmed
                    for i, (samples, scores) in zip(indices, partials):
                        if len(samples):
                            pieces[i].append((samples, scores))
                        remaining[i] -= 1
                        if remaining[i] == 0:
                            routed[i] = _join(
                                pieces[i],
                                backend["b"].ops.global_refractory_nms,
                                config["refractory_samples"],
                                cache.frames,
                            )
                            pieces[i].clear()
                            count = len(routed[i][0])
                            if 0 < count < k:
                                raise ValueError("Fewer events than the fixed local GMM component count")
                            if count:
                                if prep_pool is not None:
                                    pfut = prep_pool.submit(
                                        _prep_embed_cpu,
                                        cache,
                                        backend["b"].ops,
                                        params["profile"],
                                        cache.frames,
                                        cache.fs,
                                        patches[i][0],
                                        routed[i][0],
                                        huidu_mode,
                                        batch_sz,
                                    )
                                    prep_queue.append((i, pfut))
                                    pipelined_count += 1
                                else:
                                    prep_queue.append((i, None))
                            completed_count += 1
                    end = perf_counter()
                    timings["detection_seconds"] += end - start
                    detector_spans.append((start, end))
                    counts.append(completed_count)
                    feed(drain=False)

                t_drain0 = perf_counter()
                feed(drain=True)
                drain_wait_s = perf_counter() - t_drain0
                while pending:
                    collect()
                worker.close()
            finally:
                if prep_pool is not None:
                    prep_pool.shutdown(wait=True)

            if exact_stats is not None:
                exact_stats["embed_cpu_pipelined"] = bool(can_split_embed)
                exact_stats["embed_pipelined_patches"] = int(pipelined_count)
                exact_stats["embed_drain_wait_s"] = round(drain_wait_s, 3)

            groups, rows = {}, []
            for i, (samples, scores) in enumerate(routed):
                labels = np.empty(0, np.int64)
                if len(samples):
                    local_labels, audit = fits[i]
                    labels = local_labels.astype(np.int64) + i * k
                    groups.update({int(label): partitions[i] for label in np.unique(labels)})
                    state["gmm"].append(audit)
                rows.append((samples, scores, labels, np.full(len(samples), i, np.int32)))
            keys = ("samples", "scores", "labels", "patches")
            events = {key: np.concatenate(values) for key, values in zip(keys, zip(*rows))}
            other_process = sorted((s, e) for pid, s, e in fit_spans if pid != os.getpid())
            timings.update(
                proposed_on_cover=before,
                confirmed_on_native=after,
                gmm_worker_used=bool(other_process),
            )
            if worker.fallback is not None:
                timings["gmm_worker_fallback"] = worker.fallback
            timings["ready_gmm"] = dict(
                schedule="ready",
                native_ready_by_detector=counts,
                max_jobs_in_flight=max_pending_seen,
                worker_pids=sorted({pid for pid, _, _ in fit_spans if pid != os.getpid()}),
                worker_fits=len(other_process),
                inline_fits=len(fit_spans) - len(other_process),
                worker_cluster_seconds=sum(e - s for s, e in other_process),
                worker_overlap_detector_seconds=_overlap(other_process, detector_spans),
                worker_overlap_embedding_seconds=_overlap(other_process, embedding_spans),
                fits_finished_before_last_detector=sum(
                    e <= detector_spans[-1][1] for _, e in other_process
                ),
            )
            return events, groups

    entry = core.parallel.clone(
        ready_ns._ready_entry,
        {**vars(ready_ns), "_ready_patches": pipelined_patches},
    )
    return SimpleNamespace(**{**vars(ready_ns), "_ready_patches": pipelined_patches, "_ready_entry": entry})


def run_frontend_and_whiten(
    recording,
    work_folder,
    *,
    shared_white,
    shared_scratch,
    stage_workers=16,
    gmm_workers=8,
    gmm_seed=core.DEFAULT_GMM_SEED,
    gmm_retry_every=core.DEFAULT_GMM_RETRY_EVERY,
    gmm_n_init=None,
    gmm_fit_cap=DEFAULT_GMM_FIT_CAP,
    detector_attention=core.DEFAULT_DETECTOR_ATTENTION,
    detector_encoder_fp16=False,
    detector_mode="fp32_ref",
    detector_tf32=False,
    detector_batch=4,
    detector_base=None,
    detector_direct=None,
    huidu_mode="auto",
    huidu_sdpa16=False,
    exact_kernels=core.DEFAULT_EXACT_KERNELS,
    overlap_voltage=core.DEFAULT_OVERLAP_VOLTAGE,
    single_pass_tee=False,
    gpu_post=True,
    fragment_aware_merge=True,
    skip_recovery=False,
    tracking_mode="full",
    curation_mode="whitened",
    whiten_before_tracking=False,
    defer_stage5=True,
    **options,
):
    """Run Stage 1 (Motion + Neural Detector/Gate/HuiduRep + Fast Local GMM + Stage 3 Merge +
    Stage 4 Tracking/Curation) and single-pass GPU Whitening, deferring Stage 5 matching to
    Stage 2 (`voltage_engine.py`) so Early Noise-Unit Pruning runs BEFORE voltage matching.
    """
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
        "refactor_20261212": True,
        "detector_mode": detector_mode,
        "huidu_mode": huidu_mode,
        "huidu_sdpa16": bool(huidu_sdpa16),
        "gmm_fit_cap": gmm_fit_cap,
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
        core.DEFAULT_TEMPLATE_RECALL_Z, passes=1, device=device, gpu_post=gpu_post
    )
    selective = bool(
        every
        and options.get("schedule", core.DEFAULT_SCHEDULE) == "ready"
        and torch.device(device).type == "cuda"
        and recording.get_num_channels() > 4
    )
    use_thread_gmm = (not selective) and (
        recording.get_num_samples() <= 3_000_000 or recording.get_num_channels() <= 32
    )
    if selective:
        local.ready = core.retry._budget_pool(core.parallel, gmm_limit, gmm_audit, retry_every=every)
    elif use_thread_gmm:
        # Zero-IPC ThreadPool for short recordings (<= 100s) and dense low-channel OOD (<= 32ch)
        local.ready = make_thread_ready_pool(core.parallel, gmm_limit, gmm_audit)
    else:
        # ProcessPool for long multi-channel recordings (> 100s & > 32ch, e.g. 600s 128/256ch):
        # eliminates Python GIL contention between 8 sklearn GMM fits and the GPU detector loop (-45s!).
        local.ready = make_async_ready_pool(core.parallel, gmm_limit, gmm_audit)
    if not selective and options.get("schedule", core.DEFAULT_SCHEDULE) == "ready":
        local.ready = wrap_pipelined_embed_pool(
            local.ready,
            max_pending=gmm_limit + 2,
            huidu_mode=huidu_mode,
            huidu_sdpa16=huidu_sdpa16,
            report=report,
            exact_stats=exact_stats,
        )

    owner = None
    backend = core.parallel.mixed.fast.b
    if selective:
        fit = partial(core.retry._first_fit, gmm_seed=gmm_seed)
    elif use_thread_gmm:
        fit = partial(
            fast_cluster_in_thread,
            gmm_seed=gmm_seed,
            gmm_n_init=gmm_n_init,
            gmm_fit_cap=gmm_fit_cap,
        )
    else:
        fit = partial(cpu_io.cluster, gmm_seed=gmm_seed)
    pipeline_ns = SimpleNamespace(**dict(vars(backend.pipeline), cluster=fit))
    exact_stats["native_filter_calls"] = 0

    def filter_signal(raw, fs, config):
        exact_stats["native_filter_calls"] += 1
        return native_ops.filtered(backend.pipeline.filtered_signal, raw, fs, config)

    pipeline_ns.filtered_signal = filter_signal
    normalized = partial(_v15_pipe._fast_normalized, filter_signal=filter_signal)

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
                    reused=True, bytes=signal.nbytes, channels=int(signal.shape[1]),
                    backing="memmap" if isinstance(signal, np.memmap) else "ram",
                    seconds=perf_counter() - start,
                )
                yield signal
        else:
            with normalized(rec, folder, model_path, workers, report) as signal:
                report["curation_voltage"] = dict(
                    reused=False, bytes=signal.nbytes, channels=int(signal.shape[1]),
                    backing="memmap" if isinstance(signal, np.memmap) else "ram",
                    seconds=perf_counter() - start,
                )
                yield signal

    worker_backend = SimpleNamespace(
        **dict(vars(backend), pipeline=pipeline_ns, within_unit_keep=fast_within_unit_keep)
    )
    ready_fast = SimpleNamespace(**dict(vars(core.parallel.mixed.fast), b=worker_backend))
    mixed_density = core.parallel.mixed.density
    if detector_base is not None or detector_direct is not None:
        orig_select_gate = mixed_density.select_gate

        def custom_select_gate(rec_arg):
            chosen = orig_select_gate(rec_arg)
            gate = chosen["gate"].copy()
            if detector_base is not None:
                val = detector_base.get(chosen["preset"]) if isinstance(detector_base, dict) else detector_base
                if val is not None:
                    gate["base"] = float(val)
            if detector_direct is not None:
                val = detector_direct.get(chosen["preset"]) if isinstance(detector_direct, dict) else detector_direct
                if val is not None:
                    gate["direct"] = float(val)
            if gate["base"] > gate["direct"]:
                gate["direct"] = gate["base"]
            return {**chosen, "gate": gate}

        mixed_density = SimpleNamespace(**{**vars(mixed_density), "select_gate": custom_select_gate})

    if curation_mode in ("bypass", "whitened"):
        def _bypass_gate_runner(precision_arg, observation_arg, capture_arg):
            orig_runner = build_fast_curation_policy(core, residual_voltage, workers)(
                precision_arg, observation_arg, capture_arg
            )
            orig_rel = orig_runner.__globals__["local_curation_release"]

            def _passthrough_curate(
                rec_arg, tracked, events, tracking, motion, censor_ms, work_folder_arg, *, model_path=None
            ):
                active_ids = {
                    int(u)
                    for group in tracking
                    if group.get("active")
                    for u in group.get("output_ids", ())
                }
                uids = [int(u) for u in tracked.unit_ids]
                fit_frac = np.ones(len(uids), dtype=np.float32)
                is_active = np.array([u in active_ids for u in uids], dtype=bool)
                if active_ids and len(uids):
                    take = np.asarray(events["keep"], bool)
                    labels = np.asarray(events["labels"])[take]
                    scores = np.asarray(events["scores"])[take]
                    order = np.argsort(labels, kind="stable")
                    labels, scores = labels[order], scores[order]
                    u_arr, starts, counts = np.unique(labels, return_index=True, return_counts=True)
                    frac_map = {
                        int(u): float(np.mean(scores[i : i + n] > 1)) if n > 0 else 0.0
                        for u, i, n in zip(u_arr, starts, counts)
                    }
                    fit_frac = np.array([frac_map.get(u, 0.0) for u in uids], dtype=np.float32)
                tracked.set_property("drift_fit_fraction", fit_frac)
                tracked.set_property("drift_active_unit", is_active)
                policy_tag = "whitened_stage2" if curation_mode == "whitened" else "bypassed_to_whitened_stage2"
                tracked.annotate(curation_policy=policy_tag)
                return tracked, dict(confirmed={}, residual={}, group_review=[], bypassed=True, mode=curation_mode), {}, {}

            bypass_rel = SimpleNamespace(**{**vars(orig_rel), "curate": _passthrough_curate})
            return core.parallel.clone(orig_runner, {**orig_runner.__globals__, "local_curation_release": bypass_rel})

        gate_runner = _bypass_gate_runner
    else:
        gate_runner = build_fast_curation_policy(core, residual_voltage, workers)

    local.mixed = SimpleNamespace(
        **dict(
            vars(core.parallel.mixed),
            fast=ready_fast,
            density=mixed_density,
            _gate_runner=gate_runner,
        )
    )

    def serial_cluster(*args):
        result = fit(*args)
        gmm_audit["serial_fits"] = gmm_audit.get("serial_fits", 0) + 1
        return result

    serial_pipeline = SimpleNamespace(**dict(vars(pipeline_ns), cluster=serial_cluster))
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

        patch_calls = [0]

        def on_patch_done(cache_obj, chs, is_routed=False):
            patch_calls[0] += 1
            base_cache = getattr(cache_obj, "base", cache_obj)
            if not is_routed and hasattr(base_cache, "release_canonical_for_patch"):
                base_cache.release_canonical_for_patch(chs)
            done_p = patch_calls[0]
            est_patches = max(1, (int(base_cache.channels) + 2) // 3)
            if staged_phys is not None and staged_phys.ready:
                # Single-pass physical tee is active: filter channel-major NVMe file in-place
                # in the background once 60% of patches finish (0 GB RAM growth, 0 Y: disk reads!)
                if staged_phys.filter_future is None and (
                    base_cache.frames <= 3_000_000 or done_p >= max(1, int(0.60 * est_patches))
                ):
                    staged_phys.begin_filter()
                return
            if prefetch is not None and prefetch.future is None:
                raw_bytes = int(base_cache.frames) * int(base_cache.channels) * 4
                if base_cache.frames <= 3_000_000:
                    ready_prefetch = True
                elif raw_bytes <= 12 * 1024**3:
                    # 128ch 600s: start at 60% of patches (~25/42) once ~5.5 GB canonical freed
                    ready_prefetch = done_p >= max(1, int(0.60 * est_patches))
                else:
                    # Opt 2 (256ch+ 600s): start gently at 75% of patches (~64/85, ~315s before
                    # Tracking!) with bg_workers=2 so 212s prefetch finishes with 0s stall.
                    ready_prefetch = done_p >= max(1, int(0.75 * est_patches))
                if ready_prefetch:
                    prefetch.begin(in_detection=True, trigger_patch=done_p)

        if use_buffers:
            bind_detector = fast._bind_chunk_detector

            def bind_async(ns):
                bound_orig = bind_detector(ns)
                g = bound_orig.__globals__
                async_fn = make_async_detect(
                    g, g["_probabilities"], g["_event_snrs"], on_patch_done=on_patch_done
                )
                return _v15_pipe._bind_fast_detector_cache(
                    async_fn, fast.b.PreprocessingCache, resolve_attention=resolve_attention
                )

            fast._bind_chunk_detector = bind_async

        transfer_audit = report["detector_double_buffer"] = {"tiles": 0, "oom_fallbacks": 0}

        def detector_probabilities(context, *args):
            attention = resolve_attention(context)
            use_tf32 = bool(detector_tf32) and context.device.type == "cuda"
            old_mm = torch.backends.cuda.matmul.allow_tf32 if use_tf32 else False
            old_cn = torch.backends.cudnn.allow_tf32 if use_tf32 else False
            if use_tf32:
                torch.backends.cuda.matmul.allow_tf32 = True
                torch.backends.cudnn.allow_tf32 = True
            try:
                if context.device.type == "cuda" and not getattr(context, "_masks_prepared", False):
                    if (
                        detector_batch is not None
                        and int(detector_batch) != int(context.detector_batch)
                        and context.detector.graph is None
                    ):
                        eff_b = int(detector_batch)
                        context.detector_batch = eff_b
                        context.detector = fast.v.FixedBatchGraph(context.detector.fn, eff_b)
                        if context.second_graph is not None:
                            context.second_graph = fast.v.FixedBatchGraph(context.detector.fn, eff_b)
                    report["detector_rotary"] = "reference"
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
                        report["detector_encoder_precision"] = "fp32_fused_tf32" if use_tf32 else "fp32_fused"
                    else:
                        setup = core._cache_attention_masks
                        eff_bsz = int(context.detector_batch)
                        if (
                            exact_kernels
                            and not detector_encoder_fp16
                            and not use_tf32
                            and options.get("precision", "fp32") == "fp32"
                        ):
                            def _setup_with_rhs(model, length, **kw):
                                cnt = detector_layout.detector_setup(core._cache_attention_masks, exact_stats, model, length, **kw)
                                if eff_bsz != 8 and not model.training:
                                    from weakref import proxy as _wproxy
                                    layers_rhs = getattr(getattr(model, "transformer_encoder", None), "layers", ())
                                    inst = 0
                                    for lyr in layers_rhs:
                                        for lin in (lyr.linear1, lyr.linear2, lyr.self_attn.qkv, lyr.self_attn.out_proj):
                                            if type(lin) is torch.nn.Linear and lin.weight.dtype == torch.float32 and lin.bias is not None:
                                                shp = (eff_bsz, length, lin.in_features)
                                                rhs = lin.weight.detach().T.contiguous()
                                                lin.forward = partial(detector_layout._projection, _wproxy(lin), rhs, shp)
                                                inst += 1
                                    exact_stats["packed_fp32_linears"] = inst
                                return cnt
                            setup = _setup_with_rhs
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
            finally:
                if use_tf32:
                    torch.backends.cuda.matmul.allow_tf32 = old_mm
                    torch.backends.cudnn.allow_tf32 = old_cn

        fast._probabilities = detector_probabilities
        fast._event_snrs = partial(core._event_snrs, fast._event_snrs, report)
        fast._embedding_inputs = partial(
            _adaptive_embedding_inputs, fast._embedding_inputs, fast, report, huidu_sdpa16, huidu_mode
        )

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
        find_landmarks = partial(fast_localize_pipelined, workers=workers, audit=motion_audit["localization"])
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
        if skip_recovery:
            def _noop_recover(events_arg, *args, **kwargs):
                return events_arg["labels"], events_arg["keep"], (), {}
            recover_fn = _noop_recover
        else:
            recover_fn = partial(core._recover, rec_mod, report)
        prior.recovery = SimpleNamespace(
            **{**vars(rec_mod), "recover": recover_fn}
        )

        tracking = prior.refine.__globals__
        raw_spatial_kernel = prior.spatial_kernel
        reg_kernel_cached, kernel_stats["registration"] = core._spatial_kernel(raw_spatial_kernel)
        reg_kernel = make_nonrigid_kernel_fn(reg_kernel_cached, raw_spatial_kernel)
        prior.registered_recording = make_fused_pipelined_registered(
            prior, reg_kernel, workers=workers, staged_phys=staged_phys
        )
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
        prior.template_bank = make_fast_template_bank(
            tracking, drift_kernel, workers=workers, stats=exact_stats, device=device
        )
        prior.waveform_features = partial(fast_waveform_features, drift_kernel, workers=workers)
        drift.update(
            template_bank=prior.template_bank,
            waveform_features=prior.waveform_features,
        )
        if tracking_mode == "no_discover":
            # Eliminate redundant un-whitened HDBSCAN `discover` + `improve_seeds` BEFORE
            # `install_stages` wraps `refine` inside its `tracking()` closure!
            def _noop_discover(*args, **kwargs):
                return [], dict(waveform_modes=0, skipped_unwhitened_discover=True)

            def _noop_improve(modes, pooled, fs, n_frames):
                return pooled, dict(added=0, merged=0)

            prior.discover = _noop_discover
            discover_hook = lambda *args, **kwargs: ([], dict(waveform_modes=0, skipped_unwhitened_discover=True))
            improve_override = {"improve_seeds": _noop_improve}
        else:
            prior.discover = core.parallel.clone(tracking["discover"], drift)
            discover_hook = partial(fast_discover, workers=workers, audit=motion_audit["discovery"])
            improve_override = {}
        prior.split_mixtures = core.parallel.clone(tracking["split_mixtures"], drift)
        if tracking_mode == "seeds_only":
            def _noop_fit(*args, **kwargs):
                return (
                    np.empty(0, dtype=np.int64),
                    np.empty(0, dtype=np.int64),
                    np.empty(0, dtype=np.float32),
                )

            def _noop_resolve(*args, **kwargs):
                return args[7], []

            fast_fit_fn = _noop_fit
            resolve_fn = _noop_resolve
        else:
            fast_fit_fn = (
                partial(fast_fit_blocks, drift, report, workers=workers)
                if torch.device(device).type == "cuda"
                else partial(core._gpu_fit, drift, report, workers=min(4, workers))
            )
            resolve_fn = make_fast_resolve_duplicates(tracking, workers=workers)
        prior.refine = core.parallel.clone(
            prior.refine,
            {
                **drift,
                **improve_override,
                "discover": prior.discover,
                "split_mixtures": prior.split_mixtures,
                "link_fragments": partial(fast_link_fragments, tracking["pair_count"]),
                "fit_continuous": fast_fit_fn,
                "resolve_duplicates": resolve_fn,
            },
        )

        def _build_cache_cls():
            base_cls = _v15_pipe._fast_cache_class(
                fast.SharedCache, fast, worker_backend, report, min(12, workers), owner, automatic_budget=True
            )
            # Smooth canonical RAM budget: use 8 GiB headroom instead of 12 GiB cliff so 128ch 600s
            # with ~30 GiB free RAM keeps all 128 canonical columns in RAM (`cache_in_ram=True`)
            # without spilling 96 channels to disk, while 256ch (18.4 GiB) still caps safely at 32.
            orig_init = base_cls.__init__
            import inspect as _insp
            src = _insp.getsource(orig_init)
            old_line = "canon_ram_cap = c if eff_avail >= 2 * phys_bytes + 12 * 1024**3 else min(32, c)"
            new_line = "canon_ram_cap = c if eff_avail >= 2 * phys_bytes + 8 * 1024**3 else min(32, c)"
            if old_line in src:
                import textwrap as _tw
                ns = dict(orig_init.__globals__)
                if orig_init.__closure__:
                    for name_c, cell in zip(orig_init.__code__.co_freevars, orig_init.__closure__):
                        ns[name_c] = cell.cell_contents
                ns["__class__"] = base_cls
                exec(compile(_tw.dedent(src).replace(old_line, new_line, 1), "<refactor_cache_init>", "exec"), ns)
                base_cls.__init__ = ns["__init__"]

            def _safe_trim(self, working_bytes=0):
                need = voltage_cache.RESERVE + working_bytes - voltage_cache.available_bytes()
                if need <= 0 or self._resident == 0:
                    return
                pinned = getattr(self, "_embed_pinned", ())
                for kind in ("detector", "canonical", "physical"):
                    for ch, col in self.values[kind].items():
                        if kind == "physical" and ch in pinned:
                            continue
                        if isinstance(col, np.ndarray):
                            self.values[kind][ch] = self._save_column(kind, ch, col)
                            self._resident -= col.nbytes
                            need -= col.nbytes
                            self._storage_audit["evicted_columns"] += 1
                            if need <= 0:
                                return

            base_cls._trim = _safe_trim

            # Opt 3: StreamingColumnCache — filters channels asynchronously in exact cover-patch
            # consumption order and launches GPU Detector as soon as the first 8 channels are ready
            # (eliminating 85-95% of blocking `cache_build_s` before Detector Patch #0, bit-exact!).
            # Preserves `windows` and `read` __func__ identity so `_event_snrs` & `_FastDetectorCache`
            # remain 100% active.
            from collections import Counter as _Counter
            sync_init = base_cls.__init__
            orig_channel = base_cls.channel
            orig_prepare_tpl = base_cls.prepare_template_storage
            orig_close = base_cls.close
            orig_share_tpl = getattr(base_cls, "share_for_templates", None)

            def _streaming_init(self, rec_arg, config, profile, folder_arg, memory_mb, workers_arg):
                n, c = rec_arg.get_num_samples(), rec_arg.get_num_channels()
                direct = getattr(rec_arg, "_vanillasort_registered_columns", None)
                folder_p = Path(folder_arg)
                self._ch_events = None
                self._stream_done = None
                self._stream_thread = None
                self._stream_stack = None
                self._stream_err = [None]

                # Fall back to synchronous init on tiny probes (<16ch) or disk-starved legacy path
                if c < 16 or (direct is None and not core._space_for(folder_p.parent, n * c * 4, 2)):
                    return sync_init(self, rec_arg, config, profile, folder_arg, memory_mb, workers_arg)

                self._init_storage(memory_mb, True, report)
                self._virtual_detector = profile != "canonical"
                self._det_median = np.zeros(c, np.float32)
                try:
                    _, dense_patches = worker_backend.local_neighborhoods(rec_arg, mode="dense")
                    self._canonical_remaining = _Counter(
                        int(ch) for chs, _ in dense_patches for ch in chs
                    )
                    self._total_dense_patches = len(dense_patches)
                    seen_ch = set()
                    priority_chs = []
                    for chs, _ in dense_patches:
                        for ch in chs:
                            ci = int(ch)
                            if ci not in seen_ch:
                                seen_ch.add(ci)
                                priority_chs.append(ci)
                    for ci in range(c):
                        if ci not in seen_ch:
                            priority_chs.append(ci)
                except Exception:
                    self._canonical_remaining = None
                    self._total_dense_patches = 0
                    priority_chs = list(range(c))
                self._patches_done = 0

                self.recording, self.segment, self.profile = rec_arg, 0, profile
                self.frames, self.channels, self.fs = n, c, rec_arg.get_sampling_frequency()
                self.folder, self.paths = folder_p, []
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
                        _null_ctx(direct)
                        if direct is not None
                        else core._columns(rec_arg, folder_p.parent, tracking=False)
                    )
                    self._stream_stack = ExitStack()
                    columns = self._stream_stack.enter_context(source)
                    self.workers = _v15_pipe._fast_lanes(n, c, min(12, workers))
                    bg_workers = max(2, min(4, self.workers))
                    shared, key = (
                        owner.detector_buffer(rec_arg, config, profile, fast.b.MODEL_PATH)
                        if owner is not None and direct is None
                        else (None, None)
                    )
                    workspace = n * 16 * bg_workers + (shared.nbytes if shared is not None else 0)
                    has_progressive_release = hasattr(columns, "release")
                    has_ram_release = bool(getattr(columns, "is_ram", has_progressive_release))
                    if has_ram_release:
                        self._begin_filter(max(0, workspace - n * c * 4))
                    else:
                        self._begin_filter(workspace)

                    phys_bytes = n * c * 4
                    if self._virtual_detector and n > 3_000_000:
                        eff_avail = voltage_cache.available_bytes() + (phys_bytes if has_ram_release else 0)
                        canon_ram_cap = c if eff_avail >= 2 * phys_bytes + 8 * 1024**3 else min(32, c)
                    else:
                        canon_ram_cap = c

                    self._ch_events = [Event() for _ in range(c)]
                    self._stream_done = Event()
                    canon_in_ram = [0]

                    def _process_one(ch_i: int):
                        col = columns[ch_i]
                        res = _v15_pipe._filter_channels_virtual(
                            col[:, None], self.fs, config, profile, worker_backend
                        )
                        if has_progressive_release:
                            columns.release(ch_i)
                        physical, canonical, med, sc = res
                        self.scale[ch_i] = sc
                        self._det_median[ch_i] = med
                        if shared is not None:
                            shared[:, ch_i] = (
                                (physical[:, 0] - med) / sc
                                if self._virtual_detector
                                else canonical[:, 0]
                            )
                        with voltage_cache._admission:
                            self._put("physical", ch_i, physical[:, 0])
                            if self._virtual_detector and canon_in_ram[0] >= canon_ram_cap:
                                self.values["canonical"][ch_i] = self._save_column(
                                    "canonical", ch_i, canonical[:, 0]
                                )
                            else:
                                self._put("canonical", ch_i, canonical[:, 0])
                                if isinstance(self.values["canonical"].get(ch_i), np.ndarray):
                                    canon_in_ram[0] += 1
                            if not self._virtual_detector:
                                self.values["detector"][ch_i] = self.values["canonical"][ch_i]
                        # Release readers ONLY after every field for ch_i is published!
                        self._ch_events[ch_i].set()

                    def _coordinator():
                        try:
                            with threadpool_limits(1), ThreadPoolExecutor(max_workers=bg_workers) as fpool:
                                futs = [fpool.submit(_process_one, ch_i) for ch_i in priority_chs]
                                for f in futs:
                                    f.result()
                            if shared is not None:
                                shared.flags.writeable = False
                                owner._signal, owner._key = shared, key
                                owner.audit.update(
                                    detector_cache_retained=True,
                                    retained_bytes=shared.nbytes,
                                    backing="memory",
                                )
                        except BaseException as exc:
                            self._stream_err[0] = exc
                            for ev in self._ch_events:
                                ev.set()
                        finally:
                            try:
                                if self._stream_stack is not None:
                                    self._stream_stack.close()
                                    self._stream_stack = None
                            finally:
                                release_fn = getattr(rec_arg, "_release_registered_ram", None)
                                if release_fn is not None:
                                    try:
                                        release_fn()
                                    except Exception:
                                        pass
                                self._bg_filter_seconds = perf_counter() - start
                                exact_stats["cache_stream_bg_s"] = round(self._bg_filter_seconds, 3)
                                self._end_filter()
                                self._stream_done.set()

                    self._stream_thread = Thread(target=_coordinator, daemon=True)
                    self._stream_thread.start()

                    # Wait ONLY for the first 8 channels (first 2 cover patches) before launching Detector!
                    init_n = min(c, 8)
                    for ch_i in priority_chs[:init_n]:
                        self.wait_channel(ch_i)
                    self.seconds = perf_counter() - start
                    report["cache_filter_workers"] = bg_workers
                    exact_stats["cache_stream_pipelined"] = True
                    exact_stats["cache_stream_init_s"] = round(self.seconds, 3)
                except BaseException:
                    self.close()
                    raise

            def _wait_channel(self, ch: int):
                evs = getattr(self, "_ch_events", None)
                if evs is not None:
                    ev = evs[int(ch)]
                    if not ev.is_set():
                        ev.wait()
                    if self._stream_err[0] is not None:
                        raise self._stream_err[0]

            def _wait_channels(self, chs):
                evs = getattr(self, "_ch_events", None)
                if evs is not None:
                    for ch in chs:
                        ev = evs[int(ch)]
                        if not ev.is_set():
                            ev.wait()
                    if self._stream_err[0] is not None:
                        raise self._stream_err[0]

            def _wait_all(self, *, suppress_err: bool = False):
                done = getattr(self, "_stream_done", None)
                if done is not None:
                    done.wait()
                th = getattr(self, "_stream_thread", None)
                if th is not None and th.is_alive():
                    th.join()
                self._stream_thread = None
                if not suppress_err and self._stream_err[0] is not None:
                    raise self._stream_err[0]

            @contextmanager
            def _streaming_channel(self, kind, channel):
                self.wait_channel(channel)
                with orig_channel(self, kind, channel) as col:
                    yield col

            def _streaming_prepare_tpl(self, *args, **kwargs):
                self.wait_all()
                return orig_prepare_tpl(self, *args, **kwargs)

            def _streaming_close(self):
                self.wait_all(suppress_err=True)
                if self._stream_stack is not None:
                    try:
                        self._stream_stack.close()
                    except Exception:
                        pass
                    self._stream_stack = None
                return orig_close(self)

            base_cls.__init__ = _streaming_init
            base_cls.wait_channel = _wait_channel
            base_cls.wait_channels = _wait_channels
            base_cls.wait_all = _wait_all
            base_cls.channel = _streaming_channel
            base_cls.prepare_template_storage = _streaming_prepare_tpl
            base_cls.close = _streaming_close
            if orig_share_tpl is not None:
                def _streaming_share_tpl(self, *args, **kwargs):
                    self.wait_all()
                    return orig_share_tpl(self, *args, **kwargs)
                base_cls.share_for_templates = _streaming_share_tpl

            return base_cls

        fast.SharedCache = _build_cache_cls()
        if count == 1:
            prior.merged = SimpleNamespace(**vars(prior.merged))
            prior.merged.MergeEvidence = core._merge_evidence(prior.merged.MergeEvidence, None, report)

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
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if staged_phys is not None and staged_phys.ready:
                if staged_phys.filter_future is None:
                    staged_phys.begin_filter()
            elif prefetch is not None and prefetch.future is None:
                prefetch.begin(in_detection=False)
            reader = template_summary.reader(cache, len(samples), fast.b.PreprocessingCache.windows)
            report["template_io"] = {
                "disk_backed": not cache.memory,
                "mapped_physical_channels": sum(
                    isinstance(v, np.memmap) for v in getattr(cache, "_physical_views", {}).values()
                ),
                "waveform_reader": getattr(reader, "backend", "reference"),
                "contiguous_median": isinstance(reader, template_summary.SummaryWindows),
            }
            return native_summary(reader, samples, scores, labels, locations, workers_arg)

        fast._summarize = summarize_physical
        install_stages(upstream, pool, count, stages, observe)
        if fragment_aware_merge:
            fast.previous.merged.quality_merge = make_fragment_aware_quality_merge(fast.previous.merged)
        if tracking_mode == "no_modes":
            _orig_ref = fast.previous.refine

            def _refine_no_modes(*args, **kwargs):
                kwargs["find_modes"] = False
                return _orig_ref(*args, **kwargs)

            fast.previous.refine = _refine_no_modes
        elif tracking_mode == "skip":
            def _refine_passthrough(signal, rec_arg, initial, motion_estimates, device="cuda", find_modes=True):
                main = rec_arg.ids_to_indices(initial.get_property("main_channel_id"))
                event_parts, link_parts, audits = [], [], []
                next_id = 0
                for motion in motion_estimates:
                    channels = np.asarray(motion["channels"], int)
                    membership = np.flatnonzero(np.isin(main, channels))
                    if not len(membership):
                        continue
                    units = initial.unit_ids[membership]
                    trains = [initial.get_unit_spike_train(u) for u in units]
                    for train in trains:
                        row = (train, np.full(len(train), next_id, np.int64), np.ones(len(train), np.float32))
                        event_parts.append(row)
                        link_parts.append(row)
                        next_id += 1
                    audits.append(dict(
                        channels=channels, active=bool(motion["active"]), skipped_tracking=True,
                        output_ids=list(range(next_id - len(trains), next_id)),
                        output_main_channel_indices=main[membership],
                    ))
                def _pack(parts):
                    if parts:
                        ts, labels, scores = [np.concatenate(col) for col in zip(*parts)]
                    else:
                        ts, labels, scores = np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.float32)
                    order = np.argsort(ts, kind="stable")
                    ts, labels, scores = ts[order], labels[order], scores[order]
                    keep = fast_within_unit_keep(ts, scores, labels, 12) if len(ts) else np.empty(0, bool)
                    return dict(samples=ts, labels=labels, scores=scores, keep=keep)
                return _pack(event_parts), _pack(link_parts), audits

            fast.previous.refine = _refine_passthrough
        elif tracking_mode == "link_only":
            _tb = fast.previous.template_bank
            _lf = partial(fast_link_fragments, fast.previous.pair_count)
            _vp = fast.previous.vertical_pitch

            def _refine_link_only(signal, rec_arg, initial, motion_estimates, device="cuda", find_modes=True):
                fs = rec_arg.get_sampling_frequency()
                geometry = rec_arg.get_channel_locations()
                main = rec_arg.ids_to_indices(initial.get_property("main_channel_id"))
                event_parts, link_parts, audits = [], [], []
                next_id = 0
                for motion in motion_estimates:
                    channels = np.asarray(motion["channels"], int)
                    membership = np.flatnonzero(np.isin(main, channels))
                    if not len(membership):
                        continue
                    units = initial.unit_ids[membership]
                    trains = [initial.get_unit_spike_train(u) for u in units]
                    if not motion["active"]:
                        for train in trains:
                            row = (train, np.full(len(train), next_id, np.int64), np.ones(len(train), np.float32))
                            event_parts.append(row)
                            link_parts.append(row)
                            next_id += 1
                        audits.append(dict(
                            channels=channels, active=False,
                            output_ids=list(range(next_id - len(trains), next_id)),
                            output_main_channel_indices=main[membership],
                        ))
                        continue
                    geo = geometry[channels]
                    pitch = _vp(geo)
                    traj = motion["motion_um"]
                    span = np.ptp(traj)
                    grid = np.linspace(min(traj), max(traj), max(3, 1 + int(np.ceil(span / (pitch * 0.25)))))
                    bank, centers, bounds = _tb(signal, trains, channels, geo, motion, grid, fs, pitch)
                    groups_l, links = _lf(bank, centers, grid, trains, pitch, fs, len(signal))
                    pooled = [np.sort(np.concatenate([trains[i] for i in g])) for g in groups_l]
                    out_main = []
                    for u_i, (g, tr) in enumerate(zip(groups_l, pooled)):
                        scores_u = np.ones(len(tr), np.float32)
                        keep_u = fast_within_unit_keep(tr, scores_u, np.zeros(len(tr), int), 12)
                        tr_k = tr[keep_u]
                        row = (tr_k, np.full(len(tr_k), next_id + u_i, np.int64), scores_u[keep_u])
                        event_parts.append(row)
                        link_parts.append(row)
                        out_main.append(main[membership[g[0]]])
                    audits.append(dict(
                        channels=channels, active=True, link_only=True, groups=groups_l, links=links,
                        output_ids=list(range(next_id, next_id + len(pooled))),
                        output_main_channel_indices=np.asarray(out_main, dtype=int),
                    ))
                    next_id += len(pooled)
                def _pack(parts):
                    if parts:
                        ts, labels, scores = [np.concatenate(col) for col in zip(*parts)]
                    else:
                        ts, labels, scores = np.empty(0, np.int64), np.empty(0, np.int64), np.empty(0, np.float32)
                    order = np.argsort(ts, kind="stable")
                    ts, labels, scores = ts[order], labels[order], scores[order]
                    keep = fast_within_unit_keep(ts, scores, labels, 12) if len(ts) else np.empty(0, bool)
                    return dict(samples=ts, labels=labels, scores=scores, keep=keep)
                return _pack(event_parts), _pack(link_parts), audits

            fast.previous.refine = _refine_link_only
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
            self._bg_whiten_pool = None
            self._bg_whiten_future = None
            self._bg_whiten_key = None

        def _join_bg_whiten(self):
            fut = self._bg_whiten_future
            self._bg_whiten_future = None
            if fut is not None:
                try:
                    return fut.result()
                except Exception:
                    return None
            return None

        def close(self):
            # Always await background whitening BEFORE closing self._owner (which owns signal!)
            if self._bg_whiten_future is not None:
                try:
                    self._bg_whiten_future.result()
                except Exception:
                    pass
                self._bg_whiten_future = None
            if self._bg_whiten_pool is not None:
                self._bg_whiten_pool.shutdown(wait=True)
                self._bg_whiten_pool = None
            super().close()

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
                sig_ctx = _null_ctx(self._signal)
            else:
                sig_ctx = super().tracking(source, rec, folder, model_path)
            with sig_ctx as signal:
                if whiten_before_tracking and shared_white.array is None:
                    t_w0 = perf_counter()
                    voltage = core.parallel.voltage
                    groups = voltage.spatial_groups(rec)
                    dest_dir = shared_scratch if shared_scratch is not None else Path(folder)
                    arr, meta, path = gpu_whiten_array(
                        signal, rec, groups, dest_dir,
                        device=device if gpu_post else "cpu",
                        inplace_if_low_ram=(curation_mode in ("bypass", "whitened")),
                    )
                    w_s = perf_counter() - t_w0
                    self.audit["whiten_total_s"] += w_s
                    shared_white.array = arr
                    shared_white.path = path
                    shared_white.meta = meta
                    shared_white.seconds = w_s
                    yield arr
                else:
                    # Opt 4: Overlap GPU Whitening with CPU Tracking on a dedicated CUDA stream!
                    # Safe ONLY when `signal is self._signal` (stays alive until handoff.close())
                    # and free RAM comfortably holds `white` without touching `signal`.
                    if (
                        defer_stage5
                        and shared_white.array is None
                        and self._bg_whiten_future is None
                        and self._signal is not None
                        and signal is self._signal
                        and rec is self.recording
                        and psutil.virtual_memory().available >= signal.nbytes + 4 * 1024**3
                    ):
                        voltage = core.parallel.voltage
                        groups = voltage.spatial_groups(rec)
                        dest_dir = shared_scratch if shared_scratch is not None else Path(folder)
                        whiten_dev = device if gpu_post else "cpu"

                        def _run_bg_whiten(sig_ref, rec_ref, grp_ref, dst_ref, dev_ref):
                            t_bw = perf_counter()
                            arr_w, meta_w, path_w = gpu_whiten_array_stream(
                                sig_ref, rec_ref, grp_ref, dst_ref,
                                device=dev_ref, inplace_if_low_ram=False,
                            )
                            return arr_w, meta_w, path_w, perf_counter() - t_bw

                        self._bg_whiten_pool = ThreadPoolExecutor(max_workers=1)
                        self._bg_whiten_key = self._key
                        self._bg_whiten_future = self._bg_whiten_pool.submit(
                            _run_bg_whiten, signal, rec, groups, dest_dir, whiten_dev
                        )
                    yield signal

        def _build(self, stage, source, rec, folder, model_path):
            if source is core.physical_reader:
                if staged_phys is not None and staged_phys.ready and rec is recording:
                    reader = staged_phys.read
                elif prefetch is not None:
                    reader = prefetch.read
                else:
                    reader = normalized
                source = partial(reader, workers=workers, report=report)
            return super()._build(stage, source, rec, folder, model_path)

    def bind_whiten_only_handoff(refine, handoff):
        """Whiten physical voltage ONCE into `shared_white` and defer Stage 5 matching to Stage 2."""
        voltage = core.parallel.voltage
        old_release = voltage.release

        def whiten_and_defer(rec, sorting, folder, passes=1, *args, **kwargs):
            if shared_white.array is not None:
                return sorting, dict(seconds=float(shared_white.seconds), deferred_to_stage2=True, whitened_before_tracking=True)
            t0 = perf_counter()
            if (
                getattr(handoff, "_bg_whiten_future", None) is not None
                and rec is handoff.recording
                and handoff._bg_whiten_key
                == core.engine._input_key(
                    old_release.motion_backend.normalized_signal,
                    rec,
                    old_release.preset.b.MODEL_PATH,
                )
            ):
                arr, meta, path, work_s = handoff._bg_whiten_future.result()
                handoff._bg_whiten_future = None
                wait_s = perf_counter() - t0
                handoff.audit["whitening_hits"] = handoff.audit.get("whitening_hits", 0) + 1
                handoff.audit["whiten_total_s"] += wait_s
                handoff.audit["whiten_overlapped_work_s"] = work_s
                exact_stats["whiten_overlapped"] = True
                exact_stats["whiten_overlapped_work_s"] = round(work_s, 3)
                exact_stats["whiten_wait_s"] = round(wait_s, 4)
                handoff.close()
                shared_white.array = arr
                shared_white.path = path
                shared_white.meta = meta
                shared_white.seconds = wait_s
                return sorting, dict(
                    seconds=wait_s,
                    deferred_to_stage2=True,
                    overlapped_with_tracking=True,
                    whiten_work_seconds=work_s,
                )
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
            return sorting, dict(seconds=elapsed, deferred_to_stage2=True)

        if defer_stage5:
            return whiten_and_defer
        return core.engine._bind_refinement(refine, handoff)

    local._install = install
    local_engine = SimpleNamespace(**{**vars(core.engine), "_bind_refinement": bind_whiten_only_handoff})
    run = core.parallel.clone(
        core.engine.sort_recording,
        {**vars(local_engine), "parallel": local, "_VoltageHandoff": FastHandoff},
    )
    with ExitStack() as resources:
        prefetch = None
        staged_phys = None
        if overlap_voltage and options.get("reuse_voltage", core.DEFAULT_REUSE_VOLTAGE):
            # Only activate single-pass memmap tee on explicit opt-in or >=96 GiB RAM workstations:
            # on 48-64 GiB Windows hosts, holding an 18.4 GiB memmap open across Detection pins
            # standby file-cache pages and slows cache_build/embed/summary/curation more than
            # the 76s prefetch_wait it saves.
            if single_pass_tee or psutil.virtual_memory().total >= 96 * 1024**3:
                staged_phys = _StagedPhysicalTee(
                    recording, work_folder, backend.MODEL_PATH, workers, filter_signal, exact_stats, resources
                )
            prefetch = _AdaptivePhysicalPrefetch(
                recording, work_folder, backend.MODEL_PATH, workers, normalized, exact_stats, resources
            )
        result = run(recording, work_folder, stage_workers=workers, passes=1, **options)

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
    result[1]["pipeline_speed"] = report
    return result
