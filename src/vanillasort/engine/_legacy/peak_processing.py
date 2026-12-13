"""Per-recording sparse peak processing for motion estimation and the neural detector."""

import os
from collections import deque
from concurrent.futures import wait
from contextlib import ExitStack, contextmanager
from functools import partial
from multiprocessing.shared_memory import SharedMemory
from types import SimpleNamespace

import numpy as np
import psutil
from joblib.externals.loky import ProcessPoolExecutor
from joblib.externals.loky.process_executor import BrokenProcessPool
from numba import njit
from scipy.ndimage import maximum_filter1d
from scipy.signal import butter, find_peaks, sosfiltfilt
from scipy.spatial.distance import cdist


@njit(cache=True, nogil=True)
def dominant(neg, times, channel, neighbors, half_width, tolerance):
    """Same finite float32 decision as a centered maximum filter followed by neighbor max."""
    keep = np.empty(len(times), dtype=np.bool_)
    for i, t in enumerate(times):
        value = neg[t, channel]
        start = max(0, t - half_width)
        stop = min(len(neg), t + half_width + 1)
        strongest = True
        for ch in neighbors:
            for frame in range(start, stop):
                if value < neg[frame, ch] - tolerance:
                    strongest = False
                    break
            if not strongest:
                break
        keep[i] = strongest
    return keep


def owner_peaks(neg, neighbors, height, distance, first, last, half_width, eps):
    # Keep SciPy's peak detection, plateau and equal-height distance tie behavior.
    # On a nonfinite block use the reference envelope's NaN behavior.
    envelope = None
    if not np.isfinite(neg).all():
        envelope = maximum_filter1d(
            neg, size=2 * half_width + 1, axis=0, mode="nearest"
        )
    for ch, near in enumerate(neighbors):
        times = find_peaks(neg[:, ch], height=height, distance=distance)[0]
        times = times[(times >= first) & (times < last)]
        if envelope is None:
            mask = dominant(neg, times, ch, near, half_width, neg.dtype.type(eps))
        else:
            mask = neg[times, ch] >= envelope[times[:, None], near].max(axis=1) - eps
        if mask.any():
            yield ch, times[mask]


def _worker_count(requested, blocks, block_bytes):
    # Leave room for the recording, returned events and the main process.
    per_process = 192 * 1024**2 + block_bytes
    return max(
        1,
        min(requested, blocks, psutil.virtual_memory().available // (2 * per_process)),
    )


@contextmanager
def _executor(lanes):
    if lanes == 1:
        yield None
        return
    env = {
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "BLIS_NUM_THREADS": "1",
        "NUMEXPR_NUM_THREADS": "1",
    }
    with ProcessPoolExecutor(max_workers=lanes, env=env) as pool:
        yield pool


def _shared_job(fn, block, name, shape, dtype):
    with _shared_view(name, shape, dtype) as values:
        return os.getpid(), fn(values, block)


@contextmanager
def _shared_view(name, shape, dtype):
    handle = SharedMemory(name=name)
    try:
        values = np.ndarray(shape, dtype=dtype, buffer=handle.buf, order="F")
        values.flags.writeable = False
        yield values
    finally:
        handle.close()


def _blocks(frames, width, halo):
    return [
        (
            start,
            min(frames, start + width),
            max(0, start - halo),
            min(frames, start + width + halo),
        )
        for start in range(0, frames, width)
    ]


def _map_blocks(blocks, load, calculate, pool, lanes, audit):
    """Only slot descriptors enter the process queue. Reuse slots after their own future completes."""
    audit.update(blocks=len(blocks), process_limit=lanes, worker_pids=[])
    if pool is None:
        return [calculate(load(bounds[2], bounds[3]), bounds) for bounds in blocks]
    largest = max(hi - lo for _, _, lo, hi in blocks)
    pids, rows, pending = set(), [], deque()
    with ExitStack() as storage:
        try:
            for bounds in blocks:
                lo, hi = bounds[2:]
                if len(pending) == lanes:
                    slot, future = pending.popleft()
                    pid, result = future.result()
                    rows.append(result)
                    pids.add(pid)
                else:
                    slot = None
                values = load(lo, hi)
                if slot is None:
                    slot = SharedMemory(
                        create=True,
                        size=largest * values.shape[1] * values.dtype.itemsize,
                    )
                    storage.callback(slot.close)
                    storage.callback(slot.unlink)
                view = np.ndarray(
                    values.shape, dtype=values.dtype, buffer=slot.buf, order="F"
                )
                np.copyto(view, values, casting="no")
                future = pool.submit(
                    _shared_job,
                    calculate,
                    bounds,
                    slot.name,
                    values.shape,
                    values.dtype.str,
                )
                pending.append((slot, future))
                del view, values
            while pending:
                _, future = pending.popleft()
                pid, result = future.result()
                rows.append(result)
                pids.add(pid)
        finally:
            # Some futures may still open their named slot after another one fails.
            if pending:
                wait([future for _, future in pending])
    audit["worker_pids"] = sorted(pids)
    return rows


def _landmark_block(
    raw, bounds, *, sos, sigma, neighbors, half_ms, delta, geometry, fs
):
    first, last, lo, _ = bounds
    z = (sosfiltfilt(sos, raw, axis=0) / sigma).astype("float32")
    neg = np.negative(z, order="F")
    rows = []
    for ch, times in owner_peaks(
        neg,
        neighbors,
        6.0,
        half_ms,
        max(half_ms, first - lo),
        min(len(z) - half_ms, last - lo),
        5,
        1e-6,
    ):
        near = neighbors[ch]
        waves = z[(times[:, None] + delta)[..., None], near]
        amplitude = np.maximum(np.ptp(waves, axis=1) - 2.5, 0.0) ** 1.25
        com = (
            amplitude
            @ geometry[near]
            / np.maximum(amplitude.sum(axis=1, keepdims=True), 1e-8)
        )
        peak = neg[times, ch]
        shape = (z[times + 6, ch] - z[times - 6, ch]) / peak
        rows.append(
            np.column_stack(
                ((times + lo) / fs, com[:, 1], com[:, 0], np.log(peak), shape)
            )
        )
    return np.concatenate(rows) if rows else np.empty((0, 5))


def localize(recording, channels, geometry, pitch, read_physical, *, workers, audit):
    fs, n = recording.get_sampling_frequency(), recording.get_num_samples()
    half_ms = max(2, round(0.0005 * fs))
    radius = np.clip(3.2 * pitch, 35.0, 100.0)
    neighbors = [np.flatnonzero(row) for row in cdist(geometry, geometry) <= radius]
    sos = butter(
        3, [300.0, min(5000.0, 0.45 * fs)], btype="bandpass", fs=fs, output="sos"
    )
    width = min(n, round(0.15 * fs))
    if width < 50:
        return np.empty((0, 5))
    noise = []
    for start in np.linspace(0, n - width, min(12, max(1, n // width))).astype(int):
        x = sosfiltfilt(
            sos, read_physical(recording, start, start + width, channels), axis=0
        )
        noise.append(np.median(np.abs(x - np.median(x, axis=0)), axis=0) * 1.4826)
    sigma = np.maximum(np.median(noise, axis=0), 1e-6)
    delta = np.arange(-half_ms, half_ms + 1)
    block, halo = round(2 * fs), max(100, round(0.01 * fs))
    blocks = _blocks(n, block, halo)
    lanes = _worker_count(
        workers, len(blocks), min(n, block + 2 * halo) * len(channels) * 48
    )

    def load(lo, hi):
        return read_physical(recording, lo, hi, channels)

    calc = partial(
        _landmark_block,
        sos=sos,
        sigma=sigma,
        neighbors=neighbors,
        half_ms=half_ms,
        delta=delta,
        geometry=geometry,
        fs=fs,
    )
    log = {}
    audit.append(log)
    try:
        with _executor(lanes) as pool:
            rows = _map_blocks(blocks, load, calc, pool, lanes, log)
    except (BrokenProcessPool, OSError, MemoryError) as exc:
        if lanes == 1:
            raise
        log["fallback"] = type(exc).__name__
        rows = _map_blocks(blocks, load, calc, None, 1, log)
    return np.concatenate(rows) if rows else np.empty((0, 5))


def _waveform_block(neg, bounds, *, neighbors, frames):
    start, end, lo, _ = bounds
    rows = []
    for ch, times in owner_peaks(
        neg, neighbors, 4.5, 14, start - lo, end - lo, 6, 1e-5
    ):
        times = times + lo
        times = times[(times >= 28) & (times < frames - 42)]
        if len(times):
            rows.append(np.column_stack((times, np.full(len(times), ch))))
    return np.concatenate(rows) if rows else np.empty((0, 2), int)


def _waveform_peaks(signal, channels, geometry, pitch, fs, pool, lanes, log):
    radius = np.clip(3.2 * pitch, 40.0, 100.0)
    neighbors = [np.flatnonzero(row) for row in cdist(geometry, geometry) <= radius]
    block = round(fs * 2)

    def load(lo, hi):
        return -signal[lo:hi, channels]

    calc = partial(_waveform_block, neighbors=neighbors, frames=len(signal))
    rows = _map_blocks(_blocks(len(signal), block, 24), load, calc, pool, lanes, log)
    points = np.concatenate(rows) if rows else np.empty((0, 2), int)
    return points[np.argsort(points[:, 0], kind="stable")]


def _waveform_workers(signal, channels, fs, workers):
    block = round(fs * 2)
    n = len(signal)
    return _worker_count(
        workers, (n + block - 1) // block, min(n, block + 48) * len(channels) * 16
    )


def local_peaks(signal, channels, geometry, pitch, fs, *, workers, audit):
    lanes = _waveform_workers(signal, channels, fs, workers)
    log = {}
    audit.append(log)
    with _executor(lanes) as pool:
        return _waveform_peaks(signal, channels, geometry, pitch, fs, pool, lanes, log)


def _depth_modes(classifier, features, times, depths, mid, step):
    modes = classifier(
        min_cluster_size=45,
        min_samples=12,
        cluster_selection_method="leaf",
        allow_single_cluster=False,
        copy=False,
    ).fit_predict(features)
    groups = []
    for mode in np.unique(modes[modes >= 0]):
        mask = modes == mode
        if mid - step / 2 <= float(np.median(depths[mask])) < mid + step / 2:
            groups.append(times[mask])
    return os.getpid(), groups


def _discover(module, signal, channels, geometry, motion, pitch, fs, pool, lanes, log):
    points = _waveform_peaks(signal, channels, geometry, pitch, fs, pool, lanes, log)
    log["classification_worker_pids"] = []
    if len(points) < 100:
        return [], {"native_peaks": len(points), "waveform_modes": 0}
    projected, centers, shape, amp = module.waveform_features(
        signal, channels, geometry, motion, pitch, fs, points
    )
    step = 3 * pitch
    ymin = step * np.floor(centers[:, 1].min() / step)
    groups, pending, classifier_pids = [], deque(), set()

    def collect(future):
        pid, found = future.result()
        classifier_pids.add(pid)
        groups.extend(found)

    # Keep the LAPACK eigensystems on the caller, which also owns the full waveform arrays.
    # Send each child only its depth bin, then collect bins in their original order.
    for mid in np.arange(ymin, centers[:, 1].max() + step, step):
        ids = np.flatnonzero(np.abs(centers[:, 1] - mid) <= 1.05 * step)
        if len(ids) < 90:
            continue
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
        args = (module.HDBSCAN, features, points[ids, 0], centers[ids, 1], mid, step)
        if pool is None:
            groups.extend(_depth_modes(*args)[1])
        else:
            pending.append(pool.submit(_depth_modes, *args))
            if len(pending) >= lanes:
                collect(pending.popleft())
    while pending:
        collect(pending.popleft())
    log["classification_worker_pids"] = sorted(classifier_pids)
    return groups, {"native_peaks": len(points), "waveform_modes": len(groups)}


def discover(
    module, stage_pool, signal, channels, geometry, motion, pitch, fs, *, workers, audit
):
    lanes = _waveform_workers(signal, channels, fs, workers)
    args = (module, signal, channels, geometry, motion, pitch, fs)
    log = {}
    audit.append(log)
    try:
        with _executor(lanes) as pool:
            return _discover(*args, pool, lanes, log)
    except (BrokenProcessPool, OSError, MemoryError) as exc:
        if lanes == 1:
            raise
        log["fallback"] = type(exc).__name__
        return _discover(*args, None, 1, log)


def install_motion(prior, clone, workers, report):
    audit = report["drift_peak_processing"] = {
        "requested_processes": workers,
        "localization": [],
        "discovery": [],
    }
    # The per-recording gate may have rebound estimate_group in the function's globals.
    estimator = prior.estimate_recording
    group = estimator.__globals__["estimate_group"]
    find = partial(localize, workers=workers, audit=audit["localization"])
    adapted = clone(group, dict(group.__globals__, localize=find))
    prior.estimate_recording = clone(
        estimator, dict(estimator.__globals__, estimate_group=adapted)
    )
    prior.local_peaks = partial(local_peaks, workers=workers, audit=audit["discovery"])
    return partial(discover, audit=audit["discovery"])


def merge_chunk_peaks(
    indices, scores, refractory_samples, timeline_length, *, reference, audit
):
    """Resolve isolated conflicts directly and preserve the original greedy NMS for complex input."""
    t = np.asarray(indices, dtype=np.int64).reshape(-1)
    s = np.asarray(scores, dtype=np.float32).reshape(-1)
    simple = len(t) == len(s) and (
        not len(t)
        or (
            t[0] >= 0
            and t[-1] < timeline_length
            and np.all(t[1:] > t[:-1])
            and np.isfinite(s).all()
        )
    )
    if simple:
        gaps = np.diff(t)
        left = np.flatnonzero(gaps <= max(0, int(refractory_samples)))
        simple = not np.any(np.diff(left) == 1)
    if simple:
        if len(left):
            keep = np.ones(len(t), dtype=bool)
            # The reference visits stable descending scores, so ties choose the earlier sample.
            drop = np.where(s[left] >= s[left + 1], left + 1, left)
            keep[drop] = False
            result = t[keep], s[keep], len(drop)
        else:
            result = t.copy(), s.copy(), 0
        audit["fast_calls"] += 1
    else:
        result = reference(t, s, refractory_samples, timeline_length)
        audit["reference_calls"] += 1
    audit["input_peaks"] += len(t)
    audit["removed_peaks"] += result[2]
    return result


def _detector_with_chunk_merge(*args, **kwargs):
    # The published sorter clones this function into the final per-recording namespace,
    # after installing its gate, precision policy and routing monitor.
    namespace = globals()
    detect = namespace.get("_bound_chunk_detector")
    if detect is None:
        detect = namespace["_bind_chunk_detector"](namespace)
        namespace["_bound_chunk_detector"] = detect
    return detect(*args, **kwargs)


def _sort_with_detector_streams(recording, work_folder, **options):
    # Bind after the outer preset installs its gate, routing and GMM callbacks.
    # Passing the mode at entry also sets the native cache key, OOM policy and audit.
    namespace = globals()
    device = namespace["torch"].device(options.get("device", "cuda"))
    options["detector_execution"] = "streams2" if device.type == "cuda" else "serial"
    sort = namespace["_bind_detector_schedule"](namespace)
    return sort(recording, work_folder, **options)


def install_detector(fast, clone, report):
    audit = report["detector_cross_chunk_nms"] = {
        "fast_calls": 0,
        "reference_calls": 0,
        "input_peaks": 0,
        "removed_peaks": 0,
    }
    original = fast._detect

    def bind(namespace):
        backend = namespace["b"]
        merge = partial(
            merge_chunk_peaks, reference=backend.ops.global_refractory_nms, audit=audit
        )
        ops = SimpleNamespace(**dict(vars(backend.ops), global_refractory_nms=merge))
        private_backend = SimpleNamespace(**dict(vars(backend), ops=ops))
        return clone(original, dict(namespace, b=private_backend))

    fast._bind_chunk_detector = bind
    fast._detect = clone(_detector_with_chunk_merge, vars(fast))
    fast._bind_detector_schedule = partial(clone, fast.sort_recording)
    fast.sort_recording = clone(_sort_with_detector_streams, vars(fast))


@njit(cache=True, nogil=True)
def _candidate_mask(scores, floor, eligible, times, units):
    n, count = scores.shape
    occupied = np.zeros((n, count), np.bool_)
    for i, t in enumerate(times):
        occupied[max(0, t - 24) : min(n, t + 25), units[i]] = True
    possible = np.zeros((n, count), np.bool_)
    finite = True
    for t in range(n):
        for u in range(count):
            value = scores[t, u]
            if not np.isfinite(value):
                finite = False
            elif eligible[u] and value >= floor[u] and not occupied[t, u]:
                for j in range(max(0, t - 3), min(n, t + 4)):
                    if scores[j, u] > value:
                        break
                else:
                    possible[t, u] = True
    return possible, occupied, finite


def voltage_block(parallel, signal, model, tt, uu, b0):
    """Evaluate the same 1 s halo, in time-major tie order, using a sparse peak test."""
    voltage = parallel.voltage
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
    amp, _ = parallel._fit_voltage(residual, h, channels, power, rep, t, u, order)
    scores = voltage.projected_scores(residual, h, channels)
    sigma = np.maximum(voltage.mad(scores[::11]), 0.01)
    floor = np.maximum(3.9 * sigma, 0.34 * power)
    eligible = rep >= 0.50
    possible, occupied, finite = _candidate_mask(scores, floor, eligible, t, u)
    if not finite:
        possible = (scores >= floor) & (
            scores == maximum_filter1d(scores, size=7, axis=0, mode="nearest")
        )
        possible &= eligible & ~occupied
    st, su = np.nonzero(possible)
    priority = np.argsort(-scores[st, su] / sigma[su], kind="stable")
    nt, nu, features = parallel._find_voltage(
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
    original = t + lo
    interior = (original >= b0) & (original < b1)
    return (
        nt[keep],
        nu[keep],
        features[keep],
        original[interior],
        u[interior],
        amp[interior],
        rep[u[interior]],
    )
