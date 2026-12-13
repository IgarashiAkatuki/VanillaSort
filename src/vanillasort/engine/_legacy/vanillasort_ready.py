"""VanillaSort with ready-neighborhood CPU clustering.

python vanillasort_ready.py RECORDING_FOLDER NEW_OUTPUT --precision bf16-edges32
Use --schedule serial for the frozen reference implementation.
"""

import argparse
import inspect
import os
import sys
from collections import deque
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np
from joblib.externals.loky import ProcessPoolExecutor
from joblib.externals.loky.process_executor import BrokenProcessPool


HERE = Path(__file__).resolve().parent
MAX_PENDING = 2


def _release():
    # Keep the CPU worker free of the experiment harness and the detector models.
    parent = str(HERE.parent / "vanillasort_mixed_precision_20261206")
    from vanillasort.engine._legacy import vanillasort_mixed

    return vanillasort_mixed


def _worker_ready(cluster):
    # Unpickling the actual numerical function loads its module before the first job.
    return cluster.__module__


def _fit(cluster, job):
    start = perf_counter()
    result, audit = cluster(*job)
    return result["labels"], audit, os.getpid(), start, perf_counter()


class _CpuWorker:
    """Keep process-wide BLAS limits and warning filters out of the GPU process."""

    def __init__(self, cluster):
        self.cluster = cluster
        self.pool = None
        self.fallback = None

    def __enter__(self):
        try:
            self.pool = ProcessPoolExecutor(max_workers=1)
            self.pool.submit(_worker_ready, self.cluster)
        except (BrokenProcessPool, OSError) as exc:
            self.fallback = str(exc)
        return self

    def submit(self, job):
        if self.fallback is None:
            try:
                return self.pool.submit(_fit, self.cluster, job)
            except (BrokenProcessPool, OSError) as exc:
                self.fallback = str(exc)
        return None

    def result(self, future, job):
        if future is not None:
            try:
                return future.result()
            except BrokenProcessPool as exc:
                self.fallback = str(exc)
        # A lost process can be retried from its immutable inputs. Exceptions
        # raised by the clustering algorithm itself propagate to the caller.
        return _fit(self.cluster, job)

    def close(self, failed=False):
        if self.pool is not None:
            self.pool.shutdown(wait=True, kill_workers=failed)
            self.pool = None

    def __exit__(self, exc_type, exc_value, traceback):
        self.close(failed=exc_type is not None)


def _destinations(patches, selected, channel_count):
    native_by_owner = np.full(channel_count, -1, np.intp)
    for i, (_, owners) in enumerate(patches):
        native_by_owner[owners] = i
    targets = [np.unique(native_by_owner[owners]) for _, owners in selected]
    flat = np.concatenate(targets)
    if np.any(flat < 0):
        raise ValueError("A detector owner has no native clustering neighborhood.")
    remaining = np.bincount(flat, minlength=len(patches))
    if np.any(remaining == 0):
        raise ValueError("A native clustering neighborhood has no detector source.")
    return targets, remaining


def _join(parts, nms, radius, frames):
    if not parts:
        return np.empty(0, np.int64), np.empty(0, np.float32)
    if len(parts) == 1:
        return parts[0]
    samples, scores = map(np.concatenate, zip(*parts))
    return nms(samples, scores, radius, frames)[:2]


def _overlap(first, second):
    """Intersection of two ordered lists of non-overlapping wall-time intervals."""
    i = j = 0
    total = 0.0
    while i < len(first) and j < len(second):
        a, b = first[i]
        c, d = second[j]
        total += max(0.0, min(b, d) - max(a, c))
        if b <= d:
            i += 1
        else:
            j += 1
    return total


def _ready_patches(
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
    # The frozen preset owns an assertion and an audit list inside its local
    # clustering callback. Return worker audits to that same list in native order.
    callback = backend["_cluster_job"]
    state = inspect.getclosurevars(callback).nonlocals.get("state")
    if not isinstance(state, dict) or state.get("gmm") != []:
        raise RuntimeError(
            "The installed preset has a different local-cluster audit interface."
        )
    if selected is None:
        raise ValueError("The ready schedule requires detector cover neighborhoods.")
    targets, remaining = _destinations(patches, selected, cache.channels)
    pieces = [[] for _ in patches]
    routed = [None] * len(patches)
    fits = [None] * len(patches)
    ready, pending = deque(), deque()
    detector_spans, embedding_spans, fit_spans = [], [], []
    counts = []
    before = after = completed_count = max_pending = 0
    params, config = context.params, context.config
    k = params["components"]

    def collect():
        index, job, future = pending.popleft()
        labels, audit, pid, start, end = worker.result(future, job)
        fits[index] = (labels, audit)
        fit_spans.append((pid, start, end))
        backend.get("print", print)(
            "GMM", f"{len(fit_spans)}/{len(patches)}", f"K{k}", flush=True
        )

    def feed(drain=False):
        nonlocal max_pending
        while ready:
            while pending and (pending[0][2] is None or pending[0][2].done()):
                collect()
            if len(pending) >= MAX_PENDING:
                if not drain:
                    return  # Keep the GPU running the next detector instead of waiting here.
                collect()
            index = ready.popleft()
            samples, scores = routed[index]
            start = perf_counter()
            features = backend["_embedding_inputs"](
                context, cache, patches[index][0], samples
            )
            job = (*features, samples, scores, cache.fs, k, params["seed"], config)
            future = worker.submit(job)
            pending.append((index, job, future))
            max_pending = max(max_pending, len(pending))
            end = perf_counter()
            timings["embedding_and_submit_seconds"] += end - start
            embedding_spans.append((start, end))

    for source, indices in zip(selected, targets):
        start = perf_counter()
        # Run the published owner/SNR recheck on only the destinations this
        # source can feed. Indices are in the same order as the global native list.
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
                    raise ValueError(
                        "Fewer events than the fixed local GMM component count"
                    )
                if count:
                    ready.append(i)
                completed_count += 1
        end = perf_counter()
        timings["detection_seconds"] += end - start
        detector_spans.append((start, end))
        counts.append(completed_count)
        feed()

    feed(drain=True)
    while pending:
        collect()
    worker.close()

    # NMS uses stable score ties. Publish by the original neighborhood ID,
    # regardless of readiness or the order in which the CPU finishes fits.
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
        max_jobs_in_flight=max_pending,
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


def _preset_hook(*args, **kwargs):
    # Rebound by the release to its per-call namespace after its gate, precision
    # and embedding monitors have been installed.
    backend = globals()
    return backend["_run_ready_patches"](backend, *args, **kwargs)


def _ready_entry(mixed, worker):
    """Bind the schedule after the per-recording precision/density policy is installed."""
    clone = mixed.release.preset.clone

    def gate_runner(policy, observation, captured):
        runner = mixed._gate_runner(policy, observation, captured)
        configure = runner.__globals__["configure_upstream"]

        def configured(upstream):
            entry = configure(upstream)
            private = entry.__globals__["fast"]
            private._run_ready_patches = partial(_ready_patches, worker)
            private._patch_events = clone(_preset_hook, vars(private))
            return entry

        return clone(runner, {**runner.__globals__, "configure_upstream": configured})

    return clone(mixed.sort_recording, {**vars(mixed), "_gate_runner": gate_runner})


def sort_recording(
    recording,
    work_folder,
    *,
    precision="fp32",
    device="cuda",
    passes=3,
    capture=None,
    schedule="ready",
):
    """Return sorting, audit, curation decisions, event ledger, and added events."""
    mixed = _release()
    if schedule not in ("ready", "serial"):
        raise ValueError("schedule must be 'ready' or 'serial'")
    mixed.check_device(precision, device)
    kwargs = dict(precision=precision, device=device, passes=passes, capture=capture)
    if (
        schedule == "serial"
        or mixed.torch.device(device).type != "cuda"
        or recording.get_num_channels() <= 4
    ):
        result = mixed.sort_recording(recording, work_folder, **kwargs)
        result[1]["speed"]["ready_gmm"] = dict(schedule="serial", requested=schedule)
        result[0].annotate(local_gmm_schedule="serial")
        return result

    with _CpuWorker(mixed.fast.b.pipeline.cluster) as worker:
        entry = _ready_entry(mixed, worker)
        result = entry(recording, work_folder, **kwargs)
    result[0].annotate(local_gmm_schedule="ready")
    return result


def main(argv):
    mixed = _release()
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--schedule", choices=("ready", "serial"), default="ready")
    parsed, rest = parser.parse_known_args(argv)
    if "-h" in rest or "--help" in rest:
        print("Local GMM --schedule choices: ready (default), serial.")
    run = partial(sort_recording, schedule=parsed.schedule)
    return mixed.release.preset.clone(
        mixed.main, {**vars(mixed), "sort_recording": run}
    )(rest)


if __name__ == "__main__":
    main(sys.argv[1:])
