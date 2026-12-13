"""Selective PCA refits for the default VanillaSort ready schedule."""

import sys
from collections import deque
from functools import partial
from numbers import Integral
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from vanillasort.engine._legacy import registration_and_gmm as cpu

GROUP_SIZE = 10
EXTRA_WINDOW = 4 * GROUP_SIZE


def _supported_fraction(result, sizes=None):
    labels = result["labels"]
    valid = np.any(result["templates"] != 0, axis=(2, 3)).all(axis=0)
    if sizes is None:
        sizes = np.bincount(labels, minlength=len(valid))
    return float(sizes[valid].sum() / len(labels))


def _first_fit(*job, gmm_seed=None):
    result, audit = cpu.cluster(*job, gmm_seed=gmm_seed)
    start = perf_counter()
    sizes = np.bincount(result["labels"], minlength=job[7])
    cutoff = job[0].shape[1] + job[1].shape[1] + 1
    risk = int(np.minimum(sizes, np.maximum(2 * cutoff - sizes, 0)).sum())
    eligible = (
        job[-1]["gmm"].get("covariance_type", "full") == "full"
        and np.count_nonzero(sizes < 2 * cutoff) >= 2
        and risk >= cutoff
    )
    audit["selective_retry"] = {
        "risk": risk if eligible else 0,
        "median_component_size": float(np.median(sizes)) if eligible else 0.0,
        "valid_mass": _supported_fraction(result, sizes) if eligible else 0.0,
        "check_s": perf_counter() - start,
        "selected": False,
        "attempted": False,
        "accepted": False,
    }
    return result, audit


def _refractory_dip(labels, samples, fs):
    # Compare P(same cluster | 8–20 ms) with P(same cluster | 0.4–2 ms).
    # Both partitions use exactly the same event pairs and the same shrinkage.
    dead, short, far_start, far_end = (
        round(seconds * fs) for seconds in (0.0004, 0.002, 0.008, 0.020)
    )
    near_all = near_same = far_all = far_same = 0
    for lag in range(1, len(samples)):
        delta = samples[lag:] - samples[:-lag]
        if delta.min() > far_end:
            break
        inside = (delta > dead) & (delta <= short)
        outside = (delta >= far_start) & (delta <= far_end)
        same = labels[lag:] == labels[:-lag]
        near_all += int(inside.sum())
        far_all += int(outside.sum())
        near_same += int(np.count_nonzero(same & inside))
        far_same += int(np.count_nonzero(same & outside))
    mass = np.bincount(labels) / len(labels)
    control = (far_same + 8 * float(mass @ mass)) / (far_all + 8)
    return (near_all * control - near_same) / (near_all + 8), near_same


def _second_fit(job, labels, first, seed, *, return_candidate=False):
    features, auxiliary, _, _, samples, _, fs, _, _, _ = job
    start = perf_counter()
    info = {"attempted": False, "accepted": False}
    result = audit = None
    try:
        with threadpool_limits(1):
            centered = features.astype(np.float64)
            centered -= centered.mean(axis=0)
            eigenvalues, vectors = np.linalg.eigh(centered.T @ centered)
            energy = np.maximum(eigenvalues[::-1], 0)
            total = energy.sum()
            variance_dim = int(np.searchsorted(np.cumsum(energy), 0.95 * total)) + 1
            sample_dim = max(
                4, int(first["median_component_size"] // 4) - auxiliary.shape[1]
            )
            dim = max(1, min(variance_dim, sample_dim, 16, features.shape[1]))
            if total > 1e-12 and dim < features.shape[1]:
                reduced = (centered @ vectors[:, -dim:]).astype(np.float32)
                alt = (seed + 1) % (2**32)
                info.update(
                    attempted=True,
                    alt_seed=alt,
                    embedding_components=dim,
                    embedding_variance_retained=float(energy[:dim].sum() / total),
                )
                result, audit = cpu.cluster(reduced, *job[1:], gmm_seed=alt)
                before, old_violations = _refractory_dip(labels, samples, fs)
                after, new_violations = _refractory_dip(result["labels"], samples, fs)
                gain = after - before
                support_gain = _supported_fraction(result) - first["valid_mass"]
                improves = (gain >= 0.02 and support_gain >= -0.05) or (
                    support_gain >= 0.08 and gain >= -0.01
                )
                info.update(
                    accepted=bool(
                        audit["converged"]
                        and new_violations <= old_violations
                        and improves
                    ),
                    score_change=gain,
                    support_change=support_gain,
                    near_same_change=new_violations - old_violations,
                )
    except np.linalg.LinAlgError as exc:
        info["numerical_failure"] = type(exc).__name__
    except ValueError as exc:
        if "ill-defined empirical covariance" not in str(exc):
            raise
        info["numerical_failure"] = "ill-defined empirical covariance"
    info["worker_s"] = perf_counter() - start
    if info["accepted"] or (return_candidate and "score_change" in info):
        return result["labels"], audit, info
    return None, None, info


def _validate_retry_every(value, *, allow_off=False):
    minimum = 0 if allow_off else 1
    if (
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or not minimum <= value <= GROUP_SIZE
    ):
        raise ValueError(
            f"gmm_retry_every must be an integer between {minimum} and {GROUP_SIZE}."
        )
    return int(value)


def _extra_quota(start, stop, every):
    """Budget above the original one-per-ten allowance in this aligned window."""
    return stop // every - start // every - (stop // GROUP_SIZE - start // GROUP_SIZE)


def _budget_pool(parallel, workers, report, *, retry_every=GROUP_SIZE):
    ready = cpu.ready_pool(parallel, workers, report)
    higher_budget = retry_every < GROUP_SIZE
    # One spare slot covers the rounding of incomplete final windows. Only a
    # bounded number of wave/feature buffers survive the original group of ten.
    runner_limit = (
        (EXTRA_WINDOW + retry_every - 1) // retry_every - EXTRA_WINDOW // GROUP_SIZE + 1
    )

    class BudgetWorker(ready._CpuWorker):
        def __enter__(self):
            self.best = None
            self.count = 0
            self.retries = deque()
            self.window_start = 0
            self.runners = []
            return super().__enter__()

        def start(self):
            if self.pool is not None or self.fallback is not None:
                return
            actual = self.cluster
            try:
                self.cluster = partial(
                    cpu.cluster, gmm_seed=actual.keywords["gmm_seed"]
                )
                super().start()
            finally:
                self.cluster = actual

        def _finish_one(self):
            future, job, labels, audit = self.retries.popleft()
            entry = audit["selective_retry"]
            if future is not None:
                try:
                    replacement, new_audit, info = future.result()
                except ready.BrokenProcessPool as exc:
                    self.fallback = str(exc)
                    future = None
            if future is None:
                replacement, new_audit, info = _second_fit(
                    job, labels, entry, audit["seed"]
                )
            entry.update(info)
            if entry["accepted"]:
                # The ready scheduler consumes these arrays only after closing the pool.
                labels[:] = replacement
                audit.clear()
                audit.update(new_audit, selective_retry=entry)

        def _submit_candidate(self, candidate, slot):
            if len(self.retries) >= min(2, workers):
                self._finish_one()
            _, job, labels, audit = candidate
            entry = audit["selective_retry"]
            entry["selected"] = True
            entry["budget_slot"] = slot
            future = None
            if self.pool is not None and self.fallback is None:
                try:
                    future = self.pool.submit(
                        _second_fit, job, labels, entry, audit["seed"]
                    )
                except (ready.BrokenProcessPool, OSError) as exc:
                    self.fallback = str(exc)
            self.retries.append((future, job, labels, audit))

        def _keep_runner(self, candidate):
            if candidate is not None:
                self.runners.append(candidate)
                self.runners.sort(
                    key=lambda c: (-c[0], c[3]["selective_retry"]["order"])
                )
                del self.runners[runner_limit:]

        def _finish_window(self):
            quota = _extra_quota(self.window_start, self.count, retry_every)
            for candidate in self.runners[:quota]:
                self._submit_candidate(candidate, "extra")
            self.runners.clear()
            self.window_start = self.count

        def result(self, future, job):
            output = super().result(future, job)
            labels, audit = output[:2]
            entry = audit["selective_retry"]
            entry["order"] = self.count
            self.count += 1
            risk = entry["risk"]
            if risk:
                candidate = (risk, job, labels, audit)
                if self.best is None or risk > self.best[0]:
                    if higher_budget:
                        self._keep_runner(self.best)
                    self.best = candidate
                elif higher_budget:
                    self._keep_runner(candidate)
            if self.count % GROUP_SIZE == 0:
                if self.best is not None:
                    self._submit_candidate(self.best, "base")
                    self.best = None
                if higher_budget and self.count % EXTRA_WINDOW == 0:
                    self._finish_window()
            return output

        def close(self, failed=False):
            try:
                if not failed:
                    if higher_budget and self.count > self.window_start:
                        self._keep_runner(self.best)
                        self._finish_window()
                    while self.retries:
                        self._finish_one()
            except BaseException:
                failed = True
                raise
            finally:
                self.best = None
                self.runners.clear()
                self.retries.clear()
                super().close(failed=failed)

    ready._CpuWorker = BudgetWorker
    return ready


def retry_report(fits, every, enabled):
    entries = [fit["selective_retry"] for fit in fits] if enabled else []
    result = dict(
        policy="reduced",
        enabled=enabled,
        groups_of=GROUP_SIZE,
        retry_every=every,
        retry_cap=len(fits) // every if enabled else 0,
        neighborhoods=len(fits),
        selected=sum(e["selected"] for e in entries),
        extra_fits=sum(e["attempted"] for e in entries),
        accepted=sum(e["accepted"] for e in entries),
        check_worker_s=sum(e["check_s"] for e in entries),
        retry_worker_s=sum(e.get("worker_s", 0) for e in entries),
    )
    if not enabled:
        result["reason"] = "disabled by caller" if not every else "serial schedule"
    return result


def sort_recording(
    recording,
    work_folder,
    *,
    cpu_threads=4,
    gmm_workers=4,
    gmm_seed=0,
    gmm_retry_every=GROUP_SIZE,
    precision="fp32",
    device="cuda",
    passes=2,
    template_recall_z=5.2,
    capture=None,
    schedule="ready",
    observe=None,
    reuse_voltage=True,
):
    """Sort a recording and include eligibility, actual retries and decisions in its audit."""
    from vanillasort.engine._legacy import vanillasort_pipeline as base

    return base.sort_recording(
        recording,
        work_folder,
        cpu_threads=cpu_threads,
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
    )


def main(argv=None):
    from vanillasort.engine._legacy import vanillasort_pipeline as base

    return base.main(argv)


if __name__ == "__main__":
    # Give spawned workers a stable importable module name under the Windows CLI.
    from vanillasort.engine._legacy.vanillasort_selective_gmm import main as launch

    launch(sys.argv[1:])
