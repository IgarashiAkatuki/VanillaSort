"""Recording-scoped registration and local CPU clustering for VanillaSort."""

import inspect
import warnings
from contextlib import contextmanager
from functools import cache, partial
from numbers import Integral
from types import SimpleNamespace

import numpy as np


def _trimmed_templates(
    waves, labels, posterior, folds, scores, k, config, fraction, tie_seed
):
    """Build the final cross-fold templates and validate even the discarded core waves."""
    from vanillasort import ops

    config.validate()
    n, width, channels = waves.shape
    length = config.before + config.after
    if width != length + 2 * config.max_shift:
        raise ValueError("Wrong padded waveform width")
    if any(np.shape(value) != (n,) for value in (labels, posterior, folds)):
        raise ValueError("Core metadata length mismatch")
    if (
        np.any(labels < 0)
        or np.any(labels >= k)
        or not np.isin(folds, [0, 1]).all()
        or not np.isfinite(posterior).all()
        or np.any(posterior < 0)
        or np.any(posterior > 1)
    ):
        raise ValueError("Invalid labels/folds/posteriors")
    templates = np.zeros((2, k, length, channels), dtype=np.float64)
    counts = np.zeros((2, k), dtype=np.int64)
    details = []
    for fold in (0, 1):
        eligible = (folds != fold) & (posterior >= config.core_posterior)
        for unit in range(k):
            ids = np.flatnonzero(eligible & (labels == unit))
            counts[fold, unit] = len(ids)
            if len(ids) < config.min_core_events:
                continue
            if len(ids) > config.max_template_events:
                ids = ids[
                    np.linspace(0, len(ids) - 1, config.max_template_events).astype(int)
                ]
            core = np.asarray(
                waves[ids, config.max_shift : config.max_shift + length], np.float64
            )
            if not np.isfinite(core).all():
                raise ValueError("Nonfinite core waveform")
            drop = ops._lowest_score_mask(
                scores[ids],
                int(np.floor(fraction * len(ids))),
                tie_seed + 2 * unit + fold,
            )
            retained = core[~drop]
            counts[fold, unit] = len(retained)
            fallback = len(retained) < config.min_core_events
            if not fallback:
                retained -= retained.mean(axis=1, keepdims=True)
                template = np.median(retained, axis=0)
                template -= template.mean(axis=0, keepdims=True)
                fallback = np.square(template).sum() <= 1e-12
                if not fallback:
                    templates[fold, unit] = template
            if fallback:
                counts[fold, unit] = 0
            details.append(
                {
                    "target_fold": fold,
                    "cluster": unit,
                    "core_pool": len(ids),
                    "retained": len(retained),
                    "fallback_C": bool(fallback),
                }
            )
    return templates, counts, details


@cache
def _cluster_libraries():
    """Load the numerical stack once, before a new worker takes its first timed fit."""
    from scipy.special import logsumexp
    from sklearn.mixture import GaussianMixture
    from threadpoolctl import threadpool_limits
    from vanillasort import ops

    return GaussianMixture, logsumexp, threadpool_limits, ops


def _bounded_residual_assign(ops, joint, waves, folds, templates, counts, config):
    """Keep the original top-component decisions and residual diagnostics."""
    config.validate()
    n, k = joint.shape
    expected_shape = (n, config.before + config.after + 2 * config.max_shift)
    if (
        waves.dtype != np.float32
        or not n
        or waves.ndim != 3
        or waves.shape[:2] != expected_shape
        or templates.shape != (2, k, config.before + config.after, waves.shape[2])
        or counts.shape != (2, k)
        or folds.shape != (n,)
        or not np.isfinite(joint).all()
        or not np.isfinite(waves).all()
        or not np.isfinite(templates).all()
        or np.max(np.abs(templates), initial=0.0) > 1e40
        or config.amplitude_max > 1e6
        or config.residual_weight > 1e6
        or config.residual_weight == 0
        or config.max_log_evidence == 0
    ):
        return ops.residual_assign(joint, waves, folds, templates, counts, config)
    initial = np.argmax(joint, axis=1).astype(np.int32)
    labels = initial.copy()
    candidates = min(k, config.top_components)
    valid = (counts >= config.min_core_events) & (
        np.square(templates).sum(axis=(2, 3)) > 1e-12
    )
    eligible_count = shifted = at_bound = 0
    gains, costs = [], []
    for begin in range(0, n, config.batch_size):
        batch = joint[begin : begin + config.batch_size]
        fold = folds[begin : begin + len(batch)]
        top = np.argsort(-batch, axis=1, kind="stable")[:, :candidates]
        rows = np.flatnonzero(valid[fold[:, None], top].all(axis=1))
        eligible_count += len(rows)
        if not len(rows) or candidates < 2:
            continue
        # The leading component gets exactly zero bonus. Even at the cap a
        # runner-up that only ties loses to the first component in argmax.
        rows = rows[
            batch[rows, top[rows, 1]] + config.max_log_evidence
            > batch[rows, top[rows, 0]]
        ]
        if not len(rows):
            continue
        top = top[rows]
        errors, scales, shifts = ops.minimum_residual(
            waves[begin + rows], templates[fold[rows, None], top], config
        )
        feature_score = np.take_along_axis(batch[rows], top, axis=1)
        bonus = np.clip(
            config.residual_weight * (errors[:, :1] - errors),
            -config.max_log_evidence,
            config.max_log_evidence,
        )
        selected = np.argmax(feature_score + bonus, axis=1)
        labels[begin + rows] = top[np.arange(len(rows)), selected]
        changed = np.flatnonzero(selected != 0)
        if len(changed):
            choice = selected[changed]
            gains.append(errors[changed, 0] - errors[changed, choice])
            costs.append(feature_score[changed, 0] - feature_score[changed, choice])
            shifted += int(np.count_nonzero(shifts[changed, choice]))
            amp = scales[changed, choice]
            at_bound += int(
                np.count_nonzero(
                    np.isclose(amp, config.amplitude_min)
                    | np.isclose(amp, config.amplitude_max)
                )
            )

    def quantiles(values):
        return (
            np.quantile(np.concatenate(values), [0, 0.25, 0.5, 0.75, 1]).tolist()
            if values
            else None
        )

    changed_count = int(np.count_nonzero(labels != initial))
    audit = dict(
        events=n,
        changed_events=changed_count,
        changed_fraction=changed_count / n,
        eligible_events=eligible_count,
        invalid_template_slots=int(np.count_nonzero(~valid)),
        changed_residual_gain_quantiles=quantiles(gains),
        changed_log_prior_cost_quantiles=quantiles(costs),
        changed_events_nonzero_shift=shifted,
        changed_events_amplitude_at_bound=at_bound,
        noise_events=0,
        assigned_units=int(np.unique(labels).size),
        event_times_modified=False,
        iterations=1,
        procedure_completed=True,
    )
    return labels, audit


def validate_gmm_seed(value):
    if (
        isinstance(value, bool)
        or not isinstance(value, Integral)
        or not 0 <= value <= 2**32 - 1
    ):
        raise ValueError("gmm_seed must be an integer from 0 to 4294967295.")
    return int(value)


def cluster(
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
):
    """Fit once and reuse sklearn's final training assignments for residual classification."""
    GaussianMixture, logsumexp, threadpool_limits, ops = _cluster_libraries()
    if gmm_seed is not None:
        seed = gmm_seed
    if len(features) < components:
        raise ValueError(
            f"{len(features)} candidates are fewer than K={components}; do not silently change K"
        )
    x = np.ascontiguousarray(np.column_stack((features.astype(np.float64), auxiliary)))
    with threadpool_limits(limits=1), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        gmm = GaussianMixture(
            n_components=components, random_state=seed, **config["gmm"]
        )
        initial = gmm.fit_predict(x).astype(np.int32)
        final = initial.copy()
        parameters = {
            "means": gmm.means_,
            "covariances": gmm.covariances_,
            "weights": gmm.weights_,
        }
        residual_config = ops.ResidualConfig(**config["residual"])
        if len(ids):
            joint = ops.frozen_log_joint(x[ids], parameters)
            np.testing.assert_array_equal(joint.argmax(axis=1), initial[ids])
            posterior = np.exp(
                np.max(joint - logsumexp(joint, axis=1, keepdims=True), axis=1)
            )
            folds = ops.block_folds(
                samples[ids], fs, residual_config.fold_block_seconds
            )
            templates, counts, details = _trimmed_templates(
                waves,
                initial[ids],
                posterior,
                folds,
                scores[ids],
                components,
                residual_config,
                config["template_low_fraction"],
                config["template_tie_seed"],
            )
            final[ids], audit = _bounded_residual_assign(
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
            converged=bool(gmm.converged_),
            iterations=int(gmm.n_iter_),
            gmm_lower_bound=float(gmm.lower_bound_),
            warnings=[str(w.message) for w in caught],
            template_audits=details,
            boundary_fallback_D_to_C=len(samples) - len(ids),
        )
    return dict(
        labels=final,
        initial_labels=initial,
        templates=templates,
        core_counts=counts,
        **parameters,
    ), audit


class _ChannelMajorMap(np.memmap):
    def __new__(cls, *args, **kwargs):
        return super().__new__(cls, *args, **kwargs, order="F")


class _RegistrationArrays:
    # Override only allocations made by the frozen registration function itself.
    memmap = _ChannelMajorMap

    @staticmethod
    def empty(*args, **kwargs):
        return np.empty(*args, **kwargs, order="F")

    def __getattr__(self, attr):
        return getattr(np, attr)


class _RegisteredColumns:
    def __init__(self, traces, rec):
        self.traces = traces
        self.gains = rec.get_channel_gains() if rec.has_scaleable_traces() else None
        self.offsets = rec.get_channel_offsets() if self.gains is not None else None

    def __getitem__(self, channel):
        col = self.traces[:, channel]
        if self.gains is None:
            return col
        # Preserve the former multiply/add dtypes and rounding, including signed zeros.
        col = np.array(col, copy=True)
        i = slice(channel, channel + 1)
        np.multiply(col, self.gains[i], out=col)
        np.add(col, self.offsets[i], out=col)
        return col


def register_by_channel(original, clone, kernel):
    base = inspect.unwrap(original)
    register = contextmanager(
        clone(
            base,
            dict(base.__globals__, np=_RegistrationArrays(), spatial_kernel=kernel),
        )
    )

    @contextmanager
    def registered(recording, estimates, work_folder):
        with register(recording, estimates, work_folder) as rec:
            if rec is recording:
                yield rec
                return
            # Registration owns this temporary NumpyRecording for the entire cache build.
            traces = rec.get_traces(segment_index=0)
            if traces.dtype != np.float32 or not traces.flags.f_contiguous:
                yield rec
                return
            rec._vanillasort_registered_columns = _RegisteredColumns(traces, rec)
            try:
                yield rec
            finally:
                del rec._vanillasort_registered_columns

    return registered


def gmm_worker_count(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError("gmm_workers must be a positive integer.")
    return int(value)


def active_intervals(spans):
    """Union of sorted fit intervals, so concurrent jobs count once in wall time."""
    merged = []
    for start, end in spans:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def ready_pool(parallel, workers, audit):
    ready = parallel.ready

    class CpuWorker(ready._CpuWorker):
        def __enter__(self):
            # Blind motion has its own process pool. Warm the GMM pool at the
            # first detector neighborhood, after the motion pool has closed.
            fit = self.cluster.func if isinstance(self.cluster, partial) else self.cluster
            audit["cluster_function"] = f"{fit.__module__}.{fit.__qualname__}"
            return self

        def start(self):
            if self.pool is not None or self.fallback is not None:
                return
            try:
                fit = self.cluster.func if isinstance(self.cluster, partial) else self.cluster
                initializer = _cluster_libraries if fit is cluster else None
                self.pool = ready.ProcessPoolExecutor(max_workers=workers, initializer=initializer)
                self.pool.submit(ready._worker_ready, self.cluster)
            except (ready.BrokenProcessPool, OSError) as exc:
                self.fallback = str(exc)

        def submit(self, job):
            self.start()
            return super().submit(job)

    def overlap(fits, producer):
        spans = active_intervals(fits)
        audit["worker_active_wall_seconds"] = sum(end - start for start, end in spans)
        return ready._overlap(spans, producer)

    run_patches = parallel.clone(
        ready._ready_patches,
        dict(vars(ready), MAX_PENDING=workers + 1, _overlap=overlap),
    )

    def patches(worker, *args, **kwargs):
        worker.start()
        return run_patches(worker, *args, **kwargs)

    entry = parallel.clone(
        ready._ready_entry, dict(vars(ready), _ready_patches=patches)
    )
    return SimpleNamespace(
        **dict(
            vars(ready),
            _CpuWorker=CpuWorker,
            _ready_entry=entry,
        )
    )
