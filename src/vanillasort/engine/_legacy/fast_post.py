"""Optional accelerated postprocessing of an existing VanillaSort result."""

from vanillasort.engine._legacy.context_paths import OLD, HERE, obj
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import joblib
import numpy as np
from threadpoolctl import threadpool_limits
from vanillasort.engine._legacy.calibrated_post import apply, probabilities, predictors
from vanillasort.engine._legacy.refractory_split import find, apply as split
from vanillasort.engine._legacy.voltage_post import V, core
from vanillasort.engine._legacy import fast_fragments
from vanillasort.engine._legacy import fast_voltage
from vanillasort.engine._legacy.small_scorer import predict as predict_small

from vanillasort.checkpoints import DEFAULT_EVENT_POLICY, default_scorer_weights_path
DEFAULT_SCORER = "small"
DEFAULT_POST_WORKERS = 12


def screen(sorting, data, architecture=DEFAULT_SCORER):
    policy = list(DEFAULT_EVENT_POLICY)
    if architecture == "trees":
        weights = joblib.load(OLD / "waveform_calibration.joblib")
        prob = probabilities(data, weights)
    elif architecture == "small":
        with np.load(default_scorer_weights_path(), allow_pickle=False) as file:
            weights = dict(file)
        prob = [predict_small(predictors(data, bool(k)), k, weights) for k in (0, 1)]
    else:
        raise ValueError("architecture must be trees or small")
    return apply(sorting, data, prob, policy)


def refine(
    recording,
    sorting,
    white=None,
    *,
    workers=DEFAULT_POST_WORKERS,
    architecture=DEFAULT_SCORER,
    work_folder=None,
    observe=None,
    on_stage=None,
):
    workers = core.parallel._worker_count(workers)
    if architecture not in ("trees", "small"):
        raise ValueError("Unsupported scorer architecture")
    if (recording.get_num_segments(), sorting.get_num_segments()) != (1, 1):
        raise ValueError("One aligned segment is required")
    if recording.get_sampling_frequency() != 30000 or sorting.get_sampling_frequency() != 30000:
        raise ValueError("A 30 kHz recording and sorting are required")
    n = recording.get_num_samples()
    if white is not None and white.shape != (n, recording.get_num_channels()):
        raise ValueError("Voltage shape does not match the recording")
    v = sorting.to_spike_vector()
    audit = {"architecture": architecture, "post_workers": workers}
    if not len(v):
        return sorting, dict(**audit, added=0, removed=0, splits=[], joins=[])
    ticks = v["sample_index"]
    if ticks[0] < 0 or ticks[-1] >= n:
        raise ValueError("Spike outside the recording")
    with ExitStack() as stack, threadpool_limits(1):
        if white is None:
            temp = Path(stack.enter_context(TemporaryDirectory(dir=work_folder)))
            start = perf_counter()
            V.whiten_recording(recording, temp)
            audit["whiten_seconds"] = perf_counter() - start
            white = np.load(temp / "whitened.npy", mmap_mode="r")
            stack.callback(white._mmap.close)
        start = perf_counter()
        offers, window = find(white, recording, sorting, workers, spatial=True)
        separate, decisions = split(sorting, offers, "balanced")
        audit.update(
            split_seconds=perf_counter() - start, splits=decisions, refractory_samples=window
        )
        start = perf_counter()
        if on_stage is not None:
            on_stage("Event scoring", "fragment joins", 0.15)
        joined, edges, counts = fast_fragments.refine(white, recording, separate, workers)
        audit.update(join_seconds=perf_counter() - start, joins=edges, join_stats=counts)
        start = perf_counter()
        if on_stage is not None:
            on_stage("Event scoring", "extracting waveform features", 0.30)
        features = fast_voltage.extract(white, recording, joined, workers, audit)
        audit["extract_seconds"] = perf_counter() - start
        start = perf_counter()
        if on_stage is not None:
            on_stage("Event scoring", "screening events", 0.95)
        result, changes = screen(joined, features, architecture)
        audit.update(screen_seconds=perf_counter() - start, **changes)
        if observe is not None:
            observe(joined, features)
    return result, audit


def cli():
    import argparse
    import spikeinterface as si
    from vanillasort.engine._legacy.context_paths import write

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recording", type=Path)
    p.add_argument("sorting", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--workers",
        type=int,
        default=DEFAULT_POST_WORKERS,
        help="Maximum CPU workers for postprocessing (default: %(default)s)",
    )
    p.add_argument(
        "--scorer",
        choices=("trees", "small"),
        default=DEFAULT_SCORER,
        help="Frozen event scorer (default: %(default)s)",
    )
    p.add_argument("--white", type=Path, help="Existing whitened voltage aligned to this recording")
    opts = p.parse_args()
    if opts.output.exists():
        raise FileExistsError(opts.output)
    opts.output.parent.mkdir(exist_ok=True, parents=True)
    with ExitStack() as stack:
        white = None
        if opts.white is not None:
            white = np.load(opts.white, mmap_mode="r")
            stack.callback(white._mmap.close)
        result, audit = refine(
            si.load(opts.recording),
            si.load(opts.sorting),
            white,
            workers=opts.workers,
            architecture=opts.scorer,
            work_folder=opts.output.parent,
        )
        result.save(folder=opts.output)
        write(opts.output / "postprocessing_audit.json", audit)


if __name__ == "__main__":
    cli()
