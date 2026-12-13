"""Reuse normalized voltage for an exact, single-threaded postprocessing whitening."""

from vanillasort.engine._legacy.context_paths import write
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from types import SimpleNamespace
import argparse
import shutil
import numpy as np
from threadpoolctl import threadpool_limits
from vanillasort.engine._legacy import macro_precision_sort as released
from vanillasort.engine._legacy import threshold_sort as gate
from vanillasort.engine._legacy.fast_post import DEFAULT_POST_WORKERS, DEFAULT_SCORER, refine as calibrated_refine
from vanillasort.engine._legacy.legacy_links import link

core = released.core
DEFAULT_FAST_CPU_POST = True


def _post_handoff(handoff, recording, retained, measurements):
    """Keep the reference arithmetic of both whiteners while paying for one normalization."""
    voltage = core.parallel.voltage

    @contextmanager
    def normalized(source, current, folder, model):
        with handoff.whitening(source, current, folder, model) as signal:
            yield signal
            space = shutil.disk_usage(retained.parent).free
            if current is recording and not retained.exists() and space >= signal.nbytes + 1048576:
                start = perf_counter()
                # The native whitener runs BLAS with four threads. The public post stage
                # used one. Its matrix products can round differently for the same input.
                release = SimpleNamespace(
                    preset=voltage.release.preset,
                    motion_backend=SimpleNamespace(
                        normalized_signal=lambda *_: nullcontext(signal)
                    ),
                )
                canonical = core.parallel.clone(
                    voltage.whiten_recording, {**vars(voltage), "release": release}
                )
                with threadpool_limits(1):
                    canonical(current, retained.parent)
                (retained.parent / "whitened.npy").replace(retained)
                measurements["post_whitening_seconds"] = perf_counter() - start

    return SimpleNamespace(whitening=normalized, audit=handoff.audit)


def _primary(recording, folder, retained, measurements, detector_base, detector_direct, options):
    scoped = core._sort
    if detector_base is not None or detector_direct is not None:
        passes = options.get("passes", core.DEFAULT_REFINEMENT_PASSES)
        scoped = gate._configured(passes, True, detector_base, detector_direct)
    if retained is not None:
        engine = scoped.__globals__["engine"]

        def bind(refine, handoff):
            proxy = _post_handoff(handoff, recording, retained, measurements)
            return engine._bind_refinement(refine, proxy)

        local = SimpleNamespace(**{**vars(engine), "_bind_refinement": bind})
        scoped = core.parallel.clone(scoped, {**scoped.__globals__, "engine": local})
    entry = core.parallel.clone(core.sort_recording.__wrapped__, {**vars(core), "_sort": scoped})
    output = core.previous._accept_stage_workers(entry)(recording, folder, **options)
    if detector_base is not None or detector_direct is not None:
        chosen = output[1]["density_gate"]
        floor = gate._base_for_preset(detector_base, chosen["preset"])
        if (floor is not None and chosen["gate"]["base"] != float(floor)) or (
            detector_direct is not None and chosen["gate"]["direct"] != float(detector_direct)
        ):
            raise RuntimeError("The chosen detector thresholds did not reach the backend.")
    return output


def legacy_refine(recording, white, seed, folder, workers, lower_view=None, *, split_report=None):
    fn = released.refine_prediction
    settings = {**fn.__globals__, "link": partial(link, workers=workers)}
    if split_report is not None:
        from vanillasort.engine._legacy.split_voltage import residual
        refine = settings["refine"]
        build = partial(refine.__globals__["grid_splits"], residual_source=partial(residual, report=split_report))
        settings["refine"] = core.parallel.clone(refine, {**refine.__globals__, "grid_splits": build})
    accelerated = core.parallel.clone(
        fn, settings
    )
    return accelerated(recording, white, seed, folder, workers=workers, lower_view=lower_view,
                       on_stage=core.sort_progress.stage)


@core.previous._accept_stage_workers
def sort_recording(
    recording,
    work_folder,
    *,
    cpu_threads=core.DEFAULT_CPU_THREADS,
    gmm_workers=core.DEFAULT_GMM_WORKERS,
    gmm_seed=core.DEFAULT_GMM_SEED,
    gmm_retry_every=core.DEFAULT_GMM_RETRY_EVERY,
    precision="fp32",
    detector_attention=core.DEFAULT_DETECTOR_ATTENTION,
    detector_encoder_fp16=False,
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
    reuse_normalized=True,
    progress=None,
    exact_kernels=core.DEFAULT_EXACT_KERNELS,
    overlap_voltage=core.DEFAULT_OVERLAP_VOLTAGE,
    fast_cpu_post=DEFAULT_FAST_CPU_POST,
    **native_options,
):
    """Sort raw voltage and score events with a frozen model.

    Set progress=True for stage progress on stderr or False to silence sorter
    progress. None uses a terminal bar and preserves legacy counters in logs.
    exact_kernels enables compiled filtering, template caching and supported FP32
    detector kernels. overlap_voltage enables registered voltage prefetch and
    ordered parallel drift fitting (up to four workers).
    fast_cpu_post reuses CPU waveform templates and builds split residuals in independent blocks.
    """
    if scorer not in (None, "trees", "small"):
        raise ValueError("scorer must be None, trees or small")
    if post_workers is not None and (type(post_workers) is not int or post_workers <= 0):
        raise ValueError("post_workers must be a positive integer")
    workers = core.parallel._worker_count(cpu_threads if post_workers is None else post_workers)
    folder = Path(work_folder)
    folder.mkdir(exist_ok=True, parents=True)
    options = dict(
        native_options,
        cpu_threads=cpu_threads,
        gmm_workers=gmm_workers,
        gmm_seed=gmm_seed,
        gmm_retry_every=gmm_retry_every,
        precision=precision,
        detector_attention=detector_attention,
        detector_encoder_fp16=detector_encoder_fp16,
        exact_kernels=exact_kernels,
        overlap_voltage=overlap_voltage,
        device=device,
        passes=passes,
        template_recall_z=template_recall_z,
        capture=capture,
        schedule=schedule,
        observe=observe,
        reuse_voltage=reuse_voltage,
    )
    start = perf_counter()
    with (core.sort_progress.session(progress, score=scorer is not None, dense=recover_dense_units) as display,
          TemporaryDirectory(dir=folder, prefix="post_") as tmp, threadpool_limits(1),
          core.parallel.voltage.vs_cpu_grid.session(fast_cpu_post) as template_session):
        split_report = [] if fast_cpu_post else None
        scratch = Path(tmp)
        retained = scratch / "retained.npy"
        measurements = {}
        seed, audit, decisions, ledger, added = _primary(
            recording,
            folder,
            retained if reuse_normalized else None,
            measurements,
            detector_base,
            detector_direct,
            options,
        )
        if display and recover_dense_units and (not len(seed.unit_ids) or audit["density_gate"]["preset"] != "dense_10um"):
            display.skip_dense()
        core.sort_progress.stage("Cluster postprocessing", "preparing whitened voltage")
        reused = retained.exists()
        whitening_start = perf_counter()
        if not reused:
            core.parallel.voltage.whiten_recording(recording, scratch)
        white = np.load(retained if reused else scratch / "whitened.npy", mmap_mode="r")
        whiten_seconds = (
            perf_counter() - whitening_start + measurements.get("post_whitening_seconds", 0.0)
        )
        try:
            lower = (
                partial(released.low_threshold_sort, recording, folder, **options)
                if recover_dense_units
                else None
            )
            result, details = legacy_refine(recording, white, seed, scratch, workers, lower, split_report=split_report)
            details.update(
                post_workers=workers,
                normalized_voltage_reused=reused,
                whitening_seconds=whiten_seconds,
                end_to_end_seconds=perf_counter() - start,
            )
            audit = {**audit, "macro_precision": details}
            if scorer is not None:
                core.sort_progress.stage("Event scoring", "refractory splits")
                refined_start = perf_counter()
                result, extra = calibrated_refine(
                    recording,
                    result,
                    white,
                    workers=workers,
                    architecture=scorer,
                    work_folder=scratch,
                    on_stage=core.sort_progress.stage,
                )
                extra["wall_seconds"] = perf_counter() - refined_start
                audit["calibrated_post"] = extra
        finally:
            white._mmap.close()
    if template_session is not None:
        audit["cpu_waveform_post"] = dict(**template_session.stats, split_residuals=split_report)
    audit["end_to_end_seconds"] = perf_counter() - start
    timing = audit.get("speed", {})
    audit["runtime_breakdown"] = {
        key: timing[key]
        for key in (
            "detector_execution",
            "detector_batch_final",
            "detection_seconds",
            "cache_build_seconds",
            "filter_workers",
            "embedding_and_submit_seconds",
        )
        if key in timing
    }
    return result, audit, decisions, ledger, added


def main():
    import spikeinterface as si

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recording", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--cpu-threads", type=int, default=core.DEFAULT_CPU_THREADS)
    p.add_argument("--gmm-workers", type=int, default=core.DEFAULT_GMM_WORKERS)
    p.add_argument(
        "--post-workers",
        type=int,
        default=DEFAULT_POST_WORKERS,
        help="Maximum CPU workers for postprocessing (default: %(default)s)",
    )
    p.add_argument("--detector-base", type=float)
    p.add_argument("--detector-direct", type=float)
    p.add_argument("--precision", choices=("fp32", "bf16-edges32"), default="fp32")
    p.add_argument("--detector-encoder-fp16", action="store_true")
    p.add_argument("--detector-attention", choices=core.ATTENTION_CHOICES, default=core.DEFAULT_DETECTOR_ATTENTION)
    p.add_argument(
        "--scorer",
        choices=("trees", "small", "none"),
        default=DEFAULT_SCORER,
        help="Frozen event scorer (default: %(default)s)",
    )
    p.add_argument("--rebuild-white", action="store_true")
    p.add_argument("--fast-cpu-post", action=argparse.BooleanOptionalAction, default=DEFAULT_FAST_CPU_POST)
    p.add_argument("--recover-dense-units", action="store_true")
    p.add_argument("--progress", action=argparse.BooleanOptionalAction, default=None)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    with (core.sort_progress.session(args.progress, score=args.scorer != "none",
                                    dense=args.recover_dense_units, save=True) as display,
          TemporaryDirectory(dir=args.output) as scratch):
        out, audit, *_ = sort_recording(
            si.load(args.recording),
            scratch,
            cpu_threads=args.cpu_threads,
            gmm_workers=args.gmm_workers,
            post_workers=args.post_workers,
            detector_base=args.detector_base,
            detector_direct=args.detector_direct,
            precision=args.precision,
            detector_encoder_fp16=args.detector_encoder_fp16,
            detector_attention=args.detector_attention,
            scorer=None if args.scorer == "none" else args.scorer,
            reuse_normalized=not args.rebuild_white,
            fast_cpu_post=args.fast_cpu_post,
            recover_dense_units=args.recover_dense_units,
            progress=display,
        )
        core.sort_progress.stage("Save results")
        out.save(folder=args.output / "sorting", format="numpy_folder")
        write(
            args.output / "post_audit.json",
            {k: audit[k] for k in ("macro_precision", "calibrated_post", "end_to_end_seconds", "runtime_breakdown")
             if k in audit},
        )


if __name__ == "__main__":
    main()
