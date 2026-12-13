"""Experimental, recording-only VanillaSort sorter for one 30 kHz segment.

python macro_precision_sort.py RECORDING_FOLDER NEW_OUTPUT_FOLDER
Pass --recover-dense-units to add a low-threshold sorting on dense 10 µm probes.
"""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent

from vanillasort.engine._legacy.split_sort import core, refine
from vanillasort.engine._legacy.reconcile_spikes import reconcile
from vanillasort.engine._legacy.fragment_link import link
from vanillasort.engine._legacy.spike_confidence import evidence, materialize

DEFAULT_RECOVER_DENSE_UNITS = False


def uses_dense_view(recording):
    return core.parallel.mixed.density.select_gate(recording)["preset"] == "dense_10um"


def low_threshold_sort(recording, folder, **native_options):
    """Re-sort the same voltage with the dense detector floor lowered from .060 to .045."""
    from vanillasort.engine._legacy.threshold_sort import sort_recording as run

    options = dict(native_options)
    options.pop("capture", None)
    options.pop("observe", None)
    options["gmm_retry_every"] = 10
    with TemporaryDirectory(dir=folder) as temp:
        sort, audit, *_ = run(
            recording, temp, detector_base=0.045, detector_direct=0.48, **options
        )
    gate = audit["density_gate"]["gate"]
    if (gate["base"], gate["direct"]) != (0.045, 0.48):
        raise RuntimeError(
            "The secondary detector did not use the requested dense thresholds."
        )
    return sort


def refine_prediction(recording, white, base, folder, *, workers=4, lower_view=None, on_stage=None):
    """Refine time-aligned input predictions using voltage in exactly the same segment.

    lower_view may be a sorting or a zero-argument function returning the .045 view.
    Omit it to use the single-run version.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if recording.get_num_segments() != 1 or recording.get_sampling_frequency() != 30000:
        raise ValueError("This sorter expects one 30 kHz recording segment.")
    if white.shape != (recording.get_num_samples(), recording.get_num_channels()):
        raise ValueError(
            "Whitened voltage must match the input sample and channel dimensions."
        )
    if not len(base.unit_ids):
        return base, dict(wall_seconds=0.0, seed_units=0, units=0)
    details = {}
    stages = {}
    start = perf_counter()

    def stage(name, fn, *args, **kwargs):
        if on_stage is not None:
            if name == "lower_threshold_fit":
                on_stage("Dense recovery (if eligible)", "auxiliary sorting")
            else:
                fraction = {"split": 0.05, "coincidences": 0.55, "joins": 0.60,
                            "evidence": 0.68, "spike_screen": 0.98}[name]
                on_stage("Cluster postprocessing", name, fraction)
        before = perf_counter()
        result = fn(*args, **kwargs)
        stages[name] = perf_counter() - before
        return result

    with threadpool_limits(1):
        split, _, _, details["split"] = stage(
            "split", refine, white, recording, base, folder, workers=workers
        )
        curated, details["coincidences"] = stage(
            "coincidences", reconcile, white, split, "assign"
        )
        joined, details["fragment_joins"] = stage(
            "joins", link, white, recording, curated, "noise_open"
        )
        features, events = stage(
            "evidence", evidence, white, recording, joined, workers
        )
        result, details["spike_screen"] = stage(
            "spike_screen", materialize, joined, features, events, "precision"
        )
        details["dense_recovery"] = []
        if (
            lower_view is not None
            and uses_dense_view(recording)
            and len(result.unit_ids)
        ):
            from vanillasort.engine._legacy.orphan_views import catalog, residual_voltage
            from vanillasort.engine._legacy.orphan_rescan import rescan, materialize as with_new_units

            donor = (
                stage("lower_threshold_fit", lower_view)
                if callable(lower_view)
                else lower_view
            )
            if (
                donor.get_sampling_frequency() != base.get_sampling_frequency()
                or donor.get_num_segments() != 1
            ):
                raise ValueError(
                    "The lower-threshold sorting must be aligned to the same recording."
                )
            if len(donor.unit_ids):
                if on_stage is not None:
                    on_stage("Dense recovery (if eligible)", "residual rescan", 0.8)
                before = perf_counter()
                with residual_voltage(
                    white, recording, result, folder, workers
                ) as residual:
                    candidates = catalog(
                        white,
                        recording,
                        result,
                        donor,
                        None,
                        folder,
                        workers,
                        residual=residual,
                    )
                    new, details["dense_recovery"] = rescan(
                        white,
                        recording,
                        result,
                        candidates,
                        folder,
                        workers=workers,
                        residual=residual,
                    )
                result = with_new_units(result, new.get("wide", []))
                stages["dense_recovery"] = perf_counter() - before
    for key in base.get_annotation_keys():
        result.annotate(**{key: base.get_annotation(key)})
    result.annotate(macro_precision_refinement=True)
    details.update(
        seconds=stages,
        wall_seconds=perf_counter() - start,
        seed_units=len(base.unit_ids),
        units=len(result.unit_ids),
    )
    return result, details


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
    device="cuda",
    passes=core.DEFAULT_REFINEMENT_PASSES,
    template_recall_z=core.DEFAULT_TEMPLATE_RECALL_Z,
    capture=None,
    schedule=core.DEFAULT_SCHEDULE,
    observe=None,
    reuse_voltage=core.DEFAULT_REUSE_VOLTAGE,
    recover_dense_units=DEFAULT_RECOVER_DENSE_UNITS,
    detector_base=None,
    detector_direct=None,
):
    """Run from raw voltage, returning VanillaSort's five objects and additional audit data.

    The default runs one sorting on every probe. recover_dense_units=True enables
    an auxiliary sorting for the dense_10um geometry. cpu_threads and gmm_workers
    pass through to the standard sorter. cpu_threads also controls postprocessing.
    detector_base and detector_direct override the primary geometry gate for this recording.
    """
    folder = Path(work_folder)
    folder.mkdir(parents=True, exist_ok=True)
    native_options = dict(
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
    run_primary = core.sort_recording
    gate_options = {}
    if detector_base is not None or detector_direct is not None:
        from vanillasort.engine._legacy.threshold_sort import sort_recording as run_primary

        gate_options = dict(
            detector_base=detector_base, detector_direct=detector_direct
        )
    start = perf_counter()
    with threadpool_limits(1):
        base, audit, decisions, ledger, additions = run_primary(
            recording, folder, **native_options, **gate_options
        )
        workers = core.parallel._worker_count(cpu_threads)
        with TemporaryDirectory(dir=folder) as temp:
            whiten_start = perf_counter()
            core.parallel.voltage.whiten_recording(recording, Path(temp))
            whiten_seconds = perf_counter() - whiten_start
            white = np.load(Path(temp) / "whitened.npy", mmap_mode="r")
            try:
                lower = (
                    (lambda: low_threshold_sort(recording, folder, **native_options))
                    if recover_dense_units
                    else None
                )
                result, details = refine_prediction(
                    recording, white, base, temp, workers=workers, lower_view=lower
                )
            finally:
                white._mmap.close()
    details.update(
        whitening_seconds=whiten_seconds, end_to_end_seconds=perf_counter() - start
    )
    return result, {**audit, "macro_precision": details}, decisions, ledger, additions


def main():
    import spikeinterface as si

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("output", type=Path)
    recovery = parser.add_mutually_exclusive_group()
    recovery.add_argument(
        "--recover-dense-units",
        action="store_true",
        help="Add a low-threshold sorting for dense 10 µm probes.",
    )
    recovery.add_argument(
        "--single-pass",
        dest="recover_dense_units",
        action="store_false",
        help="Run the primary sorting only (default).",
    )
    parser.set_defaults(recover_dense_units=DEFAULT_RECOVER_DENSE_UNITS)
    parser.add_argument("--cpu-threads", type=int, default=core.DEFAULT_CPU_THREADS)
    parser.add_argument("--gmm-workers", type=int, default=core.DEFAULT_GMM_WORKERS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    with TemporaryDirectory(dir=args.output) as temp:
        result, audit, *_ = sort_recording(
            si.load(args.recording),
            temp,
            recover_dense_units=args.recover_dense_units,
            cpu_threads=args.cpu_threads,
            gmm_workers=args.gmm_workers,
        )
    result.save(folder=args.output / "sorting", format="numpy_folder")
    (args.output / "refinement.json").write_text(
        json.dumps(audit["macro_precision"], indent=2, default=lambda x: x.item())
    )


if __name__ == "__main__":
    main()
