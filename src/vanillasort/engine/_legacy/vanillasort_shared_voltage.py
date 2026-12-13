"""Current VanillaSort preset for raw recordings and seed-based refinement.

python vanillasort_shared_voltage.py RECORDING NEW_OUTPUT --cpu-threads 8
"""

import argparse
import sys
from functools import wraps
from numbers import Integral
from pathlib import Path

HERE = Path(__file__).resolve().parent
from vanillasort.engine._legacy import vanillasort_voltage_backend as backend

DEFAULT_CPU_THREADS = 4
DEFAULT_SCHEDULE = "ready"
DEFAULT_REUSE_VOLTAGE = True


def _thread_count(value):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError("cpu_threads must be a positive integer.")
    return int(value)


def _cli_thread_count(text):
    try:
        return _thread_count(int(text))
    except ValueError:
        raise argparse.ArgumentTypeError("expected a positive integer") from None


def _accept_stage_workers(function):
    """Keep the former keyword while showing cpu_threads=4 in the public signature."""

    @wraps(function)
    def compatible(*args, **kwargs):
        if "stage_workers" in kwargs:
            if "cpu_threads" in kwargs:
                raise TypeError("Pass cpu_threads or its stage_workers alias once.")
            kwargs["cpu_threads"] = kwargs.pop("stage_workers")
        return function(*args, **kwargs)

    return compatible


@_accept_stage_workers
def sort_recording(
    recording,
    work_folder,
    *,
    cpu_threads: int = DEFAULT_CPU_THREADS,
    precision="fp32",
    device="cuda",
    passes=3,
    capture=None,
    schedule=DEFAULT_SCHEDULE,
    observe=None,
    reuse_voltage=DEFAULT_REUSE_VOLTAGE,
):
    """Sort a raw recording and return sorting, audit, decisions, ledger and additions.

    cpu_threads sets the maximum number of post-processing workers for template
    aggregation and merging, drift tracking and template correction. The ready
    GMM scheduler uses its own worker process on supported GPU recordings.
    One post-processing thread selects the serial post-processing implementation.
    """
    return backend.sort_recording(
        recording,
        work_folder,
        stage_workers=_thread_count(cpu_threads),
        precision=precision,
        device=device,
        passes=passes,
        capture=capture,
        schedule=schedule,
        observe=observe,
        reuse_voltage=reuse_voltage,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="VanillaSort with ready GMM scheduling and shared pre-whitening voltage.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        allow_abbrev=False,
    )
    parser.add_argument("recording", help="SpikeInterface recording folder")
    parser.add_argument("output", help="New output folder")
    threads = parser.add_mutually_exclusive_group()
    threads.add_argument(
        "--cpu-threads",
        type=_cli_thread_count,
        default=DEFAULT_CPU_THREADS,
        metavar="N",
        help="Maximum CPU workers for template aggregation and merging, drift tracking and template correction",
    )
    threads.add_argument(
        "--stage-workers",
        dest="cpu_threads",
        type=_cli_thread_count,
        default=argparse.SUPPRESS,
        metavar="N",
        help="Alias for --cpu-threads",
    )
    parser.add_argument(
        "--schedule",
        choices=("ready", "serial"),
        default=DEFAULT_SCHEDULE,
        help="Local GMM schedule",
    )
    parser.add_argument(
        "--voltage-reuse",
        action=argparse.BooleanOptionalAction,
        dest="reuse_voltage",
        default=DEFAULT_REUSE_VOLTAGE,
        help="Reuse the filtered and normalized voltage for tracking and whitening",
    )
    parser.add_argument(
        "--precision",
        choices=backend.parallel.mixed.MODES,
        default="fp32",
        help="Detector precision",
    )
    parser.add_argument("--device", default="cuda", help="Inference device")
    parser.add_argument(
        "--passes", type=int, default=3, help="Template correction passes"
    )
    parser.add_argument(
        "--seed", help="Existing sorting on the same samples and time origin"
    )
    args = parser.parse_args(argv)
    # Enter the benchmarked CLI for both raw sorting and refinement from a seed.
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
    if not args.reuse_voltage:
        options.append("--no-voltage-reuse")
    options.extend(["--", args.recording, args.output])
    return backend.main(options)


if __name__ == "__main__":
    main(sys.argv[1:])
