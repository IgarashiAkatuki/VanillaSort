"""VanillaSort with final per-spike template competition. Run with RECORDING OUTPUT."""

import argparse
import sys
from functools import partial
from pathlib import Path

HERE = Path(__file__).resolve().parent
from vanillasort.engine._legacy import vanillasort_pipeline as core
from vanillasort.engine._legacy.recall_postprocessing import novel_mask as _novel

__all__ = ["sort_recording", "main", "_novel"]


def _settings(z, *, passes, additional_spikes):
    return core._refinement_settings(z, passes=passes, additional_spikes=additional_spikes)


def _runner(passes, additional_spikes):
    settings = partial(_settings, passes=passes, additional_spikes=additional_spikes)
    return core.parallel.clone(
        core._sort, {**vars(core), "_refinement_settings": settings}
    ), settings


def sort_recording(recording, work_folder, *, additional_spikes=True, **native_options):
    """Run the released detector, GMM and correction passes, then the recall postprocessor.

    Set additional_spikes=False to retain exactly the native timestamps and event count.
    All ordinary VanillaSort options, including cpu_threads and gmm_workers, are accepted.
    """
    passes = native_options.get("passes", core.DEFAULT_REFINEMENT_PASSES)
    run, _ = _runner(passes, additional_spikes)
    entry = core.parallel.clone(
        core.sort_recording.__wrapped__, {**vars(core), "_sort": run}
    )
    return core.previous._accept_stage_workers(entry)(
        recording, work_folder, **native_options
    )


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument(
        "--relabel-only",
        action="store_true",
        help="Keep all original spike times and only reconsider their unit IDs.",
    )
    opt, rest = parser.parse_known_args(argv)
    if "-h" in rest or "--help" in rest:
        parser.print_help()
    options = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    options.add_argument("--passes", type=int, default=core.DEFAULT_REFINEMENT_PASSES)
    selected, _ = options.parse_known_args(rest)
    run, settings = _runner(selected.passes, not opt.relabel_only)
    cli = core.parallel.clone(
        core.main, {**vars(core), "_sort": run, "_refinement_settings": settings}
    )
    return cli(rest)


if __name__ == "__main__":
    main()
