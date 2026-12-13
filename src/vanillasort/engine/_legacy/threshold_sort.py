"""Recording-scoped detector thresholds for the two-step recall version of VanillaSort."""

import argparse
from collections.abc import Mapping
from functools import partial
from pathlib import Path
import sys
from types import SimpleNamespace
import numpy as np

HERE = Path(__file__).resolve().parent
from vanillasort.engine._legacy import recall_sort

core = recall_sort.core


def _base_for_preset(base, preset):
    if isinstance(base, Mapping):
        unknown = set(base).difference(("general", "dense_10um"))
        if unknown:
            raise ValueError(f"Unknown detector geometry presets: {sorted(unknown)}")
        return base.get(preset)
    return base


def _configured(
    passes,
    additional_spikes,
    base,
    direct,
    install_detector=None,
    protect_lower_band=False,
):
    run, _ = recall_sort._runner(passes, additional_spikes)
    mixed = core.parallel.mixed
    density = SimpleNamespace(**vars(mixed.density))
    select = density.select_gate
    regular_floor = None

    def select_gate(recording):
        nonlocal regular_floor
        chosen = select(recording)
        gate = chosen["gate"].copy()
        regular_floor = gate["base"]
        floor = _base_for_preset(base, chosen["preset"])
        if floor is not None:
            gate["base"] = float(floor)
        if direct is not None:
            gate["direct"] = float(direct)
        if not 0 <= gate["base"] <= gate["direct"] <= 1:
            raise ValueError(
                "Detector thresholds must satisfy 0 <= base <= direct_keep <= 1."
            )
        return {**chosen, "gate": gate}

    density.select_gate = select_gate
    fast = mixed.fast
    if protect_lower_band:
        original = fast.b.select_candidates

        def guarded(samples, scores, snrs, settings, *args, **kwargs):
            ids, info = original(samples, scores, snrs, settings, *args, **kwargs)
            extra = scores[ids] < regular_floor
            levels = np.sort(snrs[ids[extra]], axis=1)
            keep = np.ones(len(ids), bool)
            if levels.shape[1] >= 3:
                keep[extra] = (
                    (levels[:, -1] >= settings["primary_snr"] + 0.5)
                    & (levels[:, -2] >= settings["secondary_snr"] + 0.35)
                    & (levels[:, -3] >= 1.5)
                )
            else:
                keep[extra] = False
            rejected = int((~keep).sum())
            info = {
                **info,
                "accepted_events": len(ids) - rejected,
                "rejected_events": info["rejected_events"] + rejected,
                "subthreshold_checked": int(extra.sum()),
                "subthreshold_vetoed": rejected,
            }
            return ids[keep], info

        backend = SimpleNamespace(**{**vars(fast.b), "select_candidates": guarded})
        fast = SimpleNamespace(**{**vars(fast), "b": backend})
    local_mixed = SimpleNamespace(**{**vars(mixed), "density": density, "fast": fast})
    parallel = SimpleNamespace(**{**vars(core.parallel), "mixed": local_mixed})
    ns = {**run.__globals__, "parallel": parallel}
    if install_detector is not None:
        ns["peaks"] = SimpleNamespace(
            **{**vars(core.peaks), "install_detector": install_detector}
        )
    return core.parallel.clone(run, ns)


def _sort(
    recording,
    work_folder,
    base,
    direct,
    installer,
    additional_spikes,
    options,
    protect_lower_band=False,
):
    passes = options.get("passes", core.DEFAULT_REFINEMENT_PASSES)
    run = _configured(
        passes, additional_spikes, base, direct, installer, protect_lower_band
    )
    entry = core.parallel.clone(
        core.sort_recording.__wrapped__, {**vars(core), "_sort": run}
    )
    result = core.previous._accept_stage_workers(entry)(
        recording, work_folder, **options
    )
    choice = result[1]["density_gate"]
    gate = choice["gate"]
    floor = _base_for_preset(base, choice["preset"])
    if (floor is not None and gate["base"] != float(floor)) or (
        direct is not None and gate["direct"] != float(direct)
    ):
        raise RuntimeError(
            "The requested detector thresholds did not reach the sorting backend."
        )
    if protect_lower_band and not all(
        "subthreshold_checked" in row for row in result[1]["gate_calls"]
    ):
        raise RuntimeError(
            "Both the cover and routing gates must use the subthreshold check."
        )
    return result


def sort_recording(
    recording,
    work_folder,
    *,
    detector_base=None,
    detector_direct=None,
    protect_lower_band=False,
    additional_spikes=True,
    **native_options,
):
    """Use the geometry default for unspecified values. detector_base can also map preset names to floors."""
    return _sort(
        recording,
        work_folder,
        detector_base,
        detector_direct,
        None,
        additional_spikes,
        native_options,
        protect_lower_band,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    floors = parser.add_mutually_exclusive_group()
    floors.add_argument(
        "--detector-base",
        type=float,
        help="Minimum detector score. The geometry-specific default applies when omitted.",
    )
    floors.add_argument(
        "--general-detector-base",
        type=float,
        help="Override the neural score floor only for the general probe geometry.",
    )
    parser.add_argument(
        "--detector-direct-keep",
        type=float,
        help="Detector score at which an event passes without waveform SNR gating.",
    )
    parser.add_argument(
        "--protect-lower-band",
        action="store_true",
        help="Require additional three-channel waveform support below the geometry-specific base.",
    )
    parser.add_argument(
        "--relabel-only",
        action="store_true",
        help="Only relabel existing spikes in final template competition.",
    )
    opt, rest = parser.parse_known_args(argv)
    if "-h" in rest or "--help" in rest:
        parser.print_help()
    options = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    options.add_argument("--passes", type=int, default=core.DEFAULT_REFINEMENT_PASSES)
    options.add_argument("--seed")
    native, _ = options.parse_known_args(rest)
    floor = (
        opt.detector_base
        if opt.general_detector_base is None
        else {"general": opt.general_detector_base}
    )
    if native.seed and (
        floor is not None
        or opt.detector_direct_keep is not None
        or opt.protect_lower_band
    ):
        parser.error(
            "Detector threshold options require sorting a raw recording. The --seed path skips detection."
        )
    run = _configured(
        native.passes,
        not opt.relabel_only,
        floor,
        opt.detector_direct_keep,
        protect_lower_band=opt.protect_lower_band,
    )
    settings = partial(
        recall_sort._settings,
        passes=native.passes,
        additional_spikes=not opt.relabel_only,
    )
    cli = core.parallel.clone(
        core.main, {**vars(core), "_sort": run, "_refinement_settings": settings}
    )
    return cli(rest)


if __name__ == "__main__":
    main()
