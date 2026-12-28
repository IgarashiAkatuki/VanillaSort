"""First-run checks for the full SpikeInterface pipeline."""

from __future__ import annotations

import json
import warnings
from importlib import import_module
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter


def synthetic_example():
    """Create the deterministic two-second input shared by both self-tests."""
    import numpy as np

    rng = np.random.default_rng(42)
    fs = 30000.0
    raw = rng.normal(0, 1, (60000, 4)).astype(np.float32)
    t = np.arange(-30, 30)
    spike = -np.exp(-((t / 3.0) ** 2)) + 0.35 * np.exp(-(((t - 9) / 6.0) ** 2))
    for j, center in enumerate(range(100, len(raw) - 100, 150)):
        amp = np.roll(np.array([8.0, 5.0, 2.0, 1.0], np.float32), j % 4)
        raw[center - 30 : center + 30] += (spike[:, None] * amp).astype(np.float32)
    coords = np.array([[0, 0], [20, 0], [0, 20], [20, 20]], dtype=np.float32)
    return raw, coords, fs


def _check_imports():
    # Import the compiled extensions before resolving or downloading any weights.
    packages = {"sklearn": "scikit-learn", "faiss": "faiss-cpu", "huggingface_hub": "huggingface-hub"}
    versions = {}
    for name in (
        "numpy",
        "torch",
        "scipy",
        "sklearn",
        "numba",
        "faiss",
        "spikeinterface",
        "threadpoolctl",
        "psutil",
        "tqdm",
        "huggingface_hub",
    ):
        package = packages.get(name, name)
        try:
            module = import_module(name)
        except Exception as exc:
            raise RuntimeError(
                f"VanillaSort self-test could not import {name}. Check the {package} installation "
                f"in this Python environment. {exc}"
            ) from exc
        versions[package] = getattr(module, "__version__", "unknown")
    return versions


def _check_output(folder, sorting, recording):
    import numpy as np
    import spikeinterface as si

    audit = json.loads((folder / "run.json").read_text(encoding="utf-8"))["audits"][0]
    timings = audit.get("timings", {})
    stages = ("s1_zca_s", "s2_detect_s", "s3_huidu_ft_s", "s4_huidu_denoise_s", "s5_cluster_s", "s6_post_s")
    if audit.get("engine") != "six_stage" or not all(key in timings for key in stages):
        raise RuntimeError("The six-stage engine did not complete. Check that the standard model is installed.")
    spikes = sorting.to_spike_vector()
    times = spikes["sample_index"]
    if not len(times) or not len(sorting.unit_ids):
        raise RuntimeError("No spikes survived sorting the built-in example. Check the weights and verbose log.")
    if times.min() < 0 or times.max() >= recording.get_num_samples() or np.any(np.diff(times) < 0):
        raise RuntimeError("Spike times are unsorted or outside the recording.")

    restored = si.load(folder / "sorting")
    channels = sorting.get_property("main_channel_id")
    if (
        not np.array_equal(restored.unit_ids, sorting.unit_ids)
        or not np.array_equal(restored.to_spike_vector(), spikes)
        or not np.array_equal(restored.get_property("main_channel_id"), channels)
        or not np.isin(channels, recording.channel_ids).all()
    ):
        raise RuntimeError("SpikeInterface could not reproduce the saved sorting and channel IDs.")
    with np.load(folder / "events.npz", allow_pickle=False) as events:
        if (
            not np.array_equal(events["sample_index"], times)
            or not np.array_equal(events["unit_id"], sorting.unit_ids[spikes["unit_index"]])
            or not np.array_equal(events["segment_index"], spikes["segment_index"])
        ):
            raise RuntimeError("events.npz differs from the returned sorting.")
    return audit


def self_test(*, device="auto", model_path=None, verbose=True) -> dict:
    """Check dependencies, real weights, all six stages and a temporary output round trip.

    Uses the built-in two-second example with shorter training schedules. The
    first run may download the standard weights. Pass model_path for a local
    copy. Returns a summary on success and raises RuntimeError on failure.
    """
    from . import __version__, sort

    started = perf_counter()
    if verbose:
        print(f"VanillaSort {__version__} self-test | Checking dependencies", flush=True)
    versions = _check_imports()
    from spikeinterface.core import NumpyRecording

    raw, coords, fs = synthetic_example()
    recording = NumpyRecording(raw, fs)
    recording.set_dummy_probe_from_locations(coords)
    with TemporaryDirectory(prefix="vanillasort_test_") as tmp:
        folder = Path(tmp)
        if verbose:
            print("Checking model weights and sorting the built-in 2 s recording", flush=True)
        step = f"model loading or sorting on {device}"
        try:
            with warnings.catch_warnings():
                # This in-memory fixture intentionally has no serializable provenance.
                warnings.filterwarnings(
                    "ignore", message="The extractor is not serializable to file", category=UserWarning
                )
                sorting = sort(
                    recording,
                    output_folder=folder,
                    pipeline="full",
                    device=device,
                    model_path=model_path,
                    seed=42,
                    verbose=verbose,
                    engine_kwargs=dict(
                        distill_teacher_chunks=12, distill_train_steps=32, huidu_ft_steps=2, huidu_ft_batch=8
                    ),
                )
            step = "output validation"
            audit = _check_output(folder, sorting, recording)
        except Exception as exc:
            raise RuntimeError(f"VanillaSort self-test failed during {step}. {exc}") from exc
    report = dict(
        ok=True,
        version=__version__,
        device=audit["device"],
        engine=audit["engine"],
        units=len(sorting.unit_ids),
        spikes=len(sorting.to_spike_vector()),
        elapsed_seconds=round(perf_counter() - started, 2),
        dependencies=versions,
    )
    if verbose:
        print(
            f"VanillaSort self-test PASSED | {report['device']} | {report['units']} units | "
            f"{report['spikes']} spikes | saved and reloaded | {report['elapsed_seconds']} s",
            flush=True,
        )
    return report
