"""VanillaSort with one pre-whitening D1 voltage shared by tracking and whitening.

python vanillasort_shared_voltage.py RECORDING NEW_OUTPUT --precision bf16-edges32
Use --no-voltage-reuse for the reference that prepares both inputs separately.
"""

import argparse
import sys
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
from vanillasort.engine._legacy import vanillasort_parallel as parallel


def _input_key(source, recording, model_path):
    if model_path is None:
        from vanillasort.checkpoints import MODEL_VERSION, PACKAGE

        model = ("default", MODEL_VERSION)
        settings = (PACKAGE / "configs" / "default.json").read_bytes()
    else:
        model = Path(model_path).expanduser().resolve()
        if model.is_dir():
            try:
                settings = (model / "config.json").read_bytes()
            except OSError:
                return None
        elif model.is_file():
            try:
                st = model.stat()
                settings = (st.st_size, st.st_mtime_ns)
            except OSError:
                return None
        else:
            return None
    return (
        source,
        model,
        settings,
        recording.get_num_samples(),
        recording.get_num_channels(),
        recording.get_sampling_frequency(),
    )


class _VoltageHandoff:
    """Own the unmodified normalized array within one call to the sorter."""

    def __init__(self, recording, enabled):
        self.recording = recording
        self.enabled = enabled
        self._owner = ExitStack()
        self._key = None
        self._signal = None
        self.audit = dict(
            enabled=enabled,
            tracking_builds=0,
            whitening_builds=0,
            whitening_hits=0,
            tracking_prepare_s=0.0,
            whitening_prepare_s=0.0,
            whiten_total_s=0.0,
            retained_bytes=0,
            backing=None,
        )

    def close(self):
        self._signal = self._key = None
        self._owner.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._signal = self._key = None
        return self._owner.__exit__(*exc)

    @contextmanager
    def _build(self, stage, source, recording, folder, model_path):
        start = perf_counter()
        with source(recording, folder, model_path) as data:
            self.audit[stage + "_prepare_s"] += perf_counter() - start
            self.audit[stage + "_builds"] += 1
            yield data

    @contextmanager
    def tracking(self, source, recording, folder, model_path):
        key = (
            _input_key(source, recording, model_path)
            if self.enabled and recording is self.recording
            else None
        )
        build = self._build("tracking", source, recording, folder, model_path)
        if key is None or self._signal is not None:
            with build as independent:
                yield independent
            return
        # Enter the original generator just once. It still owns the array or its
        # temporary memmap, and its own cleanup runs when whitening is finished.
        data = self._owner.enter_context(build)
        self._signal = data.view()
        self._signal.flags.writeable = False
        self._key = key
        self.audit.update(
            retained_bytes=data.nbytes,
            backing="memmap" if isinstance(data, np.memmap) else "memory",
        )
        try:
            yield self._signal
        except BaseException:
            self.close()
            raise

    @contextmanager
    def whitening(self, source, recording, folder, model_path):
        if self._signal is not None and recording is self.recording:
            start = perf_counter()
            hit = self._key == _input_key(source, recording, model_path)
            self.audit["whitening_prepare_s"] += perf_counter() - start
            if hit:
                self.audit["whitening_hits"] += 1
                try:
                    yield self._signal
                finally:
                    self.close()
                return
        self.close()
        with self._build("whitening", source, recording, folder, model_path) as data:
            yield data


def _whitener(handoff):
    voltage = parallel.voltage
    old_release = voltage.release
    reader = partial(handoff.whitening, old_release.motion_backend.normalized_signal)
    release = SimpleNamespace(
        preset=old_release.preset,
        motion_backend=SimpleNamespace(normalized_signal=reader),
    )
    # Run every instruction of the release whitener, including its validation,
    # its whole-record noise estimates and the original float32 block products.
    whiten = parallel.clone(
        voltage.whiten_recording, {**vars(voltage), "release": release}
    )

    def timed_whiten(recording, folder):
        start = perf_counter()
        result = whiten(recording, folder)
        handoff.audit["whiten_total_s"] += perf_counter() - start
        return result

    return timed_whiten


def _bind_refinement(refine, handoff):
    return parallel.clone(
        refine, {**refine.__globals__, "whiten_recording": _whitener(handoff)}
    )


def sort_recording(
    recording,
    work_folder,
    *,
    precision="fp32",
    device="cuda",
    passes=3,
    capture=None,
    schedule="ready",
    stage_workers=4,
    observe=None,
    reuse_voltage=True,
):
    """Sort raw voltage and return the five outputs of the parallel preset."""
    with _VoltageHandoff(recording, reuse_voltage) as handoff:

        def install(upstream, pool, workers, report, observer):
            parallel._install(upstream, pool, workers, report, observer)
            # This backend is private to the recording. Residual curation has its
            # own writable workspace because it subtracts spikes in place.
            previous = upstream.__globals__["fast"].previous
            previous.normalized_signal = partial(
                handoff.tracking, previous.normalized_signal
            )

        def refinement(*args):
            return _bind_refinement(parallel._refinement(*args), handoff)

        run = parallel.clone(
            parallel.sort_recording,
            {**vars(parallel), "_install": install, "_refinement": refinement},
        )
        result = run(
            recording,
            work_folder,
            precision=precision,
            device=device,
            passes=passes,
            capture=capture,
            schedule=schedule,
            stage_workers=stage_workers,
            observe=observe,
        )
    result[1]["voltage_reuse"] = handoff.audit
    return result


def main(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument(
        "--no-voltage-reuse",
        action="store_false",
        dest="reuse_voltage",
        help="Build independent normalized voltage for tracking and whitening.",
    )
    args, rest = parser.parse_known_args(argv)
    if "-h" in rest or "--help" in rest:
        parser.print_help()

    def seed_refinement(*options):
        refine = parallel._refinement(*options)

        def run(recording, seed, folder, **kwargs):
            with _VoltageHandoff(recording, args.reuse_voltage) as handoff:
                sorting, audit = _bind_refinement(refine, handoff)(
                    recording, seed, folder, **kwargs
                )
            audit["voltage_reuse"] = handoff.audit
            return sorting, audit

        return run

    configured = partial(sort_recording, reuse_voltage=args.reuse_voltage)
    return parallel.clone(
        parallel.main,
        {
            **vars(parallel),
            "sort_recording": configured,
            "_refinement": seed_refinement,
        },
    )(rest)


if __name__ == "__main__":
    main(sys.argv[1:])
