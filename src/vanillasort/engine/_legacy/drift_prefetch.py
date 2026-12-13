"""Prepare physical voltage during detection on a registered recording."""

import shutil
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from . import voltage_cache


class PhysicalVoltage:
    def __init__(
        self, recording, directory, model_path, workers, normalize, report, resources
    ):
        self.recording = recording
        self.directory = directory
        self.model_path = None if model_path is None else Path(model_path).resolve()
        self.workers = workers
        self.normalize = normalize
        self.report = report
        self.resources = resources
        self.registered = False
        self.future = None

    def observe(self, register):
        @contextmanager
        def registered(rec, estimates, work):
            with register(rec, estimates, work) as result:
                self.registered = rec is self.recording and result is not rec
                try:
                    yield result
                finally:
                    self.registered = False

        return registered

    def begin(self):
        if not self.registered or self.future is not None or self.workers < 2:
            return
        samples = self.recording.get_num_samples()
        size = 4 * samples * self.recording.get_num_channels()
        if (
            voltage_cache.available_bytes() <= voltage_cache.RESERVE + 2 * samples * 96
            or shutil.disk_usage(self.directory).free <= 2 * size + 256 * 1024**2
        ):
            return
        # LIFO cleanup waits for the worker before closing its mmap and directory.
        temp = self.resources.enter_context(TemporaryDirectory(dir=self.directory))
        owner = self.resources.enter_context(ExitStack())
        pool = self.resources.enter_context(ThreadPoolExecutor(1))

        def prepare():
            started = perf_counter()
            timing = {}
            signal = owner.enter_context(
                self.normalize(self.recording, Path(temp), self.model_path, 2, timing)
            )
            return signal, timing, perf_counter() - started

        self.future = pool.submit(prepare)

    @contextmanager
    def read(self, rec, dest, path, workers, report):
        if (
            self.future is not None
            and rec is self.recording
            and (None if path is None else Path(path).resolve()) == self.model_path
        ):
            started = perf_counter()
            try:
                signal, timing, elapsed = self.future.result()
            except (MemoryError, OSError) as exc:
                self.report["prefetch_fallback"] = type(exc).__name__
            else:
                self.report.update(
                    prefetch_wait_s=perf_counter() - started, prefetch_work_s=elapsed
                )
                report["prepared_physical_voltage"] = timing
                yield signal
                return
        with self.normalize(rec, dest, path, workers, report) as signal:
            yield signal
