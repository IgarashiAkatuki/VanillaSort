"""Place immutable FP32 channel columns in RAM or on disk as memory permits."""

from contextlib import contextmanager
from threading import RLock
from time import monotonic, perf_counter

import numpy as np
import psutil

RESERVE = 2 * 1024**3
_admission = RLock()


def available_bytes():
    return psutil.virtual_memory().available


def scratch_budget(limit, divisor):
    available = available_bytes()
    return max(0, min(limit, available // divisor, available - RESERVE))


class ChannelStorage:
    def _init_storage(self, memory_mb, automatic, report):
        self._limit = None if automatic and memory_mb > 0 else memory_mb * 1024**2
        self._resident = 0
        self._build_ceiling = None
        self._disk_columns = {}
        self._folder_created = False
        self._summary_started = False
        self._next_check = 0.0
        self._storage_audit = {
            "reserve_bytes": RESERVE,
            "column_limit_bytes": self._limit,
            "evicted_columns": 0,
            "promoted_columns": 0,
            "on_demand_loads": {"physical": 0, "canonical": 0, "detector": 0},
        }
        report.setdefault("voltage_cache", []).append(self._storage_audit)

    def _room(self, working_bytes=0):
        room = available_bytes() - RESERVE - working_bytes
        if self._build_ceiling is not None:
            room = min(room, self._build_ceiling - self._resident)
        if self._limit is not None:
            room = min(room, self._limit - self._resident)
        return room

    def _begin_filter(self, working_bytes):
        # A filter worker can allocate its next SciPy workspace after a column
        # has been cached. Account for that peak once, before starting workers.
        self._build_ceiling = max(0, available_bytes() - RESERVE - working_bytes)
        self._storage_audit["filter_workspace_estimate_bytes"] = working_bytes

    def _end_filter(self):
        self._build_ceiling = None
        self.memory = not self.paths
        self._snapshot_storage("built")

    def _save_column(self, kind, ch, value):
        key = (kind, ch)
        if key in self._disk_columns:
            return self._disk_columns[key]
        if not self._folder_created:
            self.folder.mkdir(parents=True, exist_ok=False)
            self._folder_created = True
        self.memory = False
        path = self.folder / f"{kind}_{ch}.npy"
        file = path.open("xb")
        try:
            with file:
                np.save(file, value, allow_pickle=False)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        self.paths.append(path)
        self._disk_columns[key] = path
        return path

    def _trim(self, working_bytes=0):
        need = RESERVE + working_bytes - available_bytes()
        if need <= 0 or self._resident == 0:
            return
        for kind in ("detector", "canonical", "physical"):
            for ch, col in self.values[kind].items():
                if isinstance(col, np.ndarray):
                    self.values[kind][ch] = self._save_column(kind, ch, col)
                    self._resident -= col.nbytes
                    need -= col.nbytes
                    self._storage_audit["evicted_columns"] += 1
                    if need <= 0:
                        return

    def _put(self, kind, channel, value):
        ch = int(channel)
        value = np.asarray(value, dtype=np.float32)
        with _admission:
            self._trim()
            # Keep capacity for physical columns that the filter has yet to emit.
            future = (
                0
                if kind == "physical"
                else self.channels - len(self.values["physical"])
            )
            if self._limit != 0 and self._room() >= (1 + future) * value.nbytes:
                try:
                    col = np.array(value, dtype=np.float32, order="C", copy=True)
                except MemoryError:
                    pass
                else:
                    col.flags.writeable = False
                    self.values[kind][ch] = col
                    self._resident += col.nbytes
                    self._trim()
                    return
            self.values[kind][ch] = self._save_column(kind, ch, value)

    def _promote(self, kind, ch, path):
        try:
            col = np.load(path, allow_pickle=False)
        except MemoryError:
            return False
        col.flags.writeable = False
        self.values[kind][ch] = col
        self._resident += col.nbytes
        return True

    @contextmanager
    def channel(self, kind, channel):
        with _admission:
            if not self._summary_started and monotonic() >= self._next_check:
                self._next_check = monotonic() + 0.25
                self._trim()
            ch = int(channel)
            value = self.values[kind][ch]
            if (
                not self._summary_started
                and self._limit != 0
                and not isinstance(value, np.ndarray)
                and self._room() >= self.frames * 4
                and self._promote(kind, ch, value)
            ):
                self._storage_audit["on_demand_loads"][kind] += 1
                self._trim()
                value = self.values[kind][ch]
        if isinstance(value, np.ndarray):
            yield value
        else:
            col = np.load(value, mmap_mode="r", allow_pickle=False)
            try:
                yield col
            finally:
                col._mmap.close()

    def _snapshot_storage(self, key):
        self._storage_audit[key] = {
            k: {
                "ram": sum(isinstance(v, np.ndarray) for v in group.values()),
                "disk": sum(not isinstance(v, np.ndarray) for v in group.values()),
            }
            for k, group in self.values.items()
        }
        self._storage_audit[key + "_ram_bytes"] = self._resident

    def prepare_template_storage(self, workers, cap, events):
        """Only physical is consumed after local GMM, including merge and recovery."""
        with _admission:
            if self._summary_started:
                return
            for kind in ("canonical", "detector"):
                self._resident -= sum(
                    v.nbytes
                    for v in self.values[kind].values()
                    if isinstance(v, np.ndarray)
                )
                self.values[kind].clear()
            # The waveform, median partition and coherence temporaries are per worker.
            scratch = min(events, workers * cap) * 72 * self.channels * 4 * 3
            self._trim(scratch)
            start = perf_counter()
            if events and self._limit != 0:
                for ch, value in self.values["physical"].items():
                    if isinstance(value, np.ndarray):
                        continue
                    if self._room(scratch) < self.frames * 4:
                        break
                    if not self._promote("physical", ch, value):
                        break
                    self._storage_audit["promoted_columns"] += 1
            self._trim(scratch)
            self.memory = all(
                isinstance(v, np.ndarray) for v in self.values["physical"].values()
            )
            self._storage_audit["preload_s"] = perf_counter() - start
            self._snapshot_storage("summary")
            self._summary_started = True

    def close(self):
        super().close()
        # A previously spilled column may have been promoted back into memory.
        if self.memory and self._folder_created and self.folder.exists():
            self.folder.rmdir()
