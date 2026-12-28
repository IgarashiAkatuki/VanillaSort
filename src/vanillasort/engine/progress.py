"""Track full-sorter progress and resource use."""

from __future__ import annotations

import os
import shutil
import sys
import threading
import time

try:
    import psutil
except ImportError:  # Keep console reporting optional on minimal installations.
    psutil = None

_GIB = 1024**3

# Approximate ranges from long-run stage timings. Within a scan we count
# completed chunks, never infer progress from elapsed time.
_STEPS = {
    "0": (0, 1, "Load models"),
    "1a": (1, 9, "Bandpass + ZCA"),
    "1b": (9, 17, "Drift"),
    "2": (17, 29, "Detection"),
    "3": (29, 30, "Adaptation"),
    "4": (30, 33, "Denoising"),
    "5": (33, 42, "Template discovery"),
    "6.1": (42, 44, "Prepare templates"),
    "6.2": (44, 62, "Pass 1 + verify"),
    "6.3": (62, 69, "Split + merge"),
    "6.4": (69, 70, "Quality gate"),
    "6.5": (70, 84, "Selective pass 2"),
    "6.6": (84, 89, "Weak-unit rescue"),
    "6.7": (89, 92, "MAP reassignment"),
    "6.8": (92, 99, "Refine 4A / 4B"),
    "6.9": (99, 100, "Final screening"),
}


def _clock(seconds):
    m, s = divmod(int(seconds), 60)
    return f"{m // 60}:{m % 60:02}:{s:02}" if m >= 60 else f"{m:02}:{s:02}"


class _Resources:
    """Sample host and device totals without spawning nvidia-smi or resetting peaks."""

    def __init__(self, device):
        self.device = device
        self.nvml = None
        self.gpu = str(device)
        self.capacity = 0
        self.peaks = {}
        self.latest = {}
        self.process = None
        if psutil is not None:
            try:
                self.process = psutil.Process()
                psutil.cpu_percent()
            except (psutil.Error, OSError):
                pass
        if device.type == "cuda":
            self._open_gpu()

    def _open_gpu(self):
        # Optional NVML driver API. Match the CUDA UUID, including when devices
        # are reordered via CUDA_VISIBLE_DEVICES. Never guess a physical ordinal.
        import ctypes as ct

        import torch

        try:
            props = torch.cuda.get_device_properties(self.device)
            self.gpu, self.capacity = props.name, props.total_memory / _GIB
            uuid = str(props.uuid).removeprefix("GPU-")
            driver = ct.CDLL("nvml.dll", winmode=0x800) if os.name == "nt" else ct.CDLL("libnvidia-ml.so.1")
            # Bind all required functions before acquiring the driver reference.
            for symbol in (
                "nvmlDeviceGetHandleByUUID",
                "nvmlDeviceGetUtilizationRates",
                "nvmlDeviceGetMemoryInfo",
                "nvmlShutdown",
            ):
                getattr(driver, symbol)
            if driver.nvmlInit_v2() != 0:
                return
            self.nvml = driver
            self.handle = ct.c_void_p()
            self.rates = (ct.c_uint * 2)()
            self.memory = (ct.c_ulonglong * 3)()
            if driver.nvmlDeviceGetHandleByUUID(("GPU-" + uuid).encode(), ct.byref(self.handle)):
                self.close()
        except (AttributeError, OSError, RuntimeError, TypeError, ValueError):
            self.close()

    def close(self):
        if self.nvml is not None:
            self.nvml.nvmlShutdown()
            self.nvml = None

    def sample(self):
        values = {}
        if psutil is not None:
            try:
                values["cpu"] = psutil.cpu_percent()
                vm = psutil.virtual_memory()
                values["ram"] = (vm.total - vm.available) / _GIB
                values["total"] = vm.total / _GIB
                if self.process is not None:
                    values["rss"] = self.process.memory_info().rss / _GIB
            except (psutil.Error, OSError, NotImplementedError):
                pass
        if self.nvml is not None:
            if not self.nvml.nvmlDeviceGetUtilizationRates(self.handle, self.rates):
                values["gpu"] = self.rates[0]
            if not self.nvml.nvmlDeviceGetMemoryInfo(self.handle, self.memory):
                values["vram"] = self.memory[2] / _GIB
        if self.capacity and "vram" not in values:
            import torch

            try:
                values["alloc"] = torch.cuda.memory_allocated(self.device) / _GIB
            except (RuntimeError, ValueError):
                pass
        for key in ("rss", "ram", "vram", "alloc"):
            if key in values:
                self.peaks[key] = max(values[key], self.peaks.get(key, 0))
        self.latest = values

    def text(self, *, peak=False, compact=False):
        v = self.peaks if peak else self.latest
        parts = []
        if "cpu" in v:
            parts.append(f"CPU {v['cpu']:.0f}%")
        if "ram" in v:
            total = f"/{self.latest.get('total', 0):.1f}" if not compact else ""
            parts.append(f"RAM {v['ram']:.1f}{total}G")
        if "rss" in v and not compact:
            parts.append(f"RSS {v['rss']:.1f}G")
        if "gpu" in v:
            parts.append(f"GPU {v['gpu']}%")
        if "vram" in v:
            total = f"/{self.capacity:.1f}" if not compact else ""
            parts.append(f"VRAM {v['vram']:.1f}{total}G")
        elif "alloc" in v:
            parts.append(f"Torch {v['alloc']:.1f}G")
        return (" " if compact else "  ").join(parts)


class SortProgress:
    """One live line for terminals, plain milestones and 30 s heartbeats for logs."""

    def __init__(self, verbose):
        self.legacy = verbose == "legacy"
        self.enabled = bool(verbose) and not self.legacy
        self.stream = sys.stdout
        self.tty = self.enabled and getattr(self.stream, "isatty", lambda: False)()
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.worker = self.resources = None
        self.width = 0
        self.key = "0"
        self.part = ""
        self.fraction = 0.0
        self.started = self.since = self.last_log = time.perf_counter()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.stop.set()
        if self.worker is not None and self.worker.is_alive():
            self.worker.join()
        if self.resources is not None:
            self.resources.close()
        if self.enabled and exc_type and self.key:
            task = f" / {self.part}" if self.part else ""
            self._line(f"[Stopped] {self.key} {_STEPS[self.key][2]}{task} | {exc_type.__name__}")

    def __call__(self, msg):
        # Existing low-level callbacks are still available verbatim for parsers.
        if self.legacy:
            print(f"[{time.perf_counter() - self.started:6.1f}s]{msg}", flush=True)

    def start(self, started, device, channels, duration, fs, cfg):
        self.started = self.since = self.last_log = started
        if not self.enabled:
            return
        self.resources = _Resources(device)
        self.resources.sample()
        self._line(
            f"VanillaSort  |  {channels} ch x {duration:,.1f}s @ {fs / 1000:g} kHz"
            f"  |  {self.resources.gpu}  |  {cfg.detector_mode}  |  OMP z={cfg.th_match_z:g}"
        )
        self._line("Memory in GiB  |  CPU/RAM: host  |  RSS: process  |  GPU/VRAM: device")
        self._line("Overall (est.)       Step                      Time  |  Results")
        self._render(started)
        self.worker = threading.Thread(target=self._refresh, name="vs-progress", daemon=True)
        try:
            self.worker.start()
        except RuntimeError:
            self.worker = None  # Milestones still work with no monitor thread.

    def _line(self, text):
        if self.width:
            text = "\r" + " " * self.width + "\r" + text
            self.width = 0
        self.stream.write(text + "\n")
        self.stream.flush()

    def _refresh(self):
        # psutil tracks the first CPU sample separately for each thread.
        if psutil is not None:
            psutil.cpu_percent()
        while not self.stop.wait(1.0):
            with self.lock:
                if self.stop.is_set():
                    break
                self.resources.sample()
                now = time.perf_counter()
                if self.tty or now - self.last_log >= 30:
                    self._render(now)

    def _bar(self, percent, size=12):
        n = percent * size // 100
        return f"[{'#' * n}{'-' * (size - n)}] {percent:3}%"

    def _render(self, now):
        start, end, label = _STEPS[self.key]
        percent = min(end - 1, int(start + self.fraction * (end - start)))
        elapsed = _clock(now - self.started)
        activity = self.part or label
        stats = self.resources.text()
        eta = ""
        if 12 <= percent < 99:
            eta = "  ETA ~" + _clock((now - self.started) * (100 - percent) / percent)
        text = f"{self._bar(percent)}  {self.key:<3} {activity}  |  {elapsed} elapsed{eta}  |  {stats}"
        if not self.tty:
            self._line(text)
            self.last_log = now
            return
        limit = max(1, shutil.get_terminal_size((100, 24)).columns - 1)
        if len(text) > limit:
            stats = self.resources.text(compact=True)
            text = f"{self._bar(percent, 8)} {self.key} {activity} {elapsed}{eta}  {stats}"
        if len(text) > limit:
            text = f"{self._bar(percent, 6)} {self.key} {activity} {elapsed} {stats}"
        if len(text) > limit:
            text = f"{self._bar(percent, 6)} {self.key} {activity} {stats}"
        if len(text) > limit:
            text = f"{percent:3}% {self.key} {activity} {stats}"
        if len(text) > limit:
            text = f"{self._bar(percent, 6)} {self.key} {activity}"
            if len(text) + len(elapsed) + 1 <= limit:
                text += " " + elapsed
            text = text[:limit]
        self.stream.write("\r" + text.ljust(min(limit, self.width)))
        self.stream.flush()
        self.width = len(text)

    def task(self, name, fraction):
        if self.enabled:
            with self.lock:
                self.part = name
                self.fraction = max(self.fraction, fraction)

    def advance(self, key, summary):
        """Close the current step and begin the next one with a fresh timer."""
        if not self.enabled:
            return
        with self.lock:
            now = time.perf_counter()
            _, end, title = _STEPS[self.key]
            self._line(f"{self._bar(end)}  {self.key:<3} {title:<19} {now - self.since:6.1f}s  |  {summary}")
            self.key, self.since, self.part, self.fraction = key, now, "", 0.0
            if key == "6.1":
                self._line("Stage 6/6  |  Matching, unit refinement and final screening")
            if key and self.tty:
                self._render(now)

    def finish(self, result, duration, summary):
        if not self.enabled:
            return
        self.stop.set()
        if self.worker is not None:
            self.worker.join()
        self.resources.sample()
        self.advance("", summary)
        elapsed = result.timings["wall_s"]
        self._line(
            f"[VanillaSort DONE] Wall={elapsed:.2f}s ({duration / max(elapsed, 1e-6):.2f}x realtime) | "
            f"Final: {len(result.unit_ids)} units, {len(result.spike_times):,} spikes"
        )
        peaks = self.resources.text(peak=True)
        if peaks:
            self._line("Sampled peaks  |  " + peaks)
        disks = result.diagnostics.get("io", {}).get("system_disks", {})
        if disks:
            read = sum(d["read_bytes"] for d in disks.values()) / _GIB
            written = sum(d["write_bytes"] for d in disks.values()) / _GIB
            self._line(f"Host disk I/O  |  {read:.2f} GiB read  |  {written:.2f} GiB written")


def track(log, items, name, start=0.0, end=1.0, *, total=None):
    """Report the number consumed without materializing, reordering or copying items."""
    if not isinstance(log, SortProgress) or not log.enabled:
        return items
    n = len(items) if total is None else total

    def iterate():
        if n:
            log.task(f"{name} 0/{n}", start)
        for i, item in enumerate(items, 1):
            yield item
            if n:
                log.task(f"{name} {i}/{n}", start + (end - start) * i / n)

    return iterate()
