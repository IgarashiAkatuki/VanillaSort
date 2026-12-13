"""Recording-local terminal progress for the experimental sorting pipeline."""

import sys
from contextlib import contextmanager
from contextvars import ContextVar
from math import ceil
from shutil import get_terminal_size
from threading import Event, RLock, Thread
from time import monotonic

from tqdm import tqdm


_current = ContextVar("vanillasort_progress", default=None)

# Fractions refer to substeps the sorter has actually entered. Tracking often
# takes several minutes after the last template read.
_MERGE_FRACTIONS = {
    "template summary": 0.0,
    "verified template merge": 0.15,
    "spike recovery": 0.20,
    "preparing tracking voltage": 0.25,
    "tracking": 0.35,
    "curation": 0.85,
}


class SortingProgress:
    def __init__(self, *, seeded, score, dense, save):
        # Relative wall-time estimates. Detection, embedding and ready GMM share
        # one stage because their elapsed times overlap.
        self.weights = {"Prepare": 9}
        if not seeded:
            self.weights.update({"Detector + GMM": 40, "Merge / drift": 29})
        self.weights["Template correction"] = 12
        if not seeded:
            self.weights["Cluster postprocessing"] = 7
            if dense:
                self.weights["Dense recovery (if eligible)"] = 75
            if score:
                self.weights["Event scoring"] = 2
        if save:
            self.weights["Save results"] = 1
        self.names = list(self.weights)
        self.index = 0
        self.percent = 0.0
        self.detail = ""
        self.counts = {}
        self.stream = sys.stderr
        self.terminal = self.stream.isatty()
        self.started = self.stage_started = self.last_draw = monotonic()
        self.estimated_total = None
        self.estimate_percent = 0.0
        self.lock = RLock()
        self.stop = Event()
        self.heartbeat = self.bar = None

    def start(self):
        print("VanillaSort steps: " + " -> ".join(self.names), file=self.stream, flush=True)
        if self.terminal:
            self.bar = tqdm(total=100, file=self.stream, ascii=True, leave=False,
                            dynamic_ncols=True, bar_format="{percentage:5.1f}% {desc}")
        self.draw()
        if self.terminal:
            self.heartbeat = Thread(target=self.tick, name="VanillaSort-progress", daemon=True)
            self.heartbeat.start()

    def tick(self):
        while not self.stop.wait(1):
            with self.lock:
                self.draw()

    def draw(self, outcome=None):
        self.last_draw = monotonic()
        elapsed = self.last_draw - self.started
        clock = tqdm.format_interval
        stage_time = clock(self.last_draw - self.stage_started)
        total = elapsed if self.percent == 100 else self.estimated_total
        # A heartbeat must not make a stalled stage's ETA grow every second.
        # Wait for the next observed milestone if the previous estimate expires.
        known = total is not None and total >= elapsed and (outcome is None or self.percent == 100)
        eta = clock(ceil(total - elapsed)) if known else "--:--"
        detail = f" ({self.detail})" if self.detail else ""
        step = f"{self.index + 1}/{len(self.names)} {self.names[self.index]}{detail}"
        remaining = self.names[self.index + 1:]
        following = f"{len(remaining)} left" + (f", next {remaining[0]}" if remaining else "")
        total_text = clock(elapsed) if self.percent == 100 else (clock(ceil(total)) if known else "--:--")
        if self.bar is None or outcome:
            label = (f"{outcome or step} | {following} | stage {stage_time}"
                     f" | elapsed {clock(elapsed)} | ETA {eta} | total ~{total_text}")
            print(f"{self.percent:5.1f}% | {label}", file=self.stream, flush=True)
        else:
            width = get_terminal_size((100, 24)).columns
            timings = f"elapsed {clock(elapsed)} | ETA {eta} | stage {stage_time}"
            if width >= 122:
                label = f"| {step} | {timings} | total ~{total_text}"
            elif width >= 65:
                short = self.detail.replace("DETECTOR ", "D ").replace("GMM ", "G ")
                prefix = f"| {self.index + 1}/{len(self.names)} "
                # The full stage name stays on its own line. Keep the clocks
                # visible even when the live counter is wider than the terminal.
                budget = max(0, width - len(prefix) - len(timings) - 13)
                item = short or self.names[self.index]
                label = f"{prefix}{item[:budget]} | {timings}"
            else:
                label = f"| {self.index + 1}/{len(self.names)} | {clock(elapsed)} | ETA {eta}"
            self.bar.n = self.percent
            self.bar.set_description_str(label, refresh=True)

    def stage(self, name, detail="", fraction=0, *, counted=False, last=False):
        if name not in self.weights:
            return
        index = self.names.index(name)
        with self.lock:
            if index < self.index:
                return  # The auxiliary sorting has its own detector and correction passes.
            changed = index != self.index
            force = changed or last or (not counted and detail != self.detail)
            now = monotonic()
            if name == "Merge / drift":
                fraction = max(fraction, _MERGE_FRACTIONS.get(detail, 0.0))
            if name == "Dense recovery (if eligible)" and changed:
                self.counts.clear()
            if changed:
                prior = self.names[self.index]
                duration = tqdm.format_interval(now - self.stage_started)
                line = f"Finished {prior} in {duration} | Step {index + 1}/{len(self.names)} {name}"
                if self.bar is not None:
                    self.bar.write(line, file=self.stream)
                else:
                    print(line, file=self.stream, flush=True)
                self.stage_started = now
            self.index, self.detail = index, detail
            completed = sum(self.weights[n] for n in self.names[:index])
            completed += self.weights[name] * min(1, max(0, fraction))
            self.percent = max(self.percent, min(99.9, 100 * completed / sum(self.weights.values())))
            if self.percent >= 5 and self.percent - self.estimate_percent >= 0.5:
                self.estimated_total = (now - self.started) * 100 / self.percent
                self.estimate_percent = self.percent
            if force or now - self.last_draw >= (0.2 if self.terminal else 3):
                self.draw()

    def message(self, kind, value):
        dense = self.names[self.index] == "Dense recovery (if eligible)"
        if kind in ("DETECTOR", "GMM"):
            done, count = map(int, value.split("/"))
            with self.lock:
                previous = self.counts.get(kind)
                if previous is not None and previous[1] == count and previous[0] >= done:
                    return
                self.counts[kind] = (done, count)
                fraction = 0.0
                details = []
                for key, weight in (("DETECTOR", 0.8), ("GMM", 0.2)):
                    if key in self.counts:
                        n, total = self.counts[key]
                        fraction += weight * n / max(1, total)
                        details.append(f"{key} {n}/{total}")
                self.stage(self.names[self.index] if dense else "Detector + GMM",
                           ", ".join(details), fraction * (0.7 if dense else 1),
                           counted=True, last=(done == count))
        elif not dense and kind in ("START_DRIFT_TRACKING", "DRIFT_TRACKING_COMPLETE"):
            self.stage("Merge / drift", "tracking" if kind == "START_DRIFT_TRACKING" else "curation")
        elif not dense and kind == "BLIND_MOTION_ACTIVE":
            self.stage("Prepare", "preprocessing", 0.5)
        elif not dense and kind == "START_BLIND_MOTION":
            self.stage("Prepare", "estimating motion")

    def skip_dense(self):
        name = "Dense recovery (if eligible)"
        with self.lock:
            if name in self.weights and self.names.index(name) > self.index:
                self.names.remove(name)
                del self.weights[name]

    def close(self, success):
        self.stop.set()
        if self.heartbeat is not None:
            self.heartbeat.join()
        if success:
            self.percent, self.index = 100.0, len(self.names) - 1
        if self.bar is not None:
            self.bar.close()
        self.draw("Done" if success else "Stopped during " + self.names[self.index])


@contextmanager
def session(enabled, *, seeded=False, score=True, dense=False, save=False):
    if isinstance(enabled, SortingProgress):
        yield enabled  # The CLI owns this bar through the atomic output write.
        return
    if enabled is not None and type(enabled) is not bool:
        raise TypeError("progress must be True, False or None")
    display = enabled if enabled is not None else sys.stderr.isatty()
    status = SortingProgress(seeded=seeded, score=score, dense=dense, save=save) if display else enabled
    token = _current.set(status)
    try:
        if display:
            status.start()
        try:
            yield status
        except BaseException:
            if display:
                status.close(False)
            raise
        else:
            if display:
                status.close(True)
    finally:
        _current.reset(token)


def stage(name, detail="", fraction=0):
    status = _current.get()
    if status:
        status.stage(name, detail, fraction)


def native_message(*args, **kwargs):
    status = _current.get()
    if status is None or not args or args[0] not in (
        "DETECTOR", "GMM", "START_BLIND_MOTION", "BLIND_MOTION_ACTIVE",
        "START_DRIFT_TRACKING", "DRIFT_TRACKING_COMPLETE",
    ):
        print(*args, **kwargs)
    elif status:
        status.message(args[0], args[1] if len(args) > 1 else None)
