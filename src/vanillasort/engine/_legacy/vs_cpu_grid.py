"""Recording-scoped waveform reads and exact memoization for CPU voltage templates."""

from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from threading import Lock
from weakref import ref

import numpy as np
import psutil
from numba import njit

_session = ContextVar("voltage_template_session", default=None)


@njit(nogil=True, cache=True)
def _gather(signal, ticks, channels, before, after):
    out = np.empty((len(ticks), before + after, len(channels)), np.float32)
    for i, t in enumerate(ticks):
        for j in range(before + after):
            for k, ch in enumerate(channels):
                out[i, j, k] = signal[t - before + j, ch]
    return out


def windows(signal, times, channels, before, after):
    # template_grid supplies in-bounds indices after its margin checks.
    if (
        len(channels)
        and channels[-1] - channels[0] + 1 == len(channels)
        and np.all(np.diff(channels) == 1)
    ):
        return signal[
            times[:, None] + np.arange(-before, after), channels[0] : channels[-1] + 1
        ]
    return _gather(signal, times, channels, before, after)


def median(waves, axis=0):
    packed = np.array(waves.transpose(1, 2, 0), order="C", copy=True)
    return np.median(packed, axis=-1, overwrite_input=True)


class Reader:
    def __init__(self, signal, stats):
        self.signal = ref(signal)
        self.stats = stats
        self.cache = OrderedDict()
        self.lock = Lock()
        self.used = 0
        # A read-only mapping prevents a later waveform subtraction from making a hit stale.
        self.limit = min(
            32 * 1024**2, max(0, psutil.virtual_memory().available - 2 * 1024**3)
        )
        if not isinstance(signal, np.memmap) or signal.mode != "r":
            self.limit = 0

    def _value(self, kind, ticks, channels, compute):
        if not self.limit:
            return compute()
        key = (kind, ticks.tobytes(), channels.tobytes())
        with self.lock:
            self.stats[kind + "_calls"] += 1
            found = self.cache.get(key)
            if found is not None:
                self.cache.move_to_end(key)
                self.stats[kind + "_hits"] += 1
                return found[0]
        result = compute()
        size = (
            len(key[1])
            + len(key[2])
            + (result[0].nbytes if kind == "template" else 0)
            + 384
        )
        with self.lock:
            if key not in self.cache and size <= self.limit:
                while self.used + size > self.limit:
                    self.used -= self.cache.popitem(last=False)[1][1]
                self.cache[key] = (result, size)
                self.used += size
                self.stats["peak_cache_bytes"] = max(
                    self.stats["peak_cache_bytes"], self.used
                )
        return result

    def peak(self, signal, ticks, channels, before, after):
        def compute():
            waveform = median(windows(signal, ticks, channels, before, after))
            return channels[np.argmax(np.sum(waveform**2, axis=0))]

        return self._value("peak", ticks, channels, compute)

    def template(self, original, signal, ticks, channels):
        return self._value(
            "template",
            ticks,
            channels,
            lambda: original(signal, ticks, channels, cpu_reader=self),
        )


class Session:
    def __init__(self):
        self.reader = None
        self.stats = dict(
            peak_calls=0,
            peak_hits=0,
            template_calls=0,
            template_hits=0,
            peak_cache_bytes=0,
        )

    def bind(self, signal):
        if signal.dtype != np.float32 or signal.ndim != 2:
            return None
        if self.reader is None or self.reader.signal() is not signal:
            self.reader = Reader(signal, self.stats)
        return self.reader


def current_reader(signal):
    scope = _session.get()
    return scope.bind(signal) if scope is not None else None


@contextmanager
def session(enabled=True):
    scope = Session() if enabled else None
    token = _session.set(scope)
    try:
        yield scope
    finally:
        _session.reset(token)
