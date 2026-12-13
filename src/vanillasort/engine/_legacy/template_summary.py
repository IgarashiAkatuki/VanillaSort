"""Waveform access for the local template summary on shared physical channels."""

import numpy as np
from numba import njit
from numba.typed import List


@njit(cache=True, nogil=True)
def _copy_windows(columns, samples, before, result):
    events, width, channels = result.shape
    frames = len(columns[0])
    # Keep a few output waveforms hot while filling them from the channel files.
    for first in range(0, events, 4):
        for ch in range(channels):
            column = columns[ch]
            for i in range(first, min(first + 4, events)):
                time = samples[i]
                if time < before - width or time >= frames + before:
                    for j in range(width):
                        result[i, j, ch] = 0
                    continue
                start = time - before
                if start >= 0 and start + width <= frames:
                    for j in range(width):
                        result[i, j, ch] = column[start + j]
                else:
                    for j in range(width):
                        frame = start + j
                        result[i, j, ch] = column[frame] if 0 <= frame < frames else 0


class SummaryWindows:
    def __init__(self, cache, columns, compiled):
        self.cache = cache
        self.columns = List(columns) if compiled else None
        self.backend = "numba" if compiled else "numpy"

    def windows(self, samples, before, after, *, scaled):
        if self.columns is None:
            return self.cache.windows(samples, before, after, scaled=scaled)
        samples = np.asarray(samples, dtype=np.int64)
        result = np.empty((len(samples), before + after, self.cache.channels), np.float32)
        _copy_windows(self.columns, samples, before, result)
        if scaled:
            result /= self.cache.scale
        self.cache.peak_window_bytes = max(self.cache.peak_window_bytes, result.nbytes)
        return result

    @staticmethod
    def template_median(waves):
        # Partition a private, contiguous event axis. Coherence still needs waves.
        n, width, channels = waves.shape
        packed = np.array(waves.reshape(n, -1).T, order="C", copy=True)
        return np.median(packed, axis=-1, overwrite_input=True).reshape(width, channels)


def reader(cache, event_count, reference_windows):
    if not event_count or getattr(cache.windows, "__func__", None) is not reference_windows:
        return cache
    source = cache.values["physical"] if cache.memory else getattr(cache, "_physical_views", {})
    if not cache.channels or len(source) != cache.channels:
        return cache
    # Positive scales preserve zero padding when scaling the completed window once.
    if cache.scale.dtype != np.float32 or not np.all(np.isfinite(cache.scale) & (cache.scale > 0)):
        return cache
    # On a small job Numba setup can cost more than it saves. Use the same
    # contiguous median in either case. 72 is the local summary window width.
    compiled = event_count * 72 * cache.channels >= 3_000_000
    columns = []
    if compiled:
        for i in range(cache.channels):
            col = np.asarray(source[i]).view()
            if col.shape != (cache.frames,) or col.dtype != np.float32 or not col.flags.c_contiguous:
                return cache
            col.flags.writeable = False
            columns.append(col)
    return SummaryWindows(cache, columns, compiled)
