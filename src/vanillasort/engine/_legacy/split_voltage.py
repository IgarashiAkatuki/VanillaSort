"""Generate the cluster split residual in independent one-second blocks."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import psutil
from vanillasort.engine._legacy.fast_voltage import fit_known
from vanillasort.engine._legacy import vanillasort_pipeline as core


def block(white, out, grid, times, units, start):
    voltage = core.parallel.voltage
    _, centers, channels, bank, reliability = grid
    end = min(start + voltage.FS, len(white))
    lo, hi = max(0, start - 2 * voltage.WIDTH), min(len(white), end + 2 * voltage.WIDTH)
    center = (start + end) // 2
    left = int(np.clip(np.searchsorted(centers, center) - 1, 0, len(centers) - 1))
    right = min(left + 1, len(centers) - 1)
    ratio = np.clip(
        (center - centers[left]) / max(1, centers[right] - centers[left]), 0, 1
    )
    h = np.ascontiguousarray(
        (1 - ratio) * bank[left] + ratio * bank[right], dtype=np.float32
    )
    rep = np.asarray(
        (1 - ratio) * reliability[left] + ratio * reliability[right], np.float32
    )
    power = np.maximum((h * h).sum(axis=1).sum(axis=1), 0.0001)
    a, b = times.searchsorted([lo, hi])
    u = units[a:b]
    signal = np.array(white[lo:hi], np.float32, order="C", copy=True)
    fit_known(
        signal,
        h,
        channels,
        power,
        rep,
        times[a:b] - lo,
        u,
        np.argsort(-power[u], kind="stable"),
    )
    out[start:end] = signal[start - lo : end - lo]


@contextmanager
def residual(white, recording, seed, grid, folder, workers, *, report):
    voltage = core.parallel.voltage
    times = np.concatenate(grid[0])
    units = np.repeat(
        np.arange(len(grid[0]), dtype=np.int32), [len(t) for t in grid[0]]
    )
    ix = np.argsort(times, kind="stable")
    times, units = times[ix], units[ix]
    del ix
    space = psutil.virtual_memory().available - 2 * 1024**3
    block_size = (
        (voltage.FS + 4 * voltage.WIDTH) * white.shape[1] * 4
        + 4 * grid[3][0].nbytes
        + 16 * 1024**2
    )
    slots = max(
        1,
        min(
            4, workers, (len(white) + voltage.FS - 1) // voltage.FS, space // block_size
        ),
    )

    def fill(target, lanes):
        run = partial(block, white, target, grid, times, units)
        starts = range(0, len(white), voltage.FS)
        if lanes == 1:
            for start in starts:
                run(start)
        else:
            with ThreadPoolExecutor(lanes) as pool:
                for _ in pool.map(run, starts):
                    pass

    with TemporaryDirectory(dir=folder) as temp:

        def mapped():
            return np.lib.format.open_memmap(
                Path(temp) / "residual.npy",
                mode="w+",
                shape=white.shape,
                dtype=np.float32,
            )

        out = None
        if space > white.nbytes + slots * block_size:
            try:
                out = np.empty(white.shape, np.float32)
            except MemoryError:
                pass
        if out is None:
            out = mapped()
        try:
            retry = False
            try:
                fill(out, slots)
            except MemoryError:
                if slots == 1 and isinstance(out, np.memmap):
                    raise
                retry = True
            if retry:
                if not isinstance(out, np.memmap):
                    out = None
                    out = mapped()
                slots = 1
                fill(out, slots)
            report.append(
                dict(
                    workers=slots,
                    bytes=out.nbytes,
                    backing="disk" if isinstance(out, np.memmap) else "ram",
                    memory_retry=retry,
                )
            )
            yield out
        finally:
            if isinstance(out, np.memmap):
                out._mmap.close()
