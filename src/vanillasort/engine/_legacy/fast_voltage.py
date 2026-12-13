"""Re-use native sparse peak detection and evaluate independent voltage blocks in parallel."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from time import perf_counter
import numpy as np
import psutil
from numba import njit
from scipy import fft
from scipy.ndimage import maximum_filter1d
from threadpoolctl import threadpool_limits
from vanillasort.engine._legacy.voltage_post import V, core, _describe, _train_context
from vanillasort.engine._legacy.peak_processing import _candidate_mask


@njit(cache=True, nogil=True)
def best_seven(x, h, ch, t):
    a = b = c = d = e = f = g = 0.0
    for k in range(h.shape[0]):
        r = t - 21 + k
        for j in range(len(ch)):
            u = ch[j]
            v = h[k, j]
            a += x[r, u] * v
            b += x[r + 1, u] * v
            c += x[r + 2, u] * v
            d += x[r + 3, u] * v
            e += x[r + 4, u] * v
            f += x[r + 5, u] * v
            g += x[r + 6, u] * v
    best = -1e35
    shift = 0
    for idx, val in enumerate((a, b, c, d, e, f, g)):
        if val > best:
            best, shift = val, idx - 3
    return best, shift


@njit(cache=True, nogil=True)
def fit_known(x, bank, ch, power, rel, t, u, order):
    amp = np.zeros(len(t), np.float32)
    shift = np.zeros(len(t), np.int32)
    for turn in range(2):
        for k in range(len(order)):
            i = order[k] if turn == 0 else order[len(order) - 1 - k]
            unit = u[i]
            tick = t[i]
            if tick < 21 or tick + 32 > len(x) or rel[unit] < 0.35 or power[unit] < 0.001:
                continue
            if turn and amp[i] > 0:
                V_subtract(x, bank[unit], ch[unit], tick + shift[i], -amp[i])
            dot, lag = best_seven(x, bank[unit], ch[unit], tick)
            a = min(1.9, max(0.0, dot / power[unit]))
            amp[i] = a if a >= 0.20 else 0.0
            shift[i] = lag
            if amp[i] > 0:
                V_subtract(x, bank[unit], ch[unit], tick + lag, amp[i])
    return amp, shift


V_subtract = V.subtract


def projected(x, bank, channels):
    """Same rank-two spatial product and FFTs, in bounded batches of units."""
    n, c = x.shape
    u = len(bank)
    left, s, right = np.linalg.svd(bank, full_matrices=False)
    rank = min(2, s.shape[1])
    space = np.zeros((c, u * rank), np.float32)
    kernels = np.empty((u * rank, V.WIDTH), np.float32)
    for i in range(u):
        sel = slice(i * rank, (i + 1) * rank)
        space[channels[i], sel] = right[i, :rank].T
        kernels[sel] = ((left[i, :, :rank] * s[i, :rank]).T)[:, ::-1]
    all_proj = x @ space
    out = np.empty((n, u), np.float32)
    nf = fft.next_fast_len(n + V.WIDTH - 1)
    for begin in range(0, u, 16):
        end = min(u, begin + 16)
        sel = slice(begin * rank, end * rank)
        series = np.ascontiguousarray(all_proj[:, sel].T)
        coeff = fft.rfft(series, n=nf, axis=1, workers=1)
        coeff *= fft.rfft(kernels[sel], n=nf, axis=1, workers=1)
        products = coeff.reshape(end - begin, rank, -1).sum(axis=1)
        out[:, begin:end] = fft.irfft(products, n=nf, axis=1, workers=1)[
            :, V.RIGHT - 1 : V.RIGHT - 1 + n
        ].T
    return out


def _block(signal, grid, ticks, units, first):
    _, centers, channels, banks, reps = grid
    end = min(first + 30000, len(signal))
    lo, hi = max(0, first - 96), min(len(signal), end + 96)
    center = (first + end) // 2
    left = int(np.clip(np.searchsorted(centers, center) - 1, 0, len(centers) - 1))
    right = min(left + 1, len(centers) - 1)
    frac = np.clip((center - centers[left]) / max(1, centers[right] - centers[left]), 0, 1)
    h = np.ascontiguousarray((1 - frac) * banks[left] + frac * banks[right], dtype=np.float32)
    rep = np.asarray((1 - frac) * reps[left] + frac * reps[right], np.float32)
    e = (h * h).sum(axis=1)
    power = np.maximum(e.sum(axis=1), 1e-4)
    rank = np.argsort(-e, axis=1, kind="stable").astype(np.int32)
    a, b = np.searchsorted(ticks, [lo, hi])
    t, u = ticks[a:b] - lo, units[a:b]
    x = np.array(signal[lo:hi], np.float32, order="C", copy=True)
    amps, lags = fit_known(x, h, channels, power, rep, t, u, np.argsort(-power[u], kind="stable"))
    interior = (t + lo >= first) & (t + lo < end)
    scores = projected(x, h, channels)
    sigma = np.maximum(0.01, V.mad(scores[::11]))
    existing = _describe(
        x,
        h,
        channels,
        rank,
        power,
        sigma,
        rep,
        t[interior],
        u[interior],
        amps[interior],
        lags[interior],
    )
    floor = np.maximum(3.9 * sigma, 0.34 * power)
    possible, occupied, finite = _candidate_mask(scores, floor, rep >= 0.5, t, u)
    if not finite:
        possible = (scores >= floor) & (
            scores == maximum_filter1d(scores, 7, axis=0, mode="nearest")
        )
        possible[:, rep < 0.5] = False
        possible &= ~occupied
    ix, iu = np.nonzero(possible)
    order = np.argsort(-scores[ix, iu] / sigma[iu], kind="stable")
    del scores, possible
    nt, nu, ef = core.parallel._find_voltage(
        x.copy(), h, channels, rank, power, sigma, rep, ix[order], iu[order], occupied
    )
    keep = (nt + lo >= first) & (nt + lo < end)
    nt, nu, ef = nt[keep], nu[keep], ef[keep]
    novel = _describe(
        x,
        h,
        channels,
        rank,
        power,
        sigma,
        rep,
        nt,
        nu,
        np.zeros(len(nt), np.float32),
        np.zeros(len(nt), np.int32),
    )
    return existing, nt + lo, nu, novel, ef


def extract(signal, rec, base, workers, stats):
    v = base.to_spike_vector()
    ticks = np.ascontiguousarray(v["sample_index"])
    units = np.ascontiguousarray(v["unit_index"])
    if not len(ticks):
        from vanillasort.engine._legacy.voltage_post import extract as original

        return original(signal, rec, base, workers)
    bytes_per_block = (30000 + 192) * (42 * len(base.unit_ids) + 16 * signal.shape[1] + 480)
    lanes = max(
        1,
        min(
            workers,
            (len(signal) + 29999) // 30000,
            psutil.virtual_memory().available // (3 * bytes_per_block),
        ),
    )
    with threadpool_limits(1), ThreadPoolExecutor(lanes) as pool:
        begin = perf_counter()
        grid = core.parallel._voltage_grid(signal, rec, base, pool, lanes)
        stats["grid_seconds"] = perf_counter() - begin
        begin = perf_counter()
        blocks = list(
            pool.map(partial(_block, signal, grid, ticks, units), range(0, len(signal), 30000))
        )
        stats["block_seconds"] = perf_counter() - begin
    existing, t, u, novel, raw = (np.concatenate(part) for part in zip(*blocks))
    refs = np.zeros((len(grid[0]), 5), np.float32)
    for k in range(len(refs)):
        local = existing[units == k]
        if len(local):
            refs[k] = [
                np.median(local[:, 0]),
                np.quantile(local[:, 0], 0.2),
                np.median(local[:, 2]),
                np.median(local[:, 3]),
                np.mean((local[:, 0] > 0.65) & (local[:, 2] > 0.65)),
            ]
    x = np.column_stack((existing, _train_context(ticks, units, grid[0], True, len(signal), refs)))
    nx = np.column_stack((novel, _train_context(t, u, grid[0], False, len(signal), refs)))
    stats["block_workers"] = lanes
    return dict(x=x, nx=nx, t=t, u=u, raw=raw)
