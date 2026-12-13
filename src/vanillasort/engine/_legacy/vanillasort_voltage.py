"""Refine VanillaSort spike assignments using local multichannel voltage templates.

Run from raw voltage:
    python vanillasort_voltage.py RECORDING_FOLDER NEW_OUTPUT

Reuse an existing sorting on the same samples:
    python vanillasort_voltage.py RECORDING_FOLDER NEW_OUTPUT --seed SORTING_FOLDER

The release expects a single 30 kHz SpikeInterface recording and probe geometry.
The default uses three CPU refinement passes and retains seed unit IDs.
Use --passes 5 to reproduce the five-pass development and validation arm.
Set VANILLASORT_RELEASE to the directory containing vanillasort_curation.py if
the existing release and its upstream dependencies are installed elsewhere.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numba import njit
from scipy import fft
from scipy.ndimage import maximum_filter1d
from scipy.signal.windows import tukey
from threadpoolctl import threadpool_limits

_DEFAULT_RELEASE = Path(__file__).resolve().parent
from vanillasort.engine._legacy import vanillasort_curation as release
import spikeinterface as si

FS = 30000
if __package__:
    from . import vs_cpu_grid
else:
    from vanillasort.engine._legacy import vs_cpu_grid
LEFT, RIGHT = 18, 29
WIDTH = LEFT + RIGHT
on_save_start = None  # The recording-scoped CLI can observe the atomic output write.


POLICIES = {
    "broad": (4.2, 0.38, 0.38, 0.50, 4.2),
    "balanced": (5.2, 0.47, 0.54, 0.66, 5.1),
    "strict": (6.5, 0.57, 0.67, 0.76, 6.0),
}


def mad(a, axis=0):
    return 1.4826 * np.median(
        np.abs(a - np.median(a, axis=axis, keepdims=True)), axis=axis
    )


def spatial_groups(recording):
    groups = np.empty(recording.get_num_channels(), np.intp)
    for index, channels in enumerate(release.motion_backend.channel_groups(recording)):
        groups[channels] = index
    return groups


def whiten_recording(recording, folder):
    folder = Path(folder)
    n, c = recording.get_num_samples(), recording.get_num_channels()
    if recording.get_num_segments() != 1 or recording.get_sampling_frequency() != FS:
        raise ValueError("This release expects one 30 kHz segment.")
    if n < WIDTH + 8 or c == 0:
        raise ValueError(
            "Need at least one channel and enough samples for a complete waveform."
        )
    folder.mkdir(exist_ok=True, parents=True)
    with release.motion_backend.normalized_signal(
        recording, folder, release.preset.b.MODEL_PATH
    ) as x:
        ii = np.linspace(1, n - 1, min(85000, n - 1), dtype=np.int64)
        a, b = np.asarray(x[ii], np.float64), np.asarray(x[ii - 1], np.float64)
        a_clip, b_clip = np.clip(a, -2.5, 2.5), np.clip(b, -2.5, 2.5)
        rho = float(
            np.clip(
                0.90
                * np.median(
                    np.sum(a_clip * b_clip, axis=0)
                    / np.maximum(1e-10, (b_clip * b_clip).sum(axis=0))
                ),
                0,
                0.90,
            )
        )
        innovation = a - rho * b
        scale = np.maximum(mad(innovation), 1e-4)
        z = np.clip(innovation / scale, -2.5, 2.5)
        groups = spatial_groups(recording)
        W = np.zeros((c, c), np.float64)
        for g in np.unique(groups):
            ids = np.flatnonzero(groups == g)
            cov = np.atleast_2d(np.cov(z[:, ids], rowvar=False))
            cov = 0.85 * cov + 0.15 * np.diag(np.maximum(np.diag(cov), 1e-4))
            d, u = np.linalg.eigh(cov)
            W[np.ix_(ids, ids)] = (u / np.sqrt(np.maximum(d, 0.025))) @ u.T
        W /= scale[:, None]
        W /= np.maximum(mad(innovation @ W), 1e-4)[None, :]
        W = np.array(W, np.float32)
        dest = folder / "whitened.npy"
        pending = folder / "whitened.pending.npy"
        y = np.lib.format.open_memmap(
            pending, mode="w+", dtype=np.float32, shape=(n, c)
        )
        for first in range(0, n, 90000):
            stop = min(first + 90000, n)
            raw = np.asarray(x[first:stop])
            prev = np.empty_like(raw)
            prev[0] = x[max(first - 1, 0)]
            prev[1:] = raw[:-1]
            y[first:stop] = (raw - rho * prev) @ W
        y.flush()
        del y
        pending.replace(dest)
    return dict(samples=n, channels=c, ar1=rho, shrinkage=0.15, ground_truth_used=False)


def nearby_times(train, center, count, max_distance=None):
    p = int(np.searchsorted(train, center))
    sample = train[max(0, p - count) : min(len(train), p + count)]
    if max_distance is not None:
        sample = sample[np.abs(sample - center) <= max_distance]
    if len(sample) > count:
        order = np.argsort(np.abs(sample - center), kind="stable")[:count]
        sample = np.sort(sample[order])
    return sample


def snippets(signal, t, channels, pad=0):
    offs = np.arange(-LEFT - pad, RIGHT + pad)
    return signal[(t[:, None, None] + offs[None, :, None]), channels[None, None, :]]


def cosine(a, b):
    return float(
        np.sum(a * b) / np.sqrt(max(1.0e-12, float(np.sum(a * a) * np.sum(b * b))))
    )


def local_template(signal, t, channels, *, cpu_reader=None):
    if len(t) < 21:
        return np.zeros((WIDTH, len(channels)), np.float32), 0.0
    x = (snippets(signal, t, channels, 3) if cpu_reader is None else
         vs_cpu_grid.windows(signal, t, channels, LEFT + 3, RIGHT + 3))
    median = np.median if cpu_reader is None else vs_cpu_grid.median
    x = x - x.mean(axis=1, keepdims=True)
    taper = tukey(WIDTH, 0.18).astype(np.float32)[:, None]
    even = median(x[::2, 3:-3], axis=0) * taper
    odd = median(x[1::2, 3:-3], axis=0) * taper
    base = 0.5 * (even + odd)
    active = np.argsort(-np.sum(base**2, axis=0), kind="stable")[
        : min(8, len(channels))
    ]
    repeat = cosine(even[:, active], odd[:, active])
    target = base[:, active].T.copy().T
    selector = x[:, :, active]
    dots = np.column_stack(
        [np.einsum("ntc,tc->n", selector[:, s : s + WIDTH], target) for s in range(7)]
    )
    best = np.argmax(dots, axis=1)
    aligned = x[np.arange(len(x))[:, None], best[:, None] + np.arange(WIDTH)]
    h = median(aligned, axis=0) * taper
    u, s, vt = np.linalg.svd(h, full_matrices=False)
    h = (u[:, :3] * s[:3]) @ vt[:3]
    power = (h * h).sum(axis=0)
    h[:, power < 0.012 * max(power.max(), 1.0e-8)] = 0.0
    return np.asarray(h, np.float32), repeat


def template_grid(signal, recording, sorting, *, cpu_reader=None):
    if cpu_reader is None:
        cpu_reader = vs_cpu_grid.current_reader(signal)
    n, c = signal.shape
    geometry = recording.get_channel_locations()
    groups = spatial_groups(recording)
    try:
        raw_main = sorting.get_property("main_channel_id")
        main = None if raw_main is None else recording.ids_to_indices(raw_main)
    except (ValueError, TypeError, KeyError, IndexError):
        main = None
    trains = [
        np.array(sorting.get_unit_spike_train(u), np.int64) for u in sorting.unit_ids
    ]
    centers = np.arange(4 * FS, n, 8 * FS, dtype=np.int64)
    if not len(centers):
        centers = np.array([n // 2], np.int64)
    # spatial support stays inside each electrode group, including on multishank recordings.
    k = min(24, min(np.count_nonzero(groups == g) for g in np.unique(groups)))
    channels = np.empty((len(trains), k), np.int32)
    bank = np.zeros((len(centers), len(trains), WIDTH, k), np.float32)
    reliability = np.zeros((len(centers), len(trains)), np.float32)
    for i, train in enumerate(trains):
        valid = train[(train >= LEFT + 3) & (train + RIGHT + 3 <= n)]
        if not len(valid):
            channels[i] = np.arange(k)
            continue
        probe = valid[np.linspace(0, len(valid) - 1, min(96, len(valid))).astype(int)]
        region = (
            np.arange(c) if main is None else np.flatnonzero(groups == groups[main[i]])
        )
        if cpu_reader is None:
            median = np.median(snippets(signal, probe, region), axis=0)
            main_idx = region[np.argmax(np.sum(median**2, axis=0))]
        else:
            main_idx = cpu_reader.peak(signal, probe, region, LEFT, RIGHT)
        region = np.flatnonzero(groups == groups[main_idx])
        channels[i] = region[
            np.argsort(
                ((geometry[region] - geometry[main_idx]) ** 2).sum(axis=1),
                kind="stable",
            )[:k]
        ]
        for g, center in enumerate(centers):
            local = nearby_times(valid, center, 120)
            if cpu_reader is None:
                bank[g, i], reliability[g, i] = local_template(signal, local, channels[i])
            else:
                bank[g, i], reliability[g, i] = cpu_reader.template(local_template, signal, local, channels[i])
    return trains, centers, channels, bank, reliability


@njit(cache=True)
def best_dot(values, h, channels, t, jitter):
    best = -1.0e35
    lag = 0
    for shift in range(-jitter, jitter + 1):
        dot = 0.0
        start = t + shift - LEFT
        for w in range(WIDTH):
            for j in range(len(channels)):
                dot += values[start + w, channels[j]] * h[w, j]
        if dot > best:
            best, lag = dot, shift
    return best, lag


@njit(cache=True)
def subtract(values, h, channels, t, a):
    start = t - LEFT
    for w in range(WIDTH):
        for j in range(len(channels)):
            values[start + w, channels[j]] -= a * h[w, j]


@njit(cache=True)
def fit_known(values, bank, channels, power, reliability, times, units, order):
    amp = np.zeros(len(times), np.float32)
    shift = np.zeros(len(times), np.int32)
    for pass_id in range(2):
        for k in range(len(order)):
            idx = order[k] if pass_id == 0 else order[len(order) - 1 - k]
            t, u = times[idx], units[idx]
            if (
                t < LEFT + 3
                or t + RIGHT + 3 > len(values)
                or reliability[u] < 0.35
                or power[u] < 1.0e-3
            ):
                continue
            if pass_id and amp[idx] > 0:
                subtract(values, bank[u], channels[u], t + shift[idx], -amp[idx])
            dot, lag = best_dot(values, bank[u], channels[u], t, 3)
            a = min(1.9, max(0.0, dot / power[u]))
            amp[idx] = a if a >= 0.20 else 0.0
            shift[idx] = lag
            if amp[idx] > 0:
                subtract(values, bank[u], channels[u], t + lag, amp[idx])
    return amp, shift


def projected_scores(values, bank, channels):
    # Use the first two separable components to propose peaks, then verify every
    # proposal with the full template in the residual, at its own best integer lag.
    n, c = values.shape
    u = len(channels)
    left, s, right = np.linalg.svd(bank, full_matrices=False)
    rank = min(2, s.shape[1])
    space = np.zeros((c, u * rank), np.float32)
    kernels = np.empty((u * rank, WIDTH), np.float32)
    for i in range(u):
        space[channels[i], i * rank : (i + 1) * rank] = right[i, :rank].T
        kernels[i * rank : (i + 1) * rank] = ((left[i, :, :rank] * s[i, :rank]).T)[
            :, ::-1
        ]
    projected = np.ascontiguousarray((values @ space).T)
    nf = fft.next_fast_len(n + WIDTH - 1)
    coeff = fft.rfft(projected, n=nf, axis=1, workers=2)
    coeff *= fft.rfft(kernels, n=nf, axis=1, workers=2)
    products = coeff.reshape(u, rank, -1).sum(axis=1)
    scores = fft.irfft(products, n=nf, axis=1, workers=2)[
        :, RIGHT - 1 : RIGHT - 1 + n
    ].T
    return np.ascontiguousarray(scores)


@njit(cache=True)
def residual_candidates(
    values, bank, channels, order_ch, power, sigma, reliability, ts, us, occupied
):
    added_t = np.empty(len(ts), np.int64)
    added_u = np.empty(len(ts), np.int32)
    evidence = np.empty((len(ts), 5), np.float32)
    count = 0
    for i in range(len(ts)):
        t, u = ts[i], us[i]
        if (
            t < LEFT + 3
            or t + RIGHT + 3 > len(values)
            or occupied[t, u]
            or reliability[u] < 0.50
        ):
            continue
        dot, lag = best_dot(values, bank[u], channels[u], t, 2)
        t += lag
        if occupied[t, u]:
            continue
        amp = dot / power[u]
        z = dot / sigma[u]
        unit_z = power[u] / sigma[u]
        if z < 4.2 or amp < 0.38 or amp > 2.05 or unit_z < 4.2:
            continue
        x2 = h2 = cross = 0.0
        count_ch = min(6, channels.shape[1])
        for j in range(count_ch):
            col = order_ch[u, j]
            ch = channels[u, col]
            for w in range(WIDTH):
                x = values[t - LEFT + w, ch]
                h = bank[u, w, col]
                x2 += x * x
                h2 += h * h
                cross += x * h
        shape = cross / np.sqrt(
            max(h2 * max(x2 - 0.85 * WIDTH * count_ch, 0.20 * h2), 1.0e-8)
        )
        if shape < 0.38:
            continue
        subtract(values, bank[u], channels[u], t, amp)
        occupied[max(0, t - 24) : min(len(values), t + 25), u] = True
        added_t[count], added_u[count] = t, u
        evidence[count, 0] = z
        evidence[count, 1] = amp
        evidence[count, 2] = shape
        evidence[count, 3] = reliability[u]
        evidence[count, 4] = unit_z
        count += 1
    return added_t[:count], added_u[:count], evidence[:count]


def catalog(
    signal,
    recording,
    sorting,
    show=False,
    model=None,
    residual_path=None,
    only_subtract=False,
):
    n, c = signal.shape
    if model is None:
        model = template_grid(signal, recording, sorting)
    trains, grid, channels, bank, reliability = model
    if not trains:
        return dict(
            t=np.empty(0, np.int64),
            u=np.empty(0, np.int32),
            features=np.empty((0, 5), np.float32),
        )
    residual_file = (
        np.lib.format.open_memmap(
            residual_path, mode="w+", dtype=np.float32, shape=signal.shape
        )
        if residual_path is not None
        else None
    )
    tt = np.concatenate(trains)
    uu = np.concatenate([np.full(len(x), i, np.int32) for i, x in enumerate(trains)])
    order = np.argsort(tt, kind="stable")
    tt, uu = tt[order], uu[order]
    out_t, out_u, out_f = [], [], []
    original_t, original_u, original_amp, original_rep = [], [], [], []
    for b0 in range(0, n, FS):
        b1 = min(b0 + FS, n)
        lo = max(0, b0 - 2 * WIDTH)
        hi = min(n, b1 + 2 * WIDTH)
        center = (b0 + b1) // 2
        l = int(np.clip(np.searchsorted(grid, center) - 1, 0, len(grid) - 1))
        r = min(l + 1, len(grid) - 1)
        ratio = np.clip((center - grid[l]) / max(1, grid[r] - grid[l]), 0, 1)
        h = np.ascontiguousarray(
            (1 - ratio) * bank[l] + ratio * bank[r], dtype=np.float32
        )
        rep = np.asarray(
            (1 - ratio) * reliability[l] + ratio * reliability[r], np.float32
        )
        energy_ch = np.sum(h * h, axis=1)
        power = np.maximum(energy_ch.sum(axis=1), 0.0001)
        order_ch = np.argsort(-energy_ch, axis=1, kind="stable").astype(np.int32)
        residual = np.array(signal[lo:hi], np.float32, copy=True, order="C")
        a, b = tt.searchsorted([lo, hi])
        t, u = tt[a:b] - lo, uu[a:b]
        sequence = np.argsort(-power[u], kind="stable")
        amp, _ = fit_known(residual, h, channels, power, rep, t, u, sequence)
        if residual_file is not None:
            residual_file[b0:b1] = residual[b0 - lo : b1 - lo]
        if only_subtract:
            continue
        interior = (t + lo >= b0) & (t + lo < b1)
        original_t.append(t[interior] + lo)
        original_u.append(u[interior])
        original_amp.append(amp[interior])
        original_rep.append(rep[u[interior]])
        scores = projected_scores(residual, h, channels)
        sigma = np.maximum(mad(scores[::11]), 0.01)
        possible = (scores >= np.maximum(3.9 * sigma, 0.34 * power)) & (
            scores == maximum_filter1d(scores, size=7, axis=0, mode="nearest")
        )
        eligible = rep >= 0.50
        possible[:, ~eligible] = False
        occupied = np.zeros_like(possible)
        for t0, u0 in zip(t, u):
            occupied[max(0, t0 - 24) : min(len(residual), t0 + 25), u0] = True
        st, su = np.nonzero(possible & ~occupied)
        priority = np.argsort(-scores[st, su] / sigma[su], kind="stable")
        nt, nu, nf = residual_candidates(
            residual,
            h,
            channels,
            order_ch,
            power,
            sigma,
            rep,
            st[priority],
            su[priority],
            occupied,
        )
        nt += lo
        ok = (nt >= b0) & (nt < b1)
        out_t.append(nt[ok])
        out_u.append(nu[ok])
        out_f.append(nf[ok])
        if show and ((b0 // FS + 1) % 30 == 0 or b1 == n):
            print("RESIDUAL", b1 // FS, "/", n // FS, flush=True)
    if residual_file is not None:
        residual_file.flush()
        del residual_file
    if only_subtract:
        return None
    return dict(
        t=np.concatenate(out_t),
        u=np.concatenate(out_u),
        features=np.concatenate(out_f),
        original_t=np.concatenate(original_t),
        original_u=np.concatenate(original_u),
        original_amp=np.concatenate(original_amp),
        original_rep=np.concatenate(original_rep),
    )


def original_trains(sorting):
    return [sorting.get_unit_spike_train(u) for u in sorting.unit_ids]


def amplitude_bounds(amps, rep):
    a = amps[(rep >= 0.65) & (amps >= 0.62) & (amps <= 1.55)]
    if len(a) < 32:
        return 0.43, 1.85
    center = np.median(a)
    span = max(0.085, float(mad(a)))
    return float(np.clip(center - 2.75 * span, 0.43, 0.83)), float(
        np.clip(center + 3.1 * span, 1.29, 1.85)
    )


def materialize(seed, events, policy, clean=False):
    trains = original_trains(seed)
    if not len(trains):
        return seed, dict(added=0, removed=0)
    features = events["features"]
    rule = POLICIES.get(policy, POLICIES["strict"])
    pick = (features >= np.array(rule, np.float32)).all(axis=1)
    bounds = [
        amplitude_bounds(
            events["original_amp"][events["original_u"] == i],
            events["original_rep"][events["original_u"] == i],
        )
        for i in range(len(trains))
    ]
    extra_amp = features[:, 1]
    ev_u = events["u"]
    if policy in ("calibrated", "selective", "tight"):
        limits = np.asarray(bounds)[ev_u]
        pick &= (extra_amp >= limits[:, 0]) & (extra_amp <= limits[:, 1])
        if policy in ("selective", "tight"):
            pick &= (features[:, 0] >= 7.5) & (features[:, 2] >= 0.68)
        if policy == "tight":
            pick &= (features[:, 0] >= 8.5) & (extra_amp >= 0.72)
    t, u, f = events["t"][pick], events["u"][pick], features[pick]
    keep = (
        release.preset.b.within_unit_keep(t, f[:, 0], u, 24)
        if len(t)
        else np.empty(0, bool)
    )
    t, u = t[keep], u[keep]
    merged = {}
    removed = added = 0
    for i, train in enumerate(trains):
        origin = events["original_u"] == i
        np.testing.assert_array_equal(events["original_t"][origin], train)
        known = train
        if clean:
            amp, rep = events["original_amp"][origin], events["original_rep"][origin]
            if policy in ("calibrated", "selective", "tight"):
                low, high = bounds[i]
                discard = ((amp < low) | (amp > min(1.88, high + 0.12))) & (rep >= 0.68)
            else:
                discard = (amp <= 0.20) & (rep >= 0.72)
            if (~discard).sum() >= 24:
                known = train[~discard]
                removed += int(discard.sum())
        extra = t[u == i]
        if len(train) and len(extra):
            ii = np.searchsorted(train, extra)
            d = np.minimum(
                np.abs(extra - train[np.minimum(ii, len(train) - 1)]),
                np.abs(extra - train[np.maximum(ii - 1, 0)]),
            )
            extra = extra[d > 24]
        merged[seed.unit_ids[i]] = np.sort(np.concatenate([known, extra]))
        added += len(extra)
    out = si.NumpySorting.from_unit_dict(merged, seed.get_sampling_frequency())
    seed.copy_metadata(out)
    out.annotate(
        refinement_policy=policy, residual_cleaning=bool(clean), ground_truth_used=False
    )
    return out, dict(added=added, removed=removed)


def voltage_pass(signal, recording, sorting):
    events = catalog(signal, recording, sorting)
    return materialize(sorting, events, "calibrated", clean=True)


def refine_sorting(recording, seed, work_folder, *, passes=3):
    """Refine an existing single-segment, 30 kHz VanillaSort result. No labels are needed."""
    if seed.get_num_segments() != 1 or seed.get_sampling_frequency() != FS:
        raise ValueError("The seed must be a single 30 kHz sorting.")
    if not isinstance(passes, int) or passes < 1:
        raise ValueError("passes must be a positive integer.")
    folder = Path(work_folder)
    folder.mkdir(exist_ok=True, parents=True)
    t0 = time.perf_counter()
    history = []
    with TemporaryDirectory(dir=folder) as temp, threadpool_limits(4):
        whitening = whiten_recording(recording, temp)
        sig = np.load(Path(temp) / "whitened.npy", mmap_mode="r")
        try:
            cur = seed
            for i in range(1, passes + 1):
                start = time.perf_counter()
                cur, step = voltage_pass(sig, recording, cur)
                history.append(
                    dict(round=i, **step, seconds=time.perf_counter() - start)
                )
        finally:
            del sig
    return cur, dict(
        passes=passes,
        whitening=whitening,
        history=history,
        seconds=time.perf_counter() - t0,
        ground_truth_used=False,
    )


def sort_recording(
    recording,
    work_folder,
    *,
    passes=3,
    device="cuda",
    model_path=release.preset.b.MODEL_PATH,
    drift_fraction=0.30,
):
    """Sort raw voltage with the FP32 detector/GMM release, then refine jointly on the voltage."""
    folder = Path(work_folder)
    folder.mkdir(exist_ok=True, parents=True)
    seed, audit, decisions, ledger, contributed = release.sort_recording(
        recording,
        folder,
        device=device,
        model_path=model_path,
        drift_fraction=drift_fraction,
    )
    out, info = refine_sorting(recording, seed, folder, passes=passes)
    audit = {**audit, "voltage_refinement": info}
    return out, audit, decisions, ledger, contributed


def run_recording_cli(argv):
    parser = argparse.ArgumentParser(
        description="Sort a SpikeInterface recording with the frozen FP32 voltage refinement."
    )
    parser.add_argument("recording", type=Path)
    parser.add_argument("output", type=Path, help="New output directory.")
    parser.add_argument(
        "--seed",
        type=Path,
        help="Existing sorting on exactly the same samples and time origin.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--passes",
        type=int,
        default=3,
        help="Number of voltage refinement passes (default 3).",
    )
    args = parser.parse_args(argv)
    if args.passes < 1:
        parser.error("--passes must be a positive integer.")
    if args.output.exists():
        parser.error("Choose a new output directory.")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    recording = si.load(args.recording)
    with TemporaryDirectory(dir=args.output.parent) as temp, threadpool_limits(4):
        work = Path(temp)
        bundle = work / "result"
        bundle.mkdir()
        if args.seed is None:
            sorting, audit, _, _, _ = sort_recording(
                recording, work, device=args.device, passes=args.passes
            )
        else:
            sorting, audit = refine_sorting(
                recording, si.load(args.seed), work, passes=args.passes
            )
        if on_save_start is not None:
            on_save_start()
        sorting.save(folder=bundle / "sorting")
        (bundle / "audit.json").write_text(
            json.dumps(audit, default=release.legacy.json_value, allow_nan=False),
            encoding="utf-8",
        )
        bundle.rename(args.output)


if __name__ == "__main__":
    run_recording_cli(sys.argv[1:])
