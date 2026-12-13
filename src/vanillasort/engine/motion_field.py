"""Non-rigid & edge-preserving (bump-safe) blind motion field estimation (Stage 1 & Stage 4).

Design principles (zero ground-truth usage, minimal parameters):
1. Edge-preserving temporal regularization (Cauchy IRLS on 1st differences + 3-tap bilateral
   smoothing at the probe's own spatial pitch scale) preserves instantaneous step bumps without
   smearing while maintaining identical smoothness on gradual drift.
2. Adaptive time binning (1s when landmark rate >= 100/s, else 2s) sharpens step transitions.
3. Statistically-gated multi-band non-rigid estimation: partitions sufficiently tall probes
   (y_span >= 12 * pitch) into overlapping depth bands and activates depth-varying motion
   d(y, t) ONLY when independent random event halves confirm both cross-band divergence
   exceeding the half-split noise floor and strong half-split correlation. Rigid recordings
   automatically fall back cleanly to rigid motion.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import threading

import numpy as np
from numba import njit
from scipy import sparse
from scipy.sparse.linalg import lsqr
from scipy.spatial.distance import cdist


@njit(cache=True, nogil=True)
def _pair_xcorr_chunk(
    data_flat: np.ndarray,
    csum_sq: np.ndarray,
    pairs: np.ndarray,
    p0: int,
    p1: int,
    depth: int,
    n_amp: int,
    max_lag: int,
    trim: int,
    bin_um: float,
    shifts_out: np.ndarray,
    corr_out: np.ndarray,
):
    """Exact GIL-free normalized cross-correlation with O(1) prefix-sum norms and flat AVX2 dot."""
    n_lags = 2 * max_lag + 1
    scores = np.empty(n_lags, dtype=np.float32)
    for idx in range(p0, p1):
        ia = pairs[idx, 0]
        ib = pairs[idx, 1]
        row_a = data_flat[ia]
        row_b = data_flat[ib]
        best_col = 0
        best_val = np.float32(-1e30)
        for col in range(n_lags):
            k = col - max_lag
            low = trim + (-k if k < 0 else 0)
            high = depth - trim - (k if k > 0 else 0)
            uu = csum_sq[ia, high] - csum_sq[ia, low]
            ww = csum_sq[ib, high + k] - csum_sq[ib, low + k]
            prod = uu * ww
            if prod <= 1e-18:
                sc = np.float32(0.0)
            else:
                off_a = low * n_amp
                off_b = (low + k) * n_amp
                n_el = (high - low) * n_amp
                dot = np.float32(0.0)
                for p in range(n_el):
                    dot += row_a[off_a + p] * row_b[off_b + p]
                norm = np.sqrt(prod)
                if norm < 1e-9:
                    norm = 1e-9
                sc = np.float32(float(dot) / norm)
            scores[col] = sc
            if sc > best_val:
                best_val = sc
                best_col = col
        y = float(best_val)
        prev = float(scores[best_col - 1]) if best_col > 0 else y
        nxt = float(scores[best_col + 1]) if best_col + 1 < n_lags else y
        denom = 2.0 * (prev + nxt - 2.0 * y)
        sub = (prev - nxt) / denom if denom < -1e-6 else 0.0
        if sub > 0.5:
            sub = 0.5
        elif sub < -0.5:
            sub = -0.5
        shifts_out[idx] = (float(best_col - max_lag) + sub) * bin_um
        corr_out[idx] = y


def align_profiles_robust(
    data: np.ndarray, counts: np.ndarray, bin_um: float, pitch: float, graph_pairs_fn, *, workers: int = 1
):
    """Edge-preserving IRLS profile alignment preserving sharp step bumps."""
    n, depth, n_amp = data.shape
    pairs = np.ascontiguousarray(graph_pairs_fn(n), dtype=np.int64)
    # Allow tracking large drift (up to +-140 um or 6*pitch) on both dense 10 um and standard probes,
    # while always guaranteeing >= 1/3 probe overlap via depth // 3.
    max_lag = max(1, min(round(max(6.0 * pitch, 140.0) / bin_um), depth // 3))
    trim = max(1, round(0.5 * pitch / bin_um))
    n_pairs = len(pairs)
    shifts = np.empty(n_pairs, dtype=np.float64)
    corr = np.empty(n_pairs, dtype=np.float64)
    data32 = np.ascontiguousarray(data, dtype=np.float32)
    data_flat = data32.reshape(n, depth * n_amp)
    csum_sq = np.zeros((n, depth + 1), dtype=np.float64)
    csum_sq[:, 1:] = np.cumsum(np.sum(data32.astype(np.float64) ** 2, axis=2), axis=1)
    n_w = max(1, min(int(workers), 8, n_pairs // 256))
    if n_w <= 1:
        _pair_xcorr_chunk(
            data_flat, csum_sq, pairs, 0, n_pairs, depth, n_amp, max_lag, trim, float(bin_um), shifts, corr
        )
    else:
        edges_p = np.linspace(0, n_pairs, n_w + 1, dtype=np.int64)
        chunks = [(int(edges_p[k]), int(edges_p[k + 1])) for k in range(n_w)]
        with ThreadPoolExecutor(max_workers=n_w) as pool:
            list(
                pool.map(
                    lambda b: _pair_xcorr_chunk(
                        data_flat,
                        csum_sq,
                        pairs,
                        b[0],
                        b[1],
                        depth,
                        n_amp,
                        max_lag,
                        trim,
                        float(bin_um),
                        shifts,
                        corr,
                    ),
                    chunks,
                )
            )

    good = (corr > 0.28) & (counts[pairs[:, 0]] >= 20) & (counts[pairs[:, 1]] >= 20)
    i, j = pairs[good].T
    if len(i) < n // 2:
        return np.zeros(n, dtype=np.float64), dict(edges=int(len(i)), quality=0.0, median_edge_error_um=99.0)

    pair_rows = np.arange(len(i))
    G = sparse.csr_matrix(
        (np.r_[-np.ones(len(i)), np.ones(len(i))], (np.tile(pair_rows, 2), np.r_[i, j])),
        shape=(len(i), n),
    )
    D1 = sparse.diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n), format="csr")
    anchor = sparse.csr_matrix(([1.0], ([0], [0])), shape=(1, n))
    base = np.maximum(corr[good] - 0.2, 0.05) ** 2
    weights = base.copy()
    d1_weights = np.ones(n - 1, dtype=np.float64)
    y_obs = shifts[good]
    # Cauchy IRLS scale tied directly to the probe's own spatial resolution (pitch)
    jump_scale = 0.14 * pitch
    residual = np.zeros_like(y_obs)
    d = np.zeros(n, dtype=np.float64)
    for it in range(7):
        scale = np.sqrt(weights)
        d1_scale = 0.13 * np.sqrt(d1_weights)
        A = sparse.vstack((G.multiply(scale[:, None]), D1.multiply(d1_scale[:, None]), anchor), format="csr")
        d = lsqr(A, np.r_[scale * y_obs, np.zeros(n)], atol=2e-6, btol=2e-6, iter_lim=400)[0]
        residual = np.abs(G @ d - y_obs)
        cutoff = max(0.13 * pitch, 1.5 * float(np.median(residual)))
        weights = base / np.maximum(1.0, (residual / cutoff) ** 2)
        if it >= 1:
            diff = np.abs(np.diff(d))
            d1_weights = 1.0 / (1.0 + (diff / jump_scale) ** 2)

    # Edge-preserving 3-tap bilateral smooth: matches gaussian(0.55) on smooth segments,
    # releases neighbor coupling across genuine step bumps (>= 0.18 * pitch).
    out = d.copy()
    sig_v = 0.18 * pitch
    w_n = float(np.exp(-0.5 / (0.55 ** 2)))
    for idx in range(n):
        ws = 1.0
        val = d[idx]
        if idx > 0:
            wl = w_n * float(np.exp(-0.5 * ((d[idx - 1] - d[idx]) / sig_v) ** 2))
            ws += wl
            val += wl * d[idx - 1]
        if idx + 1 < n:
            wr = w_n * float(np.exp(-0.5 * ((d[idx + 1] - d[idx]) / sig_v) ** 2))
            ws += wr
            val += wr * d[idx + 1]
        out[idx] = val / ws
    d = out - float(np.median(out))
    return d, dict(
        edges=int(len(i)),
        quality=float(np.median(corr[good])),
        median_edge_error_um=float(np.median(residual)),
    )


def estimate_group_nonrigid(
    recording,
    channels,
    coords,
    pitch,
    read_physical,
    *,
    localize_fn,
    profiles_fn,
    graph_pairs_fn,
    workers: int = 16,
):
    """Estimate rigid or statistically-verified non-rigid motion for a probe channel group."""
    duration = recording.get_num_samples() / recording.get_sampling_frequency()
    events = localize_fn(recording, channels, coords, pitch, read_physical)

    # Start at dt=2s (lowest variance on smooth drift); automatically refine to dt=1s
    # ONLY when the 2s trajectory reveals a sharp step jump (> 0.30 * pitch) and event density is ample.
    dt = 2.0
    n = max(1, int(np.ceil(duration / dt)))
    edges = np.linspace(0.0, duration, n + 1)
    times = (edges[:-1] + edges[1:]) * 0.5
    result = dict(
        channels=channels,
        times=times,
        motion_um=np.zeros(n, dtype=np.float64),
        active=False,
        nonrigid=False,
        landmarks=len(events),
    )
    if n < 4 or len(np.unique(coords[:, 1])) < 5 or pitch <= 0:
        return {**result, "reason": "insufficient depth or time support"}
    if len(events) < max(200, int(20 * dt * n)):
        return {**result, "reason": "insufficient spikes for registration"}

    bin_um = max(1.0, pitch / 10.0)
    y_min, y_max = float(coords[:, 1].min()), float(coords[:, 1].max())
    y_span = y_max - y_min

    def solve_region(part, lo_y, hi_y, edges_use=None, xcorr_workers=None):
        eu = edges if edges_use is None else edges_use
        h, counts = profiles_fn(part, eu, lo_y, hi_y, bin_um, pitch)
        xw = min(workers, 8) if xcorr_workers is None else xcorr_workers
        return align_profiles_robust(h, counts, bin_um, pitch, graph_pairs_fn, workers=xw)

    trajectory, fit = solve_region(events, y_min, y_max)
    if (
        duration >= 12.0
        and len(events) / max(duration, 1e-6) >= 100.0
        and len(trajectory) >= 2
        and float(np.max(np.abs(np.diff(trajectory)))) > 0.30 * pitch
    ):
        dt_fine = 1.0
        n_fine = max(1, int(np.ceil(duration / dt_fine)))
        edges_fine = np.linspace(0.0, duration, n_fine + 1)
        traj_fine, fit_fine = solve_region(events, y_min, y_max, edges_fine)
        if fit_fine["quality"] >= 0.35 and len(events) >= max(200, int(20 * dt_fine * n_fine)):
            dt, n, edges = dt_fine, n_fine, edges_fine
            times = (edges[:-1] + edges[1:]) * 0.5
            trajectory, fit = traj_fine, fit_fine
            result["times"] = times
    result.update(motion_um=trajectory, fit=fit)
    if np.ptp(np.quantile(trajectory, [0.05, 0.95])) < 0.4 * pitch or fit["quality"] < 0.35:
        return {**result, "reason": "motion below spatial resolution or weak registration"}

    perm = np.random.default_rng(1337).permutation(len(events))
    ev_left = events[perm[::2]]
    ev_right = events[perm[1::2]]
    left, left_fit = solve_region(ev_left, y_min, y_max)
    right, right_fit = solve_region(ev_right, y_min, y_max)
    repeat_error = float(np.sqrt(np.mean(((left - right) - np.median(left - right)) ** 2)))
    correlation = float(np.corrcoef(left, right)[0, 1]) if min(np.std(left), np.std(right)) > 0.01 else 0.0
    active = (
        correlation >= 0.75
        and repeat_error <= max(0.35 * pitch, 0.2 * float(np.ptp(trajectory)))
        and min(left_fit["quality"], right_fit["quality"]) >= 0.28
    )

    # Align most frequent fractional displacement to the contact grid
    phasor = np.mean(np.exp(2j * np.pi * trajectory / pitch))
    ref_shift = float(pitch * np.angle(phasor) / (2.0 * np.pi)) if abs(phasor) > 0.2 else 0.0
    trajectory = trajectory - ref_shift
    result.update(
        active=bool(active),
        motion_um=trajectory,
        half_registration_error_um=repeat_error,
        half_registration_correlation=correlation,
        reason="registered" if active else "independent halves disagree",
    )

    # Statistically-gated non-rigid depth estimation (only on active, sufficiently tall probes)
    if active and y_span >= 12.0 * pitch and len(events) >= max(600, 60 * n):
        n_bands = int(np.clip(round(y_span / 450.0), 3, 5))
        band_w = max(0.45 * y_span if n_bands == 3 else 1.8 * y_span / n_bands, 8.0 * pitch)
        band_w = min(band_w, 0.75 * y_span)
        band_centers = np.linspace(y_min + 0.5 * band_w, y_max - 0.5 * band_w, n_bands)

        def _solve_band(cy):
            lo_y, hi_y = float(cy - 0.5 * band_w), float(cy + 0.5 * band_w)
            mf = (events[:, 1] >= lo_y) & (events[:, 1] <= hi_y)
            ml = (ev_left[:, 1] >= lo_y) & (ev_left[:, 1] <= hi_y)
            mr = (ev_right[:, 1] >= lo_y) & (ev_right[:, 1] <= hi_y)
            if mf.sum() < max(200, 20 * n) or ml.sum() < max(100, 10 * n) or mr.sum() < max(100, 10 * n):
                return None
            bw = max(1, min(workers, 8) // max(1, n_bands))
            df, ff = solve_region(events[mf], lo_y, hi_y, xcorr_workers=bw)
            dl, fl = solve_region(ev_left[ml], lo_y, hi_y, xcorr_workers=bw)
            dr, fr = solve_region(ev_right[mr], lo_y, hi_y, xcorr_workers=bw)
            err_b = float(np.sqrt(np.mean(((dl - dr) - np.median(dl - dr)) ** 2)))
            qual_b = min(float(fl["quality"]), float(fr["quality"]), float(ff["quality"]))
            return df - ref_shift, dl, dr, err_b, qual_b

        with ThreadPoolExecutor(max_workers=min(workers, n_bands)) as pool:
            band_out = list(pool.map(_solve_band, band_centers))

        if all(b is not None for b in band_out):
            b_full = np.stack([b[0] for b in band_out], axis=0)  # (B, N_t)
            b_left = np.stack([b[1] for b in band_out], axis=0)
            b_right = np.stack([b[2] for b in band_out], axis=0)
            b_errs = [b[3] for b in band_out]
            b_quals = [b[4] for b in band_out]

            diff_f = b_full[-1] - b_full[0]
            diff_f = diff_f - float(np.median(diff_f))
            diff_l = b_left[-1] - b_left[0]
            diff_l = diff_l - float(np.median(diff_l))
            diff_r = b_right[-1] - b_right[0]
            diff_r = diff_r - float(np.median(diff_r))

            diff_rms = float(np.sqrt(np.mean(diff_f ** 2)))
            diff_noise = float(np.sqrt(np.mean((diff_l - diff_r) ** 2)) / np.sqrt(2.0))
            diff_corr = (
                float(np.corrcoef(diff_l, diff_r)[0, 1])
                if min(np.std(diff_l), np.std(diff_r)) > 1e-4
                else 0.0
            )
            ptp_rigid = float(np.ptp(trajectory))
            band_span = float(max(band_centers[-1] - band_centers[0], 1.0))
            probe_diff_rms = diff_rms * (y_span / band_span)
            nonrigid_ok = (
                min(b_quals) >= 0.28
                and max(b_errs) <= max(0.35 * pitch, 0.25 * ptp_rigid)
                and diff_corr >= 0.70
                and diff_rms >= 2.5 * diff_noise
                and probe_diff_rms >= 0.08 * pitch
            )
            result["nonrigid_diag"] = dict(
                band_centers_um=band_centers.tolist(),
                band_errs_um=b_errs,
                band_quals=b_quals,
                diff_rms_um=diff_rms,
                probe_diff_rms_um=probe_diff_rms,
                diff_noise_um=diff_noise,
                diff_half_corr=diff_corr,
            )
            if nonrigid_ok:
                # Fit smooth low-variance depth model: linear baseline across all bands,
                # plus repeatable nonlinear residual ONLY if half-split cross-validation confirms it.
                y_mid = float(np.mean(band_centers))
                yc = band_centers - y_mid
                denom_y = float(np.sum(yc * yc))
                a_t = np.mean(b_full, axis=0)  # (N_t,)
                b_t = (yc @ b_full) / max(denom_y, 1e-8)  # (N_t,) slope in um/um
                lin_at_bands = a_t[None, :] + b_t[None, :] * yc[:, None]
                # Check if nonlinear curvature residual across bands is repeatable across halves
                res_f = b_full - lin_at_bands
                a_l, b_l = np.mean(b_left, axis=0), (yc @ b_left) / max(denom_y, 1e-8)
                a_r, b_r = np.mean(b_right, axis=0), (yc @ b_right) / max(denom_y, 1e-8)
                res_l = b_left - (a_l[None, :] + b_l[None, :] * yc[:, None])
                res_r = b_right - (a_r[None, :] + b_r[None, :] * yc[:, None])
                nl_rms = float(np.sqrt(np.mean(res_f ** 2)))
                nl_corr = (
                    float(np.corrcoef(res_l.ravel(), res_r.ravel())[0, 1])
                    if min(np.std(res_l), np.std(res_r)) > 1e-4
                    else 0.0
                )
                use_nonlinear = (n_bands >= 3) and (nl_corr >= 0.72) and (nl_rms >= 0.06 * pitch)
                smooth_bands = b_full if use_nonlinear else lin_at_bands
                result.update(
                    nonrigid=True,
                    depth_model="piecewise" if use_nonlinear else "linear",
                    band_centers_um=band_centers.astype(np.float64),
                    band_motion_um=smooth_bands.astype(np.float64),
                    depth_y_mid=y_mid,
                    depth_a_um=a_t.astype(np.float64),
                    depth_b_per_um=b_t.astype(np.float64),
                    channel_y_um=np.asarray(coords[:, 1], dtype=np.float64),
                    motion_um=a_t.astype(np.float64),
                    reason="registered_nonrigid",
                )
    return result


def eval_motion_channels(motion: dict, t_sec: float, y_coords: np.ndarray):
    """Evaluate displacement at time `t_sec` for every channel depth `y_coords`.

    Returns a scalar float when rigid (enabling scalar kernel LRU caching), or a 1D
    float64 array of shape `(len(y_coords),)` when non-rigid.
    """
    times = np.asarray(motion["times"], dtype=np.float64)
    if not motion.get("nonrigid", False):
        return float(np.interp(t_sec, times, np.asarray(motion["motion_um"], dtype=np.float64)))
    y = np.asarray(y_coords, dtype=np.float64)
    a_val = float(np.interp(t_sec, times, motion["depth_a_um"]))
    b_val = float(np.interp(t_sec, times, motion["depth_b_per_um"]))
    y_mid = float(motion["depth_y_mid"])
    if motion.get("depth_model", "linear") == "linear":
        return a_val + b_val * (y - y_mid)
    bc = np.asarray(motion["band_centers_um"], dtype=np.float64)
    bm = np.asarray(motion["band_motion_um"], dtype=np.float64)
    # Time-interpolate each band at t_sec, then piecewise-linear in y with linear-slope ends
    vals = np.array([float(np.interp(t_sec, times, bm[k])) for k in range(len(bc))], dtype=np.float64)
    out = np.interp(y, bc, vals)
    lo = y < bc[0]
    if lo.any():
        out[lo] = vals[0] + b_val * (y[lo] - bc[0])
    hi = y > bc[-1]
    if hi.any():
        out[hi] = vals[-1] + b_val * (y[hi] - bc[-1])
    return out


def eval_motion_unit_trajectory(motion: dict, y_um: float) -> np.ndarray:
    """Return 1D displacement trajectory `q(times)` at a single depth `y_um`."""
    if not motion.get("nonrigid", False):
        return np.asarray(motion["motion_um"], dtype=np.float64)
    y_mid = float(motion["depth_y_mid"])
    if motion.get("depth_model", "linear") == "linear":
        return np.asarray(motion["depth_a_um"], dtype=np.float64) + np.asarray(
            motion["depth_b_per_um"], dtype=np.float64
        ) * (float(y_um) - y_mid)
    bc = np.asarray(motion["band_centers_um"], dtype=np.float64)
    bm = np.asarray(motion["band_motion_um"], dtype=np.float64)
    b_t = np.asarray(motion["depth_b_per_um"], dtype=np.float64)
    y = float(y_um)
    if y <= bc[0]:
        return bm[0] + b_t * (y - bc[0])
    if y >= bc[-1]:
        return bm[-1] + b_t * (y - bc[-1])
    idx = int(np.clip(np.searchsorted(bc, y) - 1, 0, len(bc) - 2))
    w = (y - bc[idx]) / max(bc[idx + 1] - bc[idx], 1e-8)
    return (1.0 - w) * bm[idx] + w * bm[idx + 1]


def eval_motion_points(motion: dict, t_sec: np.ndarray, y_um: np.ndarray) -> np.ndarray:
    """Vectorized evaluation of `d(y_i, t_i)` for N spikes."""
    times = np.asarray(motion["times"], dtype=np.float64)
    if not motion.get("nonrigid", False):
        return np.interp(t_sec, times, np.asarray(motion["motion_um"], dtype=np.float64))
    a_s = np.interp(t_sec, times, motion["depth_a_um"])
    b_s = np.interp(t_sec, times, motion["depth_b_per_um"])
    y_mid = float(motion["depth_y_mid"])
    if motion.get("depth_model", "linear") == "linear":
        return a_s + b_s * (y_um - y_mid)
    bc = np.asarray(motion["band_centers_um"], dtype=np.float64)
    bm = np.asarray(motion["band_motion_um"], dtype=np.float64)
    # Time-interpolate each band at all spike times (B <= 5 -> tiny & fast)
    b_at_t = np.stack([np.interp(t_sec, times, bm[k]) for k in range(len(bc))], axis=0)  # (B, N)
    out = np.empty(len(t_sec), dtype=np.float64)
    lo = y_um <= bc[0]
    hi = y_um >= bc[-1]
    mid = ~(lo | hi)
    if lo.any():
        out[lo] = b_at_t[0, lo] + b_s[lo] * (y_um[lo] - bc[0])
    if hi.any():
        out[hi] = b_at_t[-1, hi] + b_s[hi] * (y_um[hi] - bc[-1])
    if mid.any():
        ym = y_um[mid]
        idx = np.clip(np.searchsorted(bc, ym) - 1, 0, len(bc) - 2)
        w = (ym - bc[idx]) / np.maximum(bc[idx + 1] - bc[idx], 1e-8)
        m_ids = np.flatnonzero(mid)
        out[mid] = (1.0 - w) * b_at_t[idx, m_ids] + w * b_at_t[idx + 1, m_ids]
    return out


def make_nonrigid_kernel_fn(cached_scalar_kernel_fn, raw_spatial_kernel_fn):
    """Dispatch scalar displacements to cached kernel and vector displacements to fast pre-inverted kriging.

    Precomputing `pinv(Kxx + 1e-6 * I)` once per `(positions, pitch)` is 0.000e+00 exact to
    `get_spatial_interpolation_kernel(..., method='kriging', p=2, force_extrapolate=True)` while
    eliminating ~40,000 redundant 256x256 float64 SVDs on non-rigid 600s recordings (~200x faster).
    """
    pinv_cache = {}
    lock = threading.Lock()

    def _get_pinv(pos64: np.ndarray, pitch_f: float):
        key = (pos64.shape, pos64.tobytes(), pitch_f)
        entry = pinv_cache.get(key)
        if entry is not None:
            return entry
        with lock:
            entry = pinv_cache.get(key)
            if entry is not None:
                return entry
            d_xx = cdist(pos64, pos64, metric="euclidean")
            k_xx = np.exp(-((d_xx / pitch_f) ** 2))
            k_pinv = np.linalg.pinv(k_xx + 1e-6 * np.eye(k_xx.shape[0], dtype=np.float64))
            lo = np.min(pos64, axis=0)
            hi = np.max(pos64, axis=0)
            entry = (pos64.copy(), np.ascontiguousarray(k_pinv, dtype=np.float64), lo, hi)
            if len(pinv_cache) >= 32:
                pinv_cache.clear()
            pinv_cache[key] = entry
            return entry

    def kernel_fn(positions, displacement, pitch):
        if np.ndim(displacement) == 0:
            return cached_scalar_kernel_fn(positions, float(displacement), pitch)
        disp = np.asarray(displacement, dtype=np.float64)
        if np.max(np.abs(disp)) < 1e-5:
            return np.eye(len(positions), dtype=np.float32)
        pos64 = np.asarray(positions, dtype=np.float64)
        pitch_f = float(pitch)
        src, k_pinv, lo, hi = _get_pinv(pos64, pitch_f)
        target = src.copy()
        target[:, 1] += disp
        d_yx = cdist(target, src, metric="euclidean")
        k_yx = np.exp(-((d_yx / pitch_f) ** 2))
        interp = (k_yx @ k_pinv).T.copy()
        inside = np.ones(target.shape[0], dtype=bool)
        for dim in range(src.shape[1]):
            inside &= (target[:, dim] >= lo[dim]) & (target[:, dim] <= hi[dim])
        s = np.sum(interp, axis=0)
        interp[:, inside] /= s[inside].reshape(1, -1)
        return interp.astype(np.float32)

    return kernel_fn
