"""Fast streaming GPU residual weak-unit discovery (Stage 7.5).

Discovers neurons missed by Stages 1-7 directly from the whitened residual voltage
(after 32-channel + 1st-derivative sub-sample peeling of all existing units),
WITHOUT re-running the 406s neural detector.

Scalable & drift-proof architecture (tested on 40s and 600s drifting recordings):
1. Local-epoch seed discovery (<= 90 blocks in contiguous 30s epochs, < 1.3 GB RAM)
   so slow drift over 600s never blurs seed templates.
2. Wide 32-channel + 1st-order temporal derivative (dh/dt) peeling of existing
   units eliminates outer-channel skirts and sub-sample jitter residuals.
3. Both-polarity recording-adaptive 2D spatio-temporal matched filter.
4. Phase C1: Strict alternate-second cross-fold validation + symmetric shape-filtered
   sign-reversed decoy FDR + refractory ISI + +/-0.93ms Poisson-excess lock test on
   cached discovery blocks (< 1s). Only proven-real units advance.
5. Phase C2: Fast streaming GPU matched-filter rescan across the full recording for
   only the validated units, with smooth 60s-chunk drift template updates.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F
from numba import njit
from scipy.spatial.distance import cdist
from scipy.stats import binom
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

from vanillasort.engine._legacy import vanillasort_pipeline as core
from vanillasort.engine.signal_kernels import count_near_sorted, fast_fit_known, fast_median_axis0_3d, fast_within_unit_keep, kmeans_pp_numba
from vanillasort.engine.motion_field import eval_motion_unit_trajectory
from vanillasort.engine import unified_post as _upost

V = core.parallel.voltage
FS = V.FS
LEFT = V.LEFT
RIGHT = V.RIGHT
WIDTH = V.WIDTH
_TUKEY_47 = np.ascontiguousarray(V.tukey(WIDTH, 0.18).astype(np.float32))


def _near_mask(query: np.ndarray, ref: np.ndarray, tol: int) -> np.ndarray:
    if not len(query) or not len(ref):
        return np.zeros(len(query), dtype=bool)
    i = np.searchsorted(ref, query)
    left = np.abs(query - ref[np.clip(i - 1, 0, len(ref) - 1)])
    right = np.abs(query - ref[np.clip(i, 0, len(ref) - 1)])
    return np.minimum(left, right) <= tol


def _spatial_cos_against(
    h_local: np.ndarray,
    ch: np.ndarray,
    known_full: np.ndarray,
    known_norms: np.ndarray | None = None,
    *,
    return_best_idx: bool = False,
):
    """0.00e+00 exact sparse-channel lagged cosine against known_full (only reads ch columns -> 16-50x faster!)."""
    if not len(known_full):
        return (0.0, -1) if return_best_idx else 0.0
    h_norm = float(np.sqrt(np.sum(h_local * h_local)))
    if h_norm < 1e-6:
        return (0.0, -1) if return_best_idx else 0.0
    if known_norms is None:
        known_norms = np.sqrt(np.maximum(1e-8, np.sum(known_full * known_full, axis=(1, 2))))
    denom = h_norm * known_norms
    # h_local is identically 0 outside `ch`, so inner product only depends on known_full[:, :, ch]!
    k_sub = np.ascontiguousarray(known_full[:, :, ch])  # (U, WIDTH, K)
    u_cnt = k_sub.shape[0]
    k_flat = k_sub.reshape(u_cnt, -1)
    best = 0.0
    best_u = -1
    w_len = WIDTH
    k_len = len(ch)
    for lag in (-6, -4, -2, 0, 2, 4, 6):
        if lag >= 0:
            h1 = h_local[lag:].reshape(-1)
            dots = (k_flat[:, : (w_len - lag) * k_len] @ h1) / denom
        else:
            h1 = h_local[: w_len + lag].reshape(-1)
            dots = (k_flat[:, (-lag) * k_len :] @ h1) / denom
        idx_m = int(np.argmax(dots))
        m = float(dots[idx_m])
        if m > best:
            best = m
            best_u = idx_m
    return (best, best_u) if return_best_idx else best


def _mask_near_existing(ts_g: np.ndarray, ex_us: list[int], trains: list[np.ndarray], lo: int, hi: int, tol: int = 14) -> np.ndarray:
    """Return boolean mask keeping timestamps farther than `tol` from all nearby existing unit spikes."""
    if not len(ts_g) or not ex_us:
        return np.ones(len(ts_g), dtype=bool)
    near_any = np.zeros(len(ts_g), dtype=bool)
    q_lo, q_hi = lo - tol - 4, hi + tol + 4
    for eu in ex_us:
        tr_e = trains[eu]
        if not len(tr_e):
            continue
        ia, ib = np.searchsorted(tr_e, [q_lo, q_hi])
        if ib > ia:
            near_any |= _near_mask(ts_g, tr_e[ia:ib], tol)
    return ~near_any


def _select_stationary_epochs(n_sec: int, motion_estimates) -> list[tuple[int, int]]:
    """Select local discovery epoch(s) at the lowest-drift windows in each recording partition."""
    if n_sec <= 60:
        return [(0, n_sec)]
    ep_len = 30 if n_sec >= 90 else 20
    n_ep = 2 if n_sec <= 150 else 3
    # Build per-second drift trajectory from primary active motion group (if any)
    t_sec = np.arange(n_sec, dtype=np.float64) + 0.5
    active_d = None
    if motion_estimates:
        for item in motion_estimates:
            if item.get("active", False):
                active_d = np.interp(t_sec, np.asarray(item["times"], dtype=np.float64), np.asarray(item["motion_um"], dtype=np.float64))
                break
    epochs = []
    for p in range(n_ep):
        p_lo = int(p * n_sec // n_ep)
        p_hi = int((p + 1) * n_sec // n_ep)
        if p_hi - p_lo <= ep_len:
            epochs.append((p_lo, p_hi))
            continue
        if active_d is None:
            mid = (p_lo + p_hi) // 2
            s0 = max(p_lo, min(p_hi - ep_len, mid - ep_len // 2))
            epochs.append((s0, s0 + ep_len))
        else:
            best_s0 = p_lo
            best_span = float("inf")
            for s0 in range(p_lo, p_hi - ep_len + 1, 2):
                seg = active_d[s0 : s0 + ep_len]
                # Penalize both overall span and peak-to-peak step jumps inside the epoch
                span = float(np.ptp(seg)) + 1.5 * float(np.max(np.abs(np.diff(seg))))
                if span < best_span:
                    best_span = span
                    best_s0 = s0
            epochs.append((best_s0, best_s0 + ep_len))
    return epochs


@njit(cache=True, nogil=True)
def _extract_snippets(blk: np.ndarray, ts: np.ndarray, ch: np.ndarray) -> np.ndarray:
    n = len(ts)
    k = len(ch)
    out = np.empty((n, WIDTH, k), dtype=np.float32)
    for i in range(n):
        t0 = ts[i] - LEFT
        for w in range(WIDTH):
            for j in range(k):
                out[i, w, j] = blk[t0 + w, ch[j]]
    return out


@njit(cache=True, nogil=True)
def _peel_derivative_and_skirt(
    blk: np.ndarray,
    t: np.ndarray,
    u: np.ndarray,
    amp: np.ndarray,
    lag: np.ndarray,
    dh: np.ndarray,
    dh_pow: np.ndarray,
    ch16: np.ndarray,
    skirt_h: np.ndarray,
    skirt_ch: np.ndarray,
    skirt_has: np.ndarray,
):
    n_len = len(blk)
    k16 = ch16.shape[1]
    k_sk = skirt_ch.shape[1]
    for i in range(len(t)):
        a = amp[i]
        if a <= 0.0:
            continue
        unit = u[i]
        tick = t[i] + lag[i]
        if tick < LEFT + 2 or tick + RIGHT + 2 > n_len:
            continue
        t0 = tick - LEFT
        if skirt_has[unit]:
            for w in range(WIDTH):
                for j in range(k_sk):
                    c = skirt_ch[unit, j]
                    if c >= 0:
                        blk[t0 + w, c] -= a * skirt_h[unit, w, j]
        dp = dh_pow[unit]
        if dp > 1.0:
            dot = 0.0
            for w in range(WIDTH):
                for j in range(k16):
                    dot += blk[t0 + w, ch16[unit, j]] * dh[unit, w, j]
            beta = dot / dp
            lim = 0.65 * a
            if beta > lim:
                beta = lim
            elif beta < -lim:
                beta = -lim
            if abs(beta) > 0.02:
                for w in range(WIDTH):
                    for j in range(k16):
                        blk[t0 + w, ch16[unit, j]] -= beta * dh[unit, w, j]


@njit(cache=True, nogil=True)
def _event_shape_cosine(blk: np.ndarray, ts: np.ndarray, ch: np.ndarray, h: np.ndarray, sign: float) -> np.ndarray:
    """Symmetric per-event de-noised cosine shape score on top active channels (up to 6)."""
    n = len(ts)
    k = len(ch)
    out = np.empty(n, dtype=np.float32)
    ch_e = np.empty(k, dtype=np.float32)
    for j in range(k):
        ej = 0.0
        for w in range(WIDTH):
            ej += h[w, j] * h[w, j]
        ch_e[j] = ej
    # Select up to top 6 active channels by energy
    order = np.argsort(-ch_e)
    use_idx = np.empty(min(6, k), dtype=np.int32)
    active_k = 0
    h2 = 0.0
    for idx_j in range(min(6, k)):
        j = order[idx_j]
        if ch_e[j] > 1e-6:
            use_idx[active_k] = j
            active_k += 1
            h2 += ch_e[j]
    if h2 < 1e-8 or active_k == 0:
        out[:] = 0.0
        return out
    noise_floor = 0.85 * WIDTH * active_k
    for i in range(n):
        t0 = ts[i] - LEFT
        x2 = 0.0
        cross = 0.0
        for idx_j in range(active_k):
            j = use_idx[idx_j]
            col = ch[j]
            for w in range(WIDTH):
                xv = blk[t0 + w, col]
                hw = sign * h[w, j]
                x2 += xv * xv
                cross += xv * hw
        denom = np.sqrt(max(h2 * max(x2 - noise_floor, 0.20 * h2), 1e-8))
        out[i] = cross / denom
    return out


@njit(cache=True, nogil=True)
def _find_1d_peaks_signed(
    col: np.ndarray,
    sign: float,
    thr: float,
    max_val: float,
    min_dist: int,
    lo_valid: int,
    hi_valid: int,
):
    n = len(col)
    pos_t = np.empty(n // max(1, min_dist) + 4, dtype=np.int64)
    pos_s = np.empty(len(pos_t), dtype=np.float32)
    n_pos = 0
    last_p = -min_dist - 1
    for i in range(max(3, lo_valid), min(n - 3, hi_valid)):
        v = sign * col[i]
        if v >= thr and v <= max_val:
            if (
                v >= sign * col[i - 1] and v >= sign * col[i + 1]
                and v >= sign * col[i - 2] and v >= sign * col[i + 2]
                and v >= sign * col[i - 3] and v >= sign * col[i + 3]
            ):
                if i - last_p >= min_dist:
                    pos_t[n_pos] = i
                    pos_s[n_pos] = v
                    n_pos += 1
                    last_p = i
                elif n_pos > 0 and v > pos_s[n_pos - 1]:
                    pos_t[n_pos - 1] = i
                    pos_s[n_pos - 1] = v
                    last_p = i
    return pos_t[:n_pos], pos_s[:n_pos]


def _canonical_temporal_kernel(banks: np.ndarray, reps: np.ndarray) -> np.ndarray:
    mid = banks[len(banks) // 2]
    mid_rep = reps[len(reps) // 2]
    waves = []
    for u in range(len(mid)):
        if mid_rep[u] < 0.70:
            continue
        ch_e = (mid[u] * mid[u]).sum(axis=0)
        best_c = int(np.argmax(ch_e))
        if ch_e[best_c] < 1.0:
            continue
        w = mid[u, :, best_c].astype(np.float64)
        if abs(w.max()) > abs(w.min()):
            w = -w
        w /= max(1e-8, np.linalg.norm(w))
        waves.append(w)
    if not waves:
        t = np.arange(WIDTH, dtype=np.float32) - LEFT
        k = -np.exp(-0.5 * (t / 3.0) ** 2) + 0.35 * np.exp(-0.5 * ((t - 8.0) / 5.0) ** 2)
        k -= k.mean()
        return (k / max(1e-8, np.linalg.norm(k))).astype(np.float32)
    mat = np.stack(waves, axis=0)
    k = np.median(mat, axis=0)
    k -= k.mean()
    return (k / max(1e-8, np.linalg.norm(k))).astype(np.float32)


def _build_gpu_kernel(h_templates: np.ndarray, ch_indices: np.ndarray, n_c: int, dev: torch.device) -> torch.Tensor:
    m, width, _ = h_templates.shape
    kern = np.zeros((m, n_c, width), dtype=np.float32)
    for i in range(m):
        kern[i, ch_indices[i], :] = h_templates[i].T
    return torch.from_numpy(kern).to(dev)


@njit(cache=True, nogil=True)
def _build_ch_busy_mask(
    n_len: int,
    n_ch: int,
    lo: int,
    all_t: np.ndarray,
    all_u: np.ndarray,
    a: int,
    b: int,
    u_ch_flat: np.ndarray,
    u_ch_off: np.ndarray,
    tol: int = 14,
) -> np.ndarray:
    """Bit-exact per-block O(1) lookup mask for spikes within `tol` of footprint-active existing units."""
    busy = np.zeros((n_len, n_ch), dtype=np.uint8)
    for idx in range(a, b):
        t_rel = int(all_t[idx] - lo)
        t0 = t_rel - tol
        if t0 < 0:
            t0 = 0
        t1 = t_rel + tol + 1
        if t1 > n_len:
            t1 = n_len
        if t0 >= t1:
            continue
        u = all_u[idx]
        c0 = u_ch_off[u]
        c1 = u_ch_off[u + 1]
        for ci in range(c0, c1):
            c = u_ch_flat[ci]
            for tt in range(t0, t1):
                busy[tt, c] = 1
    return busy


@njit(cache=True, nogil=True)
def _nms_1d_sparse(ts: np.ndarray, vals: np.ndarray, min_dist: int):
    """Exact greedy 1D NMS on ascending-time sparse 7-tap peaks (matches _find_1d_peaks_signed)."""
    n = len(ts)
    out_t = np.empty(n, dtype=np.int64)
    out_v = np.empty(n, dtype=np.float32)
    n_out = 0
    last_p = -min_dist - 1
    for k in range(n):
        t = ts[k]
        v = vals[k]
        if t - last_p >= min_dist:
            out_t[n_out] = t
            out_v[n_out] = v
            n_out += 1
            last_p = t
        elif n_out > 0 and v > out_v[n_out - 1]:
            out_t[n_out - 1] = t
            out_v[n_out - 1] = v
            last_p = t
    return out_t[:n_out], out_v[:n_out]


def _gpu_matched_scan_sparse_peaks(
    res_blk: np.ndarray,
    k_t: torch.Tensor,
    en_g: torch.Tensor,
    z_thr_g: torch.Tensor,
    min_amp_frac: float,
    max_amp_frac: float,
    min_snr_ratio: float,
    lo_v: int,
    hi_v: int,
    dev: torch.device,
    *,
    both_signs: bool = True,
):
    """GPU matched-filter conv1d + 7-tap local-max sparse peak extraction (1000x less PCIe traffic)."""
    with torch.no_grad():
        x_t = torch.from_numpy(res_blk).to(dev).T.unsqueeze(0)
        x_pad = F.pad(x_t, (LEFT, RIGHT - 1))
        out = F.conv1d(x_pad, k_t)[0]  # (M, L)
        sub = out[:, ::11].contiguous()
        m_sub = sub.shape[1]
        ordered = sub.sort(dim=1).values
        med = ordered[:, m_sub // 2] if (m_sub & 1) else 0.5 * (ordered[:, m_sub // 2 - 1] + ordered[:, m_sub // 2])
        dev_abs = (sub - med[:, None]).abs().sort(dim=1).values
        mad_v = dev_abs[:, m_sub // 2] if (m_sub & 1) else 0.5 * (dev_abs[:, m_sub // 2 - 1] + dev_abs[:, m_sub // 2])
        sigma_g = (mad_v * 1.4826).clamp_min(0.01)

        valid_seed = (en_g / sigma_g) >= min_snr_ratio
        # Self-scaling Gaussian amplitude floor (1 - 3.5*sigma/||h||^2): prevents strong templates
        # from matching tiny 0.24x neighbor ripples while keeping weak SNR 3-4 units untouched.
        amp_lo_g = torch.clamp(1.0 - 3.5 * sigma_g / torch.clamp(en_g, min=1e-6), min=min_amp_frac, max=0.55)
        base_thr = torch.maximum(z_thr_g * sigma_g, amp_lo_g * en_g)
        max_val = max_amp_frac * en_g
        lo_c = max(3, int(lo_v))
        hi_c = min(int(out.shape[1]) - 3, int(hi_v))

        def _extract_sign(arr):
            mx = F.max_pool1d(arr.unsqueeze(0), kernel_size=7, stride=1, padding=3)[0]
            mask = valid_seed[:, None] & (arr >= base_thr[:, None]) & (arr <= max_val[:, None]) & (arr == mx)
            mask[:, :lo_c] = False
            mask[:, hi_c:] = False
            nz = torch.nonzero(mask, as_tuple=False)
            if not len(nz):
                return (
                    np.empty(0, dtype=np.int32),
                    np.empty(0, dtype=np.int64),
                    np.empty(0, dtype=np.float32),
                )
            vals = arr[nz[:, 0], nz[:, 1]]
            return (
                nz[:, 0].to(torch.int32).cpu().numpy(),
                nz[:, 1].to(torch.int64).cpu().numpy(),
                vals.cpu().numpy(),
            )

        pos_i, pos_t, pos_v = _extract_sign(out)
        if both_signs:
            neg_i, neg_t, neg_v = _extract_sign(-out)
        else:
            neg_i = np.empty(0, dtype=np.int32)
            neg_t = np.empty(0, dtype=np.int64)
            neg_v = np.empty(0, dtype=np.float32)
        sigma = sigma_g.cpu().numpy().astype(np.float32)
    return sigma, pos_i, pos_t, pos_v, neg_i, neg_t, neg_v


def _gpu_matched_scan_with_kt(
    res_blk: np.ndarray,
    k_t: torch.Tensor,
    dev: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    with torch.no_grad():
        x_t = torch.from_numpy(res_blk).to(dev).T.unsqueeze(0)
        x_pad = F.pad(x_t, (LEFT, RIGHT - 1))
        out = F.conv1d(x_pad, k_t)[0]  # (M, L)
        sub = out[:, ::11].contiguous()
        m_sub = sub.shape[1]
        ordered = sub.sort(dim=1).values
        med = ordered[:, m_sub // 2] if (m_sub & 1) else 0.5 * (ordered[:, m_sub // 2 - 1] + ordered[:, m_sub // 2])
        dev_abs = (sub - med[:, None]).abs().sort(dim=1).values
        mad_v = dev_abs[:, m_sub // 2] if (m_sub & 1) else 0.5 * (dev_abs[:, m_sub // 2 - 1] + dev_abs[:, m_sub // 2])
        sigma = (mad_v * 1.4826).clamp_min(0.01).cpu().numpy().astype(np.float32)
        scores = out.T.contiguous().cpu().numpy()
    return scores, sigma


def _gpu_matched_scan_block(
    res_blk: np.ndarray,
    h_templates: np.ndarray,
    ch_indices: np.ndarray,
    device: str = "cuda",
) -> tuple[np.ndarray, np.ndarray]:
    dev = torch.device(device if (device != "cpu" and torch.cuda.is_available()) else "cpu")
    k_t = _build_gpu_kernel(h_templates, ch_indices, res_blk.shape[1], dev)
    return _gpu_matched_scan_with_kt(res_blk, k_t, dev)


def _is_locked_to_existing(
    ts_c: np.ndarray,
    trains: list[np.ndarray],
    check_units: np.ndarray,
    span_samples: int,
    tol: int = 28,
) -> tuple[bool, float]:
    if not len(ts_c) or not len(check_units):
        return False, 0.0
    if len(ts_c) > 1 and np.any(ts_c[1:] < ts_c[:-1]):
        ts_c = np.sort(ts_c)
    ts_c = np.ascontiguousarray(ts_c, dtype=np.int64)
    max_frac = 0.0
    n_c = len(ts_c)
    t_lo, t_hi = int(ts_c[0]) - tol, int(ts_c[-1]) + tol
    p_bonf = 1e-5 / max(1, len(check_units))
    for u in check_units:
        tr = trains[u]
        if not len(tr):
            continue
        # Restrict existing train to the same temporal span for exact background rate
        i0, i1 = np.searchsorted(tr, [t_lo, t_hi])
        tr_sub = tr[i0:i1]
        if not len(tr_sub):
            continue
        obs = int(count_near_sorted(ts_c, tr_sub, tol))
        frac = obs / n_c
        if frac > max_frac:
            max_frac = frac
        bg = min(0.95, (2 * tol + 1) * len(tr_sub) / max(1, span_samples))
        excess = frac - bg
        if obs >= 10 and excess >= 0.08:
            if binom.sf(obs - 1, n_c, max(1e-6, bg)) < p_bonf:
                return True, max_frac
        if frac > 0.24:
            return True, max_frac
    return False, max_frac


def _tmpl_from_snips(arr: np.ndarray) -> np.ndarray:
    if len(arr) > 220:
        idx = np.linspace(0, len(arr) - 1, 220, dtype=int)
        arr = arr[idx]
    h = fast_median_axis0_3d(np.ascontiguousarray(arr, dtype=np.float32)).astype(np.float64)
    h -= h.mean(axis=0, keepdims=True)
    _, vec = np.linalg.eigh(h.T @ h)
    r = min(3, vec.shape[1])
    v_r = vec[:, -r:]
    h32 = ((h @ v_r) @ v_r.T).astype(np.float32)
    pwr = (h32 * h32).sum(axis=0)
    h32[:, pwr < 0.012 * max(float(pwr.max()), 1e-8)] = 0.0
    return h32


def discover_residual_units(
    white: np.ndarray,
    rec,
    sorting,
    *,
    workers: int = 16,
    device: str = "cuda",
    seed_z: float = 3.4,
    min_cross_repeat: float = 0.76,
    max_decoy_fdr: float = 0.06,
    min_shape: float = 0.46,
    max_existing_cos: float = 0.86,
    ar_rho_mult: float = 0.80,
    motion_estimates=None,
    verbose: bool = False,
):
    """Discover and validate missed units directly on cleanly peeled whitened residual."""
    import spikeinterface as si

    t_start = perf_counter()
    n_samples, n_ch = white.shape
    n_sec = (n_samples + FS - 1) // FS
    if n_samples < 4 * FS or not len(sorting.unit_ids):
        return sorting, dict(added_units=0, added_spikes=0, seconds=0.0)

    # Exact zero-extra-RAM inline AR(1) residual innovation:
    # When `white` is pure spatial ZCA, compute exact AR(1) templates & blocks on the fly
    # (0 bytes extra recording RAM, bit-exact to full-array AR(1)) so distant low-freq neuron
    # tails cannot form asymmetric multi-unit background clusters while keeping weak-neuron SNR high.
    rho_res = 0.0
    inv_mad_res = None
    if ar_rho_mult > 0.0 and n_samples > 1000:
        ii_r = np.linspace(1, n_samples - 1, min(85000, n_samples - 1), dtype=np.int64)
        a_r = np.asarray(white[ii_r], dtype=np.float64)
        b_r = np.asarray(white[ii_r - 1], dtype=np.float64)
        a_c, b_c = np.clip(a_r, -2.5, 2.5), np.clip(b_r, -2.5, 2.5)
        rho_raw = float(
            np.clip(
                np.median(np.sum(a_c * b_c, axis=0) / np.maximum(1e-10, np.sum(b_c * b_c, axis=0))),
                0.0,
                0.95,
            )
        )
        if rho_raw > 0.20:
            rho_res = float(np.clip(ar_rho_mult * rho_raw, 0.0, 0.90))
            innov_r = a_r - rho_res * b_r
            med_r = np.median(innov_r, axis=0)
            mad_r = np.maximum(1.4826 * np.median(np.abs(innov_r - med_r), axis=0), 1e-4)
            inv_mad_res = (1.0 / mad_r).astype(np.float32)

    def _load_block(lo: int, hi: int) -> np.ndarray:
        if rho_res <= 0.0:
            return np.array(white[lo:hi], dtype=np.float32, copy=True)
        if lo > 0:
            raw = np.asarray(white[lo - 1 : hi], dtype=np.float32)
            return np.ascontiguousarray((raw[1:] - np.float32(rho_res) * raw[:-1]) * inv_mad_res[None, :])
        raw = np.asarray(white[0:hi], dtype=np.float32)
        out = np.empty_like(raw)
        out[0] = raw[0] * inv_mad_res
        if len(raw) > 1:
            out[1:] = (raw[1:] - np.float32(rho_res) * raw[:-1]) * inv_mad_res[None, :]
        return out

    def _extract_ar1_snips(ts_sub: np.ndarray, ch_idx: np.ndarray) -> np.ndarray:
        if rho_res <= 0.0:
            return _extract_snippets(white, ts_sub, ch_idx)
        idx = ts_sub[:, None] + np.arange(-LEFT - 1, RIGHT, dtype=np.int64)[None, :]
        raw = np.asarray(white[idx[:, :, None], ch_idx[None, None, :]], dtype=np.float32)
        sc = inv_mad_res[ch_idx]
        return np.ascontiguousarray((raw[:, 1:, :] - np.float32(rho_res) * raw[:, :-1, :]) * sc[None, None, :])

    if motion_estimates is None:
        motion_estimates = _upost.current_motion()

    coords = np.asarray(rec.get_channel_locations(), dtype=np.float64)
    dist = cdist(coords, coords)
    groups = V.spatial_groups(rec)
    dev = torch.device(device if (device != "cpu" and torch.cuda.is_available()) else "cpu")

    # 1. Existing unit template grid (exact AR(1)-on-the-fly when rho_res > 0, zero extra recording RAM!)
    ar1_spec = (rho_res, inv_mad_res) if rho_res > 0.0 else None
    with threadpool_limits(1), ThreadPoolExecutor(workers) as pool:
        grid = _upost.motion_voltage_grid(
            white, rec, sorting, pool, workers, motion_estimates=motion_estimates, ar1=ar1_spec
        )
    trains, centers, channels, banks, reps = grid
    v = sorting.to_spike_vector()
    all_t = np.ascontiguousarray(v["sample_index"])
    all_u = np.ascontiguousarray(v["unit_index"])
    n_ex = len(trains)

    mid_b = banks[len(banks) // 2]
    ex_main = np.zeros(n_ex, dtype=np.int32)
    ex_norm = np.zeros(n_ex, dtype=np.float32)
    for u in range(n_ex):
        ch_e = (mid_b[u] * mid_b[u]).sum(axis=0)
        ex_main[u] = int(channels[u, int(np.argmax(ch_e))])
        ex_norm[u] = float(np.sqrt(ch_e.sum()))

    # Outer-channel skirt templates for strong units (||h|| >= 10), including any zeroed-out channels inside channels[u]
    bank_ch_e = np.max(np.sum(banks * banks, axis=2), axis=0)  # (n_ex, k_ch)
    k_sk = min(16, max(0, n_ch - 1))
    skirt_ch = np.full((n_ex, max(1, k_sk)), -1, dtype=np.int32)
    skirt_h = np.zeros((n_ex, WIDTH, max(1, k_sk)), dtype=np.float32)
    skirt_has = np.zeros(n_ex, dtype=np.bool_)
    if k_sk > 0:
        def _build_skirt(u):
            if ex_norm[u] < 10.0 or len(trains[u]) < 24:
                return None
            mc = ex_main[u]
            same_g = np.flatnonzero(groups == groups[mc])
            in_set = {int(channels[u, j]) for j in range(channels.shape[1]) if bank_ch_e[u, j] > 0.0}
            outer = np.array([c for c in same_g if int(c) not in in_set], dtype=np.int32)
            if not len(outer):
                return None
            outer = outer[np.argsort(dist[mc, outer])[:k_sk]]
            tu = trains[u]
            tu = tu[(tu >= LEFT + 4) & (tu < n_samples - RIGHT - 4)]
            if len(tu) < 24:
                return None
            samp = tu[np.linspace(0, len(tu) - 1, min(160, len(tu)), dtype=int)]
            sn = _extract_ar1_snips(samp, outer)
            hs = fast_median_axis0_3d(sn)
            hs -= hs.mean(axis=0, keepdims=True)
            hs *= _TUKEY_47[:, None]
            pwr = (hs * hs).sum(axis=0)
            hs[:, pwr < 0.4] = 0.0
            if not (pwr >= 0.4).any():
                return None
            return u, outer, hs

        with ThreadPoolExecutor(workers) as pool:
            for res_sk in pool.map(_build_skirt, range(n_ex)):
                if res_sk is not None:
                    u, outer, hs = res_sk
                    skirt_ch[u, : len(outer)] = outer
                    skirt_h[u, :, : len(outer)] = hs
                    skirt_has[u] = True

    # 2. Recording-adaptive 2D spatio-temporal matched filter
    t_kern = _canonical_temporal_kernel(banks, reps)
    mask_bank_e = bank_ch_e
    skirt_ch_e = np.sum(skirt_h * skirt_h, axis=1)  # (n_ex, k_sk)
    pitch = float(np.median(np.min(np.where(dist > 0, dist, np.inf), axis=1)))
    spatial_W = np.zeros((n_ch, n_ch), dtype=np.float32)
    local8 = np.zeros((n_ch, min(8, n_ch)), dtype=np.int32)
    k_c2 = min(20, min(np.count_nonzero(groups == g) for g in np.unique(groups)))
    local_c2 = np.zeros((n_ch, k_c2), dtype=np.int32)
    for c in range(n_ch):
        same_g = np.flatnonzero(groups == groups[c])
        ord_g = same_g[np.argsort(dist[c, same_g], kind="stable")]
        local8[c] = ord_g[: min(8, len(ord_g))]
        local_c2[c] = ord_g[:k_c2]
        nbrs = ord_g[: min(5, len(ord_g))]
        w = np.exp(-0.5 * (dist[c, nbrs] / max(pitch, 10.0)) ** 2).astype(np.float32)
        w /= np.sqrt(np.sum(w * w))
        spatial_W[nbrs, c] = w

    # Map each existing unit to channels with observable template footprint
    # (max across knots of ||h_{u,c}||^2 >= 4.0, i.e., >= 2 sigma, plus peak channel and outer skirt >= 4.0).
    # Pre-flattened CSR array lets `_build_ch_busy_mask` produce an O(1) exact mask in <0.05 ms/block!
    u_mask_lists = []
    for u in range(n_ex):
        seen_c = {int(ex_main[u])}
        for j in range(channels.shape[1]):
            if mask_bank_e[u, j] >= 4.0:
                seen_c.add(int(channels[u, j]))
        if skirt_has[u]:
            for j in range(skirt_ch.shape[1]):
                if skirt_ch[u, j] >= 0 and skirt_ch_e[u, j] >= 4.0:
                    seen_c.add(int(skirt_ch[u, j]))
        u_mask_lists.append(sorted(seen_c))
    u_ch_off = np.zeros(n_ex + 1, dtype=np.int32)
    for u, clist in enumerate(u_mask_lists):
        u_ch_off[u + 1] = u_ch_off[u] + len(clist)
    u_ch_flat = np.array([c for clist in u_mask_lists for c in clist], dtype=np.int32)

    all_starts = np.arange(0, n_samples, FS, dtype=np.int64)
    epochs = _select_stationary_epochs(len(all_starts), motion_estimates)

    # Precompute 1st-order temporal derivative per grid knot (saves 600x recompute on 600s!)
    dh_banks = np.zeros_like(banks)
    dh_banks[:, :, 1:-1, :] = 0.5 * (banks[:, :, 2:, :] - banks[:, :, :-2, :])

    def _peel_block_clean(b0: int, with_deriv: bool = True):
        b1 = min(b0 + FS, len(white))
        lo = max(0, b0 - 2 * WIDTH)
        hi = min(len(white), b1 + 2 * WIDTH)
        c = (b0 + b1) // 2
        left = int(np.clip(np.searchsorted(centers, c) - 1, 0, len(centers) - 1))
        right = min(left + 1, len(centers) - 1)
        ratio = np.clip((c - centers[left]) / max(1, centers[right] - centers[left]), 0, 1)
        h = np.ascontiguousarray((1 - ratio) * banks[left] + ratio * banks[right], dtype=np.float32)
        rep = np.asarray((1 - ratio) * reps[left] + ratio * reps[right], np.float32)
        power = np.maximum((h * h).sum(axis=(1, 2)), 1e-4)
        a, b = np.searchsorted(all_t, [lo, hi])
        tt, uu = all_t[a:b] - lo, all_u[a:b]
        blk = _load_block(lo, hi)
        amp, lag = fast_fit_known(blk, h, channels, power, rep, tt, uu, np.argsort(-power[uu], kind="stable"))
        if with_deriv:
            dh = np.ascontiguousarray((1 - ratio) * dh_banks[left] + ratio * dh_banks[right], dtype=np.float32)
            dh_pow = (dh * dh).sum(axis=(1, 2)).astype(np.float32)
            _peel_derivative_and_skirt(blk, tt, uu, amp, lag, dh, dh_pow, channels, skirt_h, skirt_ch, skirt_has)
        return b0, b1, lo, hi, blk

    def peel_batch(starts_sub, with_deriv: bool = True):
        with ThreadPoolExecutor(workers) as pool:
            return list(pool.map(lambda s: _peel_block_clean(int(s), with_deriv), starts_sub))

    tk_gpu = torch.from_numpy(t_kern).view(1, 1, WIDTH).to(dev)
    sw_gpu = torch.from_numpy(spatial_W).to(dev)
    local8_g = torch.from_numpy(local8).long().to(dev)

    # 3. Discover & validate seeds PER LOCAL EPOCH (drift-free!)
    t_phase_a = perf_counter()
    phase_b_s = 0.0
    phase_c1_s = 0.0
    validated_units = []  # list of validated dicts from Phase C1
    z_grid = (3.8, 4.1, 4.4, 4.8, 5.2, 5.6)

    full_is_single_epoch = len(epochs) == 1 and epochs[0] == (0, len(all_starts))

    for ep_idx, (ep_lo, ep_hi) in enumerate(epochs):
        ep_starts = all_starts[ep_lo:ep_hi]
        ep_sec = len(ep_starts)
        ep_span = int(ep_sec * FS)
        ep_center = int(ep_starts[ep_sec // 2])
        ep_blocks = {}  # keep this epoch's peeled blocks in RAM for instant Phase C1!

        # Build local-epoch existing templates (matched to this epoch's exact drift state!)
        ep_knot = int(np.clip(np.argmin(np.abs(centers - ep_center)), 0, len(centers) - 1))
        ep_b = banks[ep_knot]
        ep_known_full = np.zeros((n_ex, WIDTH, n_ch), dtype=np.float32)
        for u in range(n_ex):
            ep_known_full[u, :, channels[u]] = ep_b[u].T
            if skirt_has[u]:
                valid_sk = skirt_ch[u] >= 0
                ep_known_full[u, :, skirt_ch[u, valid_sk]] = skirt_h[u, :, valid_sk]
        ep_known_norms = np.sqrt(np.maximum(1e-8, np.sum(ep_known_full * ep_known_full, axis=(1, 2))))

        per_ch_t = [[[] for _ in range(n_ch)], [[] for _ in range(n_ch)]]
        per_ch_snips = [[[] for _ in range(n_ch)], [[] for _ in range(n_ch)]]

        t_a0 = perf_counter()
        ep_chunks = [ep_starts[c0 : c0 + 12] for c0 in range(0, len(ep_starts), 12)]
        with ThreadPoolExecutor(workers) as a_pool:
            next_futs = [a_pool.submit(_peel_block_clean, int(s), True) for s in ep_chunks[0]] if ep_chunks else []
            for ch_idx, _ in enumerate(ep_chunks):
                cur_futs = next_futs
                if ch_idx + 1 < len(ep_chunks):
                    next_futs = [a_pool.submit(_peel_block_clean, int(s), True) for s in ep_chunks[ch_idx + 1]]
                else:
                    next_futs = []
                for fut in cur_futs:
                    b0, b1, lo, hi, blk = fut.result()
                    ep_blocks[int(b0)] = (b0, b1, lo, hi, blk)
                    ia_b, ib_b = np.searchsorted(all_t, [lo - 18, hi + 18])
                    busy = _build_ch_busy_mask(
                        len(blk), n_ch, lo, all_t, all_u, int(ia_b), int(ib_b), u_ch_flat, u_ch_off, 14
                    )
                    with torch.no_grad():
                        x_t = torch.from_numpy(blk).to(dev).T.unsqueeze(0)
                        x_pad = F.pad(x_t, (LEFT, RIGHT - 1))
                        t_resp = F.conv1d(x_pad.transpose(0, 1), tk_gpu)[:, 0, :].T
                        st_resp = t_resp @ sw_gpu
                        sub = st_resp[::11]
                        med = sub.median(dim=0).values
                        mad_v = (sub - med).abs().median(dim=0).values * 1.4826
                        z_map = (st_resp - med) / torch.clamp(mad_v, min=0.1)
                        i0 = max(b0 - lo, LEFT + 4)
                        i1 = min(b1 - lo, len(blk) - RIGHT - 4)
                        for pol_idx, sign in ((0, 1.0), (1, -1.0)):
                            zm = z_map if sign > 0 else -z_map
                            t_max = F.max_pool1d(zm.T.unsqueeze(0), kernel_size=15, stride=1, padding=7)[0].T
                            thr_p = seed_z if pol_idx == 0 else max(4.2, seed_z + 0.5)
                            valid_mask = (zm >= thr_p) & (zm == t_max)
                            valid_mask[:i0] = False
                            valid_mask[i1:] = False
                            nz_g = torch.nonzero(valid_mask, as_tuple=False)
                            if not len(nz_g):
                                continue
                            pt_g, pc_g = nz_g[:, 0], nz_g[:, 1]
                            nbr_vals = zm[pt_g[:, None], local8_g[pc_g]]
                            is_sp_max = zm[pt_g, pc_g] >= nbr_vals.max(dim=1).values - 1e-6
                            pt = pt_g[is_sp_max].cpu().numpy()
                            pc = pc_g[is_sp_max].cpu().numpy()
                            if not len(pt):
                                continue
                            keep_b = busy[pt, pc] == 0
                            if not keep_b.any():
                                continue
                            pt, pc = pt[keep_b], pc[keep_b]
                            order_c = np.argsort(pc, kind="stable")
                            pt, pc = pt[order_c], pc[order_c]
                            uniq_c, idx_start, counts = np.unique(pc, return_index=True, return_counts=True)
                            for c_id, st_i, cnt in zip(uniq_c, idx_start, counts):
                                ts_loc = pt[st_i : st_i + cnt].astype(np.int64)
                                ts_g = ts_loc + lo
                                ch8 = local8[c_id]
                                per_ch_t[pol_idx][c_id].append(ts_g)
                                per_ch_snips[pol_idx][c_id].append(_extract_snippets(blk, ts_loc, ch8))
        # Phase B on this epoch
        t_b0 = perf_counter()
        min_seed_total = max(30, int(0.9 * ep_sec))
        min_seed_half = max(12, int(0.35 * ep_sec))
        ep_candidates = []

        def propose_ep(args):
            pol_idx, c_id = args
            if not per_ch_t[pol_idx][c_id]:
                return []
            ts = np.concatenate(per_ch_t[pol_idx][c_id])
            snips = np.concatenate(per_ch_snips[pol_idx][c_id], axis=0)
            if len(ts) < min_seed_total:
                return []
            feat = snips[:, LEFT - 8 : LEFT + 16 : 2, : min(4, snips.shape[2])].reshape(len(ts), -1).astype(np.float64)
            feat -= np.median(feat, axis=0, keepdims=True)
            _, eigvecs = np.linalg.eigh(feat.T @ feat)
            pcs = np.ascontiguousarray(feat @ eigvecs[:, -min(6, feat.shape[1]) :], np.float64)

            masks = []
            if len(ts) >= 2 * min_seed_total:
                km2 = kmeans_pp_numba(pcs, 2, 3, 1021)
                masks.extend((2, km2 == k) for k in range(2))
            if len(ts) >= 3 * min_seed_total:
                km3 = kmeans_pp_numba(pcs, 3, 3, 1021)
                masks.extend((3, km3 == k) for k in range(3))
            masks.append((1, np.ones(len(ts), dtype=bool)))

            ch8 = local8[c_id]
            out_s = []
            nearby_ex = np.flatnonzero(dist[c_id, ex_main] <= 220.0)
            for k_split, m in masks:
                t_sub = ts[m]
                s_sub = snips[m]
                if len(t_sub) < min_seed_total:
                    continue
                folds = (t_sub // FS) % 2
                ev_m = folds == 0
                od_m = folds == 1
                if ev_m.sum() < min_seed_half or od_m.sum() < min_seed_half:
                    continue
                h0 = _tmpl_from_snips(s_sub[ev_m])
                h1 = _tmpl_from_snips(s_sub[od_m])
                n0, n1 = float(np.linalg.norm(h0)), float(np.linalg.norm(h1))
                if n0 < 3.0 or n1 < 3.0:
                    continue
                rep = float(np.sum(h0 * h1) / (n0 * n1))
                if rep < min_cross_repeat:
                    continue
                h_avg = 0.5 * (h0 + h1)
                ch_norms = np.sort(np.linalg.norm(h_avg, axis=0))
                if len(ch_norms) >= 2 and ch_norms[-2] < 0.20 * ch_norms[-1]:
                    continue
                locked_seed, _ = _is_locked_to_existing(t_sub, trains, nearby_ex, ep_span, tol=28)
                if locked_seed:
                    continue
                ex_cos, best_ex_u = _spatial_cos_against(
                    h_avg, ch8, ep_known_full, ep_known_norms, return_best_idx=True
                )
                h_avg_norm = float(np.linalg.norm(h_avg))
                if ex_cos > 0.94:
                    continue
                if ex_cos > max_existing_cos and best_ex_u >= 0:
                    # Only reject as duplicate if amplitude also matches the existing unit (protects probe-tip neighbors)
                    amp_diff = abs(float(np.log(max(h_avg_norm, 1e-6) / max(float(ep_known_norms[best_ex_u]), 1e-6))))
                    if amp_diff < 0.45:
                        continue
                out_s.append(
                    dict(
                        main=int(c_id), pol=pol_idx, ch=ch8, h0=h0, h1=h1, h=h_avg,
                        norm=h_avg_norm, repeat=rep, existing_cos=ex_cos,
                        n_seed=int(len(t_sub)), k_split=k_split, epoch_center=ep_center,
                    )
                )
            return out_s

        jobs = [(p, c) for p in (0, 1) for c in range(n_ch)]
        with threadpool_limits(1), ThreadPoolExecutor(workers) as pool:
            for rl in pool.map(propose_ep, jobs):
                ep_candidates.extend(rl)

        ep_candidates.sort(key=lambda s: -(s["repeat"] * s["norm"] * (1.05 if s["k_split"] > 1 else 1.0)))
        max_seeds = max(128, n_ch)
        dedup_seeds = []
        dedup_full_buf = np.zeros((max_seeds, WIDTH, n_ch), dtype=np.float32)
        dedup_norms_buf = np.empty(max_seeds, dtype=np.float32)
        n_dedup = 0
        for s in ep_candidates:
            if n_dedup and _spatial_cos_against(s["h"], s["ch"], dedup_full_buf[:n_dedup], dedup_norms_buf[:n_dedup]) > 0.88:
                continue
            dedup_seeds.append(s)
            dedup_full_buf[n_dedup, :, s["ch"]] = s["h"].T
            dedup_norms_buf[n_dedup] = max(float(s["norm"]), 1e-4)
            n_dedup += 1
            if n_dedup >= max_seeds:
                break
        phase_b_s += perf_counter() - t_b0

        # Phase C1: Fast GPU cross-fold validation on THIS epoch's cached blocks (< 0.8s!)
        t_c10 = perf_counter()
        if dedup_seeds:
            m_cand = len(dedup_seeds)
            h0_arr = np.stack([s["h0"] for s in dedup_seeds], axis=0)
            h1_arr = np.stack([s["h1"] for s in dedup_seeds], axis=0)
            ch_arr = np.stack([s["ch"] for s in dedup_seeds], axis=0)
            e0_arr = np.sum(h0_arr * h0_arr, axis=(1, 2))
            e1_arr = np.sum(h1_arr * h1_arr, axis=(1, 2))

            pos_t_m = [[] for _ in range(m_cand)]
            pos_z_m = [[] for _ in range(m_cand)]
            pos_a_m = [[] for _ in range(m_cand)]
            neg_cnt = np.zeros((m_cand, 2, len(z_grid)), dtype=np.int64)
            pos_cnt = np.zeros((m_cand, 2, len(z_grid)), dtype=np.int64)

            # Run GPU conv1d + GPU 7-tap sparse peak extraction, then parallelize O(1) busy-mask + shape cosine across CPU threads!
            kt0 = _build_gpu_kernel(h0_arr, ch_arr, n_ch, dev)
            kt1 = _build_gpu_kernel(h1_arr, ch_arr, n_ch, dev)
            e0_g = torch.from_numpy(e0_arr.astype(np.float32)).to(dev)
            e1_g = torch.from_numpy(e1_arr.astype(np.float32)).to(dev)
            z0_g = torch.full((m_cand,), float(z_grid[0]), device=dev, dtype=torch.float32)
            main_arr = np.array([int(s["main"]) for s in dedup_seeds], dtype=np.int32)

            def _extract_ep_peaks(item):
                b0, b1, lo, hi, blk, fold, sigma, pos_i, pos_t, pos_v, neg_i, neg_t, neg_v = item
                h_use = h1_arr if fold == 0 else h0_arr
                e_use = e1_arr if fold == 0 else e0_arr
                loc_pos = []
                loc_neg = np.zeros((m_cand, len(z_grid)), dtype=np.int64)
                loc_pcnt = np.zeros((m_cand, len(z_grid)), dtype=np.int64)
                if not len(pos_i) and not len(neg_i):
                    return fold, loc_pos, loc_pcnt, loc_neg
                ia_b, ib_b = np.searchsorted(all_t, [lo - 18, hi + 18])
                busy = _build_ch_busy_mask(
                    len(blk), n_ch, lo, all_t, all_u, int(ia_b), int(ib_b), u_ch_flat, u_ch_off, 14
                )
                if len(pos_i):
                    u_ids, st_p, cnt_p = np.unique(pos_i, return_index=True, return_counts=True)
                    for idx_u, st_k, cnt_k in zip(u_ids, st_p, cnt_p):
                        i = int(idx_u)
                        pt, ps = _nms_1d_sparse(pos_t[st_k : st_k + cnt_k], pos_v[st_k : st_k + cnt_k], 24)
                        keep_b = busy[pt, main_arr[i]] == 0
                        if not keep_b.any():
                            continue
                        pt, ps = pt[keep_b], ps[keep_b]
                        sh = _event_shape_cosine(blk, pt, ch_arr[i], h_use[i], 1.0)
                        ok = sh >= min_shape
                        if ok.any():
                            pt, ps = pt[ok], ps[ok]
                            sig_i = float(sigma[i])
                            en_i = float(e_use[i])
                            pz = ps / sig_i
                            loc_pos.append((i, pt + lo, pz, ps / en_i))
                            for zi, zt in enumerate(z_grid):
                                loc_pcnt[i, zi] += int((pz >= zt).sum())
                if len(neg_i):
                    u_ids, st_n, cnt_n = np.unique(neg_i, return_index=True, return_counts=True)
                    for idx_u, st_k, cnt_k in zip(u_ids, st_n, cnt_n):
                        i = int(idx_u)
                        nt, ns = _nms_1d_sparse(neg_t[st_k : st_k + cnt_k], neg_v[st_k : st_k + cnt_k], 24)
                        keep_b = busy[nt, main_arr[i]] == 0
                        if not keep_b.any():
                            continue
                        nt, ns = nt[keep_b], ns[keep_b]
                        nsh = _event_shape_cosine(blk, nt, ch_arr[i], h_use[i], -1.0)
                        ok_n = nsh >= min_shape
                        if ok_n.any():
                            nz = ns[ok_n] / float(sigma[i])
                            for zi, zt in enumerate(z_grid):
                                loc_neg[i, zi] += int((nz >= zt).sum())
                return fold, loc_pos, loc_pcnt, loc_neg

            with ThreadPoolExecutor(workers) as pool:
                futs = []
                for b0_s in ep_starts:
                    b0, b1, lo, hi, blk = ep_blocks[int(b0_s)]
                    fold = int((b0 // FS) % 2)
                    kt_use = kt1 if fold == 0 else kt0
                    en_use_g = e1_g if fold == 0 else e0_g
                    lo_v = max(b0 - lo, LEFT + 4)
                    hi_v = min(b1 - lo, len(blk) - RIGHT - 4)
                    sigma, pos_i, pos_t, pos_v, neg_i, neg_t, neg_v = _gpu_matched_scan_sparse_peaks(
                        blk, kt_use, en_use_g, z0_g, 0.22, 2.20, 3.2, lo_v, hi_v, dev, both_signs=True
                    )
                    futs.append(
                        pool.submit(
                            _extract_ep_peaks,
                            (b0, b1, lo, hi, blk, fold, sigma, pos_i, pos_t, pos_v, neg_i, neg_t, neg_v),
                        )
                    )
                for fut in futs:
                    fold, loc_pos, loc_pcnt, loc_neg = fut.result()
                    pos_cnt[:, fold, :] += loc_pcnt
                    neg_cnt[:, fold, :] += loc_neg
                    for i, pt_g, pz, pa in loc_pos:
                        pos_t_m[i].append(pt_g)
                        pos_z_m[i].append(pz)
                        pos_a_m[i].append(pa)

            min_ep_spikes = max(32, int(0.9 * ep_sec))
            min_ep_fold = max(13, int(0.32 * ep_sec))

            for i, s in enumerate(dedup_seeds):
                if not pos_t_m[i]:
                    continue
                all_pt = np.concatenate(pos_t_m[i])
                all_pz = np.concatenate(pos_z_m[i])
                all_pa = np.concatenate(pos_a_m[i])
                # Strict Unit-Existence Proof: must reach fdr_tot <= max_decoy_fdr at some zt!
                chosen_zt = None
                chosen_fdr = 1.0
                for zi, zt in enumerate(z_grid):
                    p0, p1 = int(pos_cnt[i, 0, zi]), int(pos_cnt[i, 1, zi])
                    n0, n1 = int(neg_cnt[i, 0, zi]), int(neg_cnt[i, 1, zi])
                    if p0 < min_ep_fold or p1 < min_ep_fold or (p0 + p1) < min_ep_spikes:
                        continue
                    fdr0 = (1.0 + n0) / max(1, p0)
                    fdr1 = (1.0 + n1) / max(1, p1)
                    fdr_tot = (1.0 + n0 + n1) / max(1, p0 + p1)
                    if fdr_tot <= max_decoy_fdr and max(fdr0, fdr1) <= max_decoy_fdr * 1.8:
                        chosen_zt = zt
                        chosen_fdr = fdr_tot
                        break
                if chosen_zt is None:
                    continue
                # Extract spikes at chosen_zt (or one step lower if fdr still <= 0.14 for weak units)
                ext_zt = chosen_zt
                for zi, zt in enumerate(z_grid):
                    if zt >= chosen_zt - 0.45 and zt < chosen_zt:
                        p0, p1 = int(pos_cnt[i, 0, zi]), int(pos_cnt[i, 1, zi])
                        n0, n1 = int(neg_cnt[i, 0, zi]), int(neg_cnt[i, 1, zi])
                        if (1.0 + n0 + n1) / max(1, p0 + p1) <= 0.14:
                            ext_zt = zt
                            break
                z_u_med = float(np.median(all_pz / np.maximum(all_pa, 1e-3)))
                amp_lo_i = max(0.24, min(0.55, 1.0 - 3.5 / max(z_u_med, 1.0)))
                keep_m = (all_pz >= ext_zt) & (all_pa >= amp_lo_i) & (all_pa <= 2.10)
                ts_c = all_pt[keep_m]
                zs_c = all_pz[keep_m]
                if len(ts_c) < min_ep_spikes:
                    continue
                keep_w = fast_within_unit_keep(ts_c, zs_c, np.zeros(len(ts_c), np.int32), 24)
                ts_c = np.sort(ts_c[keep_w])
                zs_c = zs_c[keep_w]
                if len(ts_c) < min_ep_spikes:
                    continue
                isi = np.diff(ts_c)
                rp_viol = float((isi < 45).mean()) if len(isi) else 0.0
                if rp_viol > 0.032:
                    continue
                nearby_ex = np.flatnonzero(dist[s["main"], ex_main] <= 250.0)
                locked_w, max_lock = _is_locked_to_existing(ts_c, trains, nearby_ex, ep_span, tol=28)
                if locked_w:
                    continue
                locked_t, _ = _is_locked_to_existing(ts_c, trains, nearby_ex, ep_span, tol=12)
                if locked_t:
                    continue
                # Un-peeled template alignment & wide-lag duplicate check:
                # Reject shifted-trough ghosts riding a giant unit's repolarization/tail shoulder
                # (where peeling left a residual peak at +-8..15 samples, outside the +-6 lag check).
                tu_v = ts_c[(ts_c >= LEFT + 4) & (ts_c < n_samples - RIGHT - 4)]
                if len(tu_v) >= 12:
                    ch_raw = local_c2[s["main"]]
                    samp_r = tu_v[np.linspace(0, len(tu_v) - 1, min(160, len(tu_v)), dtype=int)]
                    h_raw = _tmpl_from_snips(_extract_ar1_snips(samp_r, ch_raw))
                    raw_e = float(np.sum(h_raw * h_raw))
                    if raw_e > 1e-6:
                        conc_raw = float(np.sum(h_raw[LEFT - 7 : LEFT + 8] ** 2) / raw_e)
                        pk_t = int(np.argmax(np.max(np.abs(h_raw), axis=1)))
                        if conc_raw < 0.30 and abs(pk_t - LEFT) > 7 and float(np.max(np.abs(h_raw))) >= 3.5:
                            continue
                        if n_ex > 0:
                            k_sub_r = np.ascontiguousarray(ep_known_full[:, :, ch_raw])
                            k_flat_r = k_sub_r.reshape(n_ex, -1)
                            denom_r = float(np.sqrt(raw_e)) * ep_known_norms
                            w_len_r, k_len_r = WIDTH, len(ch_raw)
                            best_raw_cos = 0.0
                            for lag_r in range(-14, 15, 2):
                                if lag_r >= 0:
                                    h1_r = h_raw[lag_r:].reshape(-1)
                                    dots_r = (k_flat_r[:, : (w_len_r - lag_r) * k_len_r] @ h1_r) / denom_r
                                else:
                                    h1_r = h_raw[: w_len_r + lag_r].reshape(-1)
                                    dots_r = (k_flat_r[:, (-lag_r) * k_len_r :] @ h1_r) / denom_r
                                m_r = float(dots_r.max())
                                if m_r > best_raw_cos:
                                    best_raw_cos = m_r
                            if best_raw_cos > max_existing_cos:
                                continue
                validated_units.append(
                    dict(
                        seed=s, times=ts_c, med_z=float(np.median(zs_c)), zt=float(chosen_zt),
                        ext_zt=float(ext_zt), fdr=float(chosen_fdr), rp_viol=rp_viol, max_lock=max_lock,
                        score=float(s["repeat"] * np.median(zs_c) * (1.0 - chosen_fdr) * (1.0 - 5.0 * rp_viol)),
                    )
                )
        phase_c1_s += perf_counter() - t_c10
        ep_blocks.clear()  # free RAM immediately between epochs!

    phase_a_s = (perf_counter() - t_start) - phase_b_s - phase_c1_s

    # Deduplicate validated units across epochs
    validated_units.sort(key=lambda x: -x["score"])
    accepted = []
    acc_full = []
    for cand in validated_units:
        ts_c = cand["times"]
        dup = False
        for prev in accepted:
            coinc = float(_near_mask(ts_c, prev["times"], 20).sum()) / max(1, min(len(ts_c), len(prev["times"])))
            if coinc > 0.18:
                dup = True
                break
        if dup:
            continue
        if acc_full and _spatial_cos_against(cand["seed"]["h"], cand["seed"]["ch"], np.stack(acc_full, axis=0)) > 0.85:
            continue
        accepted.append(cand)
        fh = np.zeros((WIDTH, n_ch), dtype=np.float32)
        fh[:, cand["seed"]["ch"]] = cand["seed"]["h"]
        acc_full.append(fh)
        max_acc_final = max(20, int(round(20 * n_ch / 128)))
        max_acc_pre = max_acc_final if full_is_single_epoch else max(24, int(round(24 * n_ch / 128)))
        if len(accepted) >= max_acc_pre:
            break

    # 4. Phase C2 (ONLY for multi-epoch long recordings like 600s):
    #    Stream-scan the full recording for ONLY the M <= 24 accepted units
    #    using exact motion-guided template warping across up to 20 local channels!
    t_c20 = perf_counter()
    if accepted and not full_is_single_epoch:
        m_acc = len(accepted)
        drift_mod = core.parallel.mixed.fast.previous
        vertical_pitch_fn = drift_mod.vertical_pitch

        ch_c2_arr = np.stack([local_c2[a["seed"]["main"]] for a in accepted], axis=0)  # (M, k_c2)
        h_ref = np.zeros((m_acc, WIDTH, ch_c2_arr.shape[1]), dtype=np.float32)
        unit_motion = []
        unit_q_traj = []
        unit_q_ref = np.zeros(m_acc, dtype=np.float64)
        unit_pitch = np.zeros(m_acc, dtype=np.float64)
        for i, a in enumerate(accepted):
            tu = a["times"]
            tu = tu[(tu >= LEFT + 4) & (tu < n_samples - RIGHT - 4)]
            samp = tu[np.linspace(0, len(tu) - 1, min(200, len(tu)), dtype=int)]
            h_ref[i] = _tmpl_from_snips(_extract_ar1_snips(samp, ch_c2_arr[i]))
            mc = int(a["seed"]["main"])
            m_i = _upost._find_motion_for_channel(motion_estimates, mc)
            unit_motion.append(m_i)
            if m_i is not None:
                m_chs = np.asarray(m_i["channels"], dtype=np.int64)
                p_i = vertical_pitch_fn(coords[m_chs])
                q_tr = eval_motion_unit_trajectory(m_i, float(coords[mc, 1]))
                t_ref = float(np.median(tu)) / FS if len(tu) else float(a["seed"]["epoch_center"]) / FS
                unit_q_traj.append(q_tr)
                unit_q_ref[i] = float(np.interp(t_ref, np.asarray(m_i["times"], dtype=np.float64), q_tr))
                unit_pitch[i] = p_i
            else:
                unit_q_traj.append(None)

        cur_h = h_ref.copy()
        cur_e = np.sum(cur_h * cur_h, axis=(1, 2))
        ext_zts = np.array([a["ext_zt"] for a in accepted], dtype=np.float32)
        ext_zts_g = torch.from_numpy(ext_zts).to(dev)
        c2_main_arr = np.array([int(a["seed"]["main"]) for a in accepted], dtype=np.int32)

        active_ch = np.unique(ch_c2_arr)
        ch_lut = np.full(n_ch, -1, dtype=np.int32)
        ch_lut[active_ch] = np.arange(len(active_ch), dtype=np.int32)
        ch_c2_local = np.ascontiguousarray(ch_lut[ch_c2_arr], dtype=np.int32)
        act_mask_ch = np.zeros(n_ch, dtype=bool)
        act_mask_ch[active_ch] = True
        hop1 = np.any(act_mask_ch[channels], axis=1)
        hop1_ch = np.zeros(n_ch, dtype=bool)
        if hop1.any():
            hop1_ch[channels[hop1].ravel()] = True
        keep_ex_u = hop1 | np.any(hop1_ch[channels], axis=1)
        keep_ex_idx = np.flatnonzero(keep_ex_u)
        keep_ex_mask = keep_ex_u[all_u]
        c2_t = np.ascontiguousarray(all_t[keep_ex_mask])
        ex_lut = np.full(n_ex, -1, dtype=np.int32)
        ex_lut[keep_ex_idx] = np.arange(len(keep_ex_idx), dtype=np.int32)
        c2_u = np.ascontiguousarray(ex_lut[all_u[keep_ex_mask]], dtype=np.int32)
        c2_banks = np.ascontiguousarray(banks[:, keep_ex_idx])
        c2_dh_banks = np.ascontiguousarray(dh_banks[:, keep_ex_idx])
        c2_reps = np.ascontiguousarray(reps[:, keep_ex_idx])
        c2_channels = np.ascontiguousarray(channels[keep_ex_idx])
        c2_skirt_h = np.ascontiguousarray(skirt_h[keep_ex_idx])
        c2_skirt_ch = np.ascontiguousarray(skirt_ch[keep_ex_idx])
        c2_skirt_has = np.ascontiguousarray(skirt_has[keep_ex_idx])

        def _peel_block_c2(b0: int):
            b1 = min(b0 + FS, len(white))
            lo = max(0, b0 - 2 * WIDTH)
            hi = min(len(white), b1 + 2 * WIDTH)
            blk = _load_block(lo, hi)
            a, b = np.searchsorted(c2_t, [lo, hi])
            if b > a and len(keep_ex_idx):
                c = (b0 + b1) // 2
                left = int(np.clip(np.searchsorted(centers, c) - 1, 0, len(centers) - 1))
                right = min(left + 1, len(centers) - 1)
                ratio = np.clip((c - centers[left]) / max(1, centers[right] - centers[left]), 0, 1)
                h = np.ascontiguousarray((1 - ratio) * c2_banks[left] + ratio * c2_banks[right], dtype=np.float32)
                rep = np.asarray((1 - ratio) * c2_reps[left] + ratio * c2_reps[right], dtype=np.float32)
                power = np.maximum((h * h).sum(axis=(1, 2)), 1e-4)
                tt, uu = c2_t[a:b] - lo, c2_u[a:b]
                amp, lag = fast_fit_known(blk, h, c2_channels, power, rep, tt, uu, np.argsort(-power[uu], kind="stable"))
                dh = np.ascontiguousarray((1 - ratio) * c2_dh_banks[left] + ratio * c2_dh_banks[right], dtype=np.float32)
                dh_pow = (dh * dh).sum(axis=(1, 2)).astype(np.float32)
                _peel_derivative_and_skirt(
                    blk, tt, uu, amp, lag, dh, dh_pow, c2_channels, c2_skirt_h, c2_skirt_ch, c2_skirt_has
                )
            return b0, b1, lo, hi, np.ascontiguousarray(blk[:, active_ch])

        full_t_m = [[] for _ in range(m_acc)]
        full_z_m = [[] for _ in range(m_acc)]
        # Build drift-coherent chunks (<= 16s, splitting immediately at any sharp step bump!)
        c2_chunks = []
        primary_m = next((m for m in unit_motion if m is not None), None)
        if primary_m is not None:
            t_all_s = all_starts.astype(np.float64) / FS + 0.5
            d_all = np.interp(t_all_s, np.asarray(primary_m["times"], dtype=np.float64), np.asarray(primary_m["motion_um"], dtype=np.float64))
            p_ref = max(float(np.max(unit_pitch)), 10.0)
            s_cur = 0
            for idx_b in range(1, len(all_starts)):
                if (idx_b - s_cur) >= 16 or abs(d_all[idx_b] - d_all[s_cur]) > 0.18 * p_ref or abs(d_all[idx_b] - d_all[idx_b - 1]) > 0.12 * p_ref:
                    c2_chunks.append(all_starts[s_cur:idx_b])
                    s_cur = idx_b
            c2_chunks.append(all_starts[s_cur:])
        else:
            c2_chunks = [all_starts[s0 : s0 + 16] for s0 in range(0, len(all_starts), 16)]

        def _extract_c2_peaks(item):
            b0, b1, lo, hi, blk_sub, h_snap, sigma, pos_i, pos_t, pos_v = item
            if not len(pos_i):
                return []
            ia_b, ib_b = np.searchsorted(all_t, [lo - 18, hi + 18])
            busy = _build_ch_busy_mask(
                len(blk_sub), n_ch, lo, all_t, all_u, int(ia_b), int(ib_b), u_ch_flat, u_ch_off, 14
            )
            hits = []
            u_ids, st_p, cnt_p = np.unique(pos_i, return_index=True, return_counts=True)
            for idx_u, st_k, cnt_k in zip(u_ids, st_p, cnt_p):
                i = int(idx_u)
                pt, ps = _nms_1d_sparse(pos_t[st_k : st_k + cnt_k], pos_v[st_k : st_k + cnt_k], 24)
                keep_b = busy[pt, c2_main_arr[i]] == 0
                if not keep_b.any():
                    continue
                pt, ps = pt[keep_b], ps[keep_b]
                sh = _event_shape_cosine(blk_sub, pt, ch_c2_local[i], h_snap[i], 1.0)
                ok = sh >= min_shape
                if ok.any():
                    pt, ps = pt[ok], ps[ok]
                    hits.append((i, pt + lo, ps / float(sigma[i])))
            return hits

        with ThreadPoolExecutor(workers) as c2_pool:
            next_peel = [c2_pool.submit(_peel_block_c2, int(s)) for s in c2_chunks[0]] if c2_chunks else []
            for ch_idx, c_starts in enumerate(c2_chunks):
                t_chunk = float(c_starts[len(c_starts) // 2]) / FS + 0.5
                for i in range(m_acc):
                    m_i = unit_motion[i]
                    if m_i is not None and unit_pitch[i] > 0:
                        q_now = float(np.interp(t_chunk, np.asarray(m_i["times"], dtype=np.float64), unit_q_traj[i]))
                        dq = unit_q_ref[i] - q_now
                        max_dq = max(2.5 * unit_pitch[i], 0.40 * float(np.ptp(coords[ch_c2_arr[i], 1])))
                        if abs(dq) > 0.05 and abs(dq) <= max_dq:
                            k_mat = _upost.cached_local_spatial_kernel(
                                coords[ch_c2_arr[i]], dq, unit_pitch[i], step=max(0.5, unit_pitch[i] / 20.0)
                            )
                            cur_h[i] = (h_ref[i] @ k_mat).astype(np.float32)
                        else:
                            cur_h[i] = h_ref[i]
                        cur_e[i] = float(np.sum(cur_h[i] * cur_h[i]))
                h_snap = cur_h.copy()
                kt_chunk = _build_gpu_kernel(h_snap, ch_c2_local, len(active_ch), dev)
                en_chunk_g = torch.from_numpy(cur_e.astype(np.float32)).to(dev)
                cur_peel = next_peel
                if ch_idx + 1 < len(c2_chunks):
                    next_peel = [c2_pool.submit(_peel_block_c2, int(s)) for s in c2_chunks[ch_idx + 1]]
                else:
                    next_peel = []
                ext_futs = []
                for p_fut in cur_peel:
                    b0, b1, lo, hi, blk_sub = p_fut.result()
                    lo_v = max(b0 - lo, LEFT + 4)
                    hi_v = min(b1 - lo, len(blk_sub) - RIGHT - 4)
                    sigma, pos_i, pos_t, pos_v, _, _, _ = _gpu_matched_scan_sparse_peaks(
                        blk_sub, kt_chunk, en_chunk_g, ext_zts_g, 0.35, 2.00, 3.0, lo_v, hi_v, dev, both_signs=False
                    )
                    if len(pos_i):
                        ext_futs.append(
                            c2_pool.submit(
                                _extract_c2_peaks, (b0, b1, lo, hi, blk_sub, h_snap, sigma, pos_i, pos_t, pos_v)
                            )
                        )
                for e_fut in ext_futs:
                    for i, pt_g, pz in e_fut.result():
                        full_t_m[i].append(pt_g)
                        full_z_m[i].append(pz)

        # Finalize full-recording trains, re-verify global lock + ISI + temporal persistence,
        # and deduplicate identical units discovered independently in different drift epochs!
        final_accepted = []
        n_bins30 = max(1, n_sec // 30)
        for i, a in enumerate(accepted):
            if not full_t_m[i]:
                continue
            ts_c = np.concatenate(full_t_m[i])
            zs_c = np.concatenate(full_z_m[i])
            keep_w = fast_within_unit_keep(ts_c, zs_c, np.zeros(len(ts_c), np.int32), 24)
            ts_c = np.sort(ts_c[keep_w])
            if len(ts_c) < max(40, int(0.5 * n_sec)):
                continue
            if n_bins30 >= 4:
                bin_cnts = np.bincount(np.clip(ts_c // (30 * FS), 0, n_bins30 - 1), minlength=n_bins30)
                if float((bin_cnts >= 3).mean()) < 0.25:
                    continue
            isi = np.diff(ts_c)
            if len(isi) and float((isi < 45).mean()) > 0.035:
                continue
            nearby_ex = np.flatnonzero(dist[a["seed"]["main"], ex_main] <= 250.0)
            locked_w, _ = _is_locked_to_existing(ts_c, trains, nearby_ex, n_samples, tol=28)
            if locked_w:
                continue
            locked_t, _ = _is_locked_to_existing(ts_c, trains, nearby_ex, n_samples, tol=12)
            if locked_t:
                continue
            a["times"] = ts_c
            final_accepted.append(a)
        final_accepted.sort(key=lambda x: -x["score"])
        dedup_final = []
        for a in final_accepted:
            ts_c = a["times"]
            dup = False
            for prev in dedup_final:
                coinc = float(count_near_sorted(ts_c, prev["times"], 20)) / max(
                    1, min(len(ts_c), len(prev["times"]))
                )
                if coinc > 0.18:
                    dup = True
                    break
            if not dup:
                dedup_final.append(a)
                if len(dedup_final) >= max(20, int(round(20 * n_ch / 128))):
                    break
        accepted = dedup_final
    phase_c2_s = perf_counter() - t_c20

    if verbose:
        print(
            f"[ResidualDiscover] epochs={len(epochs)} valid={len(validated_units)} accepted={len(accepted)} "
            f"| t={perf_counter()-t_start:.2f}s (A={phase_a_s:.2f}s B={phase_b_s:.2f}s C1={phase_c1_s:.2f}s C2={phase_c2_s:.2f}s)",
            flush=True,
        )
        for idx_a, a in enumerate(accepted):
            print(
                f"  new#{idx_a}: main_ch={a['seed']['main']:3d} pol={a['seed']['pol']} k={a['seed']['k_split']} n={len(a['times']):5d} "
                f"||h||={a['seed']['norm']:5.2f} med_z={a['med_z']:5.2f} zt={a['zt']:.1f}->{a['ext_zt']:.1f} "
                f"rep={a['seed']['repeat']:.3f} fdr={a['fdr']:.3f} rp={a['rp_viol']:.3f} lock28={a['max_lock']:.3f}",
                flush=True,
            )

    if not accepted:
        return sorting, dict(
            added_units=0, added_spikes=0, validated=len(validated_units),
            seconds=perf_counter() - t_start,
            phase_a_s=phase_a_s, phase_b_s=phase_b_s, phase_c1_s=phase_c1_s, phase_c2_s=phase_c2_s,
        )

    unit_dict = {u: sorting.get_unit_spike_train(u) for u in sorting.unit_ids}
    added_spikes = 0
    is_int_id = np.issubdtype(np.asarray(sorting.unit_ids).dtype, np.integer)
    next_int = int(max(unit_dict)) + 1 if (is_int_id and len(unit_dict)) else 0
    for idx_a, a in enumerate(accepted):
        if is_int_id:
            key = next_int
            next_int += 1
        else:
            key = f"res_{idx_a}"
            while key in unit_dict:
                key += "_"
        unit_dict[key] = a["times"]
        added_spikes += len(a["times"])

    out = si.NumpySorting.from_unit_dict(unit_dict, sorting.get_sampling_frequency())
    for key in sorting.get_annotation_keys():
        out.annotate(**{key: sorting.get_annotation(key)})
    audit = dict(
        added_units=len(accepted),
        added_spikes=int(added_spikes),
        validated=len(validated_units),
        seconds=perf_counter() - t_start,
        phase_a_s=phase_a_s,
        phase_b_s=phase_b_s,
        phase_c1_s=phase_c1_s,
        phase_c2_s=phase_c2_s,
    )
    return out, audit
