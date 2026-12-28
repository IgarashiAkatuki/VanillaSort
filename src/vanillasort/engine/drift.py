"""Estimate motion and register traces for template discovery."""

from __future__ import annotations

import math
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import numpy as np
import torch
from numba import njit
from scipy import sparse
from scipy.ndimage import gaussian_filter1d
from scipy.sparse.linalg import lsqr
from scipy.spatial.distance import cdist

from .buffers import CompactF16Array, alloc_zca_buffer, slice_to_gpu_f32
from .progress import track
from .streaming import zca_blocks
from .whitening import estimate_probe_pitch

# =============================================================================
# Stage 1b: Edge-preserving (bump-safe) blind motion estimation & GPU Kriging
# =============================================================================


@njit(cache=True, nogil=True)
def _xcorr_pairs_numba(
    data_flat: np.ndarray,
    csum_sq: np.ndarray,
    pairs: np.ndarray,
    depth: int,
    n_amp: int,
    max_lag: int,
    trim: int,
    bin_um: float,
):
    n_pairs = len(pairs)
    shifts = np.empty(n_pairs, dtype=np.float64)
    corrs = np.empty(n_pairs, dtype=np.float64)
    n_lags = 2 * max_lag + 1
    scores = np.empty(n_lags, dtype=np.float32)
    for idx in range(n_pairs):
        ia = pairs[idx, 0]
        ib = pairs[idx, 1]
        row_a = data_flat[ia]
        row_b = data_flat[ib]
        best_col = max_lag
        best_val = np.float32(-1e30)
        for col in range(n_lags):
            k = col - max_lag
            low = trim + (-k if k < 0 else 0)
            high = depth - trim - (k if k > 0 else 0)
            if high <= low:
                scores[col] = np.float32(0.0)
                continue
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
                sc = np.float32(float(dot) / math.sqrt(prod))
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
        shifts[idx] = (float(best_col - max_lag) + sub) * bin_um
        corrs[idx] = y
    return shifts, corrs


def _build_graph_pairs(n: int) -> np.ndarray:
    pairs = []
    lags = [1, 2, 3, 5, 8, 13, 21, 34, 55, 89]
    for lag in lags:
        if lag >= n:
            break
        for i in range(n - lag):
            pairs.append((i, i + lag))
    # Add evenly spaced long-range anchor connections (prevents random-walk integration drift!)
    n_anc = min(16, n)
    ancs = np.unique(np.linspace(0, n - 1, n_anc, dtype=int))
    for i in range(n):
        for a in ancs:
            if a > i:
                pairs.append((i, int(a)))
    if not pairs:
        return np.zeros((0, 2), dtype=np.int64)
    arr = np.unique(np.asarray(pairs, dtype=np.int64), axis=0)
    return arr


def _solve_irls_trajectory(
    n_bins: int, pairs: np.ndarray, shifts: np.ndarray, corrs: np.ndarray, pitch: float
) -> np.ndarray:
    """Edge-preserving Cauchy IRLS trajectory solve (preserves sudden step bumps without smearing)."""
    if n_bins <= 1 or len(pairs) == 0:
        return np.zeros(n_bins, dtype=np.float64)
    valid = corrs > 0.25
    if valid.sum() < max(3, n_bins // 2):
        return np.zeros(n_bins, dtype=np.float64)
    p = pairs[valid]
    s = shifts[valid]
    c = np.clip(corrs[valid], 0.25, 1.0)
    w_base = c**2

    # Difference operator for pairwise measurements: x[ib] - x[ia] = s
    m = len(p)
    rows = np.concatenate([np.arange(m), np.arange(m)])
    cols = np.concatenate([p[:, 1], p[:, 0]])
    vals = np.concatenate([np.ones(m), -np.ones(m)])
    A_meas = sparse.csr_matrix((vals, (rows, cols)), shape=(m, n_bins))

    # Temporal 1st-diff smoothness prior (Cauchy reweighted so real bumps aren't smoothed!)
    m_sm = n_bins - 1
    r_sm = np.concatenate([np.arange(m_sm), np.arange(m_sm)])
    c_sm = np.concatenate([np.arange(1, n_bins), np.arange(0, n_bins - 1)])
    v_sm = np.concatenate([np.ones(m_sm), -np.ones(m_sm)])
    A_sm = sparse.csr_matrix((v_sm, (r_sm, c_sm)), shape=(m_sm, n_bins))

    # Pin mean = 0
    A_pin = sparse.csr_matrix(
        (np.full(n_bins, 1.0 / n_bins), (np.zeros(n_bins, int), np.arange(n_bins))), shape=(1, n_bins)
    )

    x = np.zeros(n_bins, dtype=np.float64)
    lam_sm = 0.35
    scale_meas = max(2.0, 0.15 * pitch)
    scale_sm = max(2.0, 0.20 * pitch)

    for _ in range(6):
        res_m = A_meas @ x - s
        wm = np.sqrt(w_base / (1.0 + (res_m / scale_meas) ** 2))
        res_s = A_sm @ x
        ws = np.sqrt(lam_sm / (1.0 + (res_s / scale_sm) ** 2))
        A = sparse.vstack([A_meas.multiply(wm[:, None]), A_sm.multiply(ws[:, None]), A_pin], format="csr")
        b = np.concatenate([s * wm, np.zeros(m_sm), np.zeros(1)])
        x = lsqr(A, b, atol=1e-6, btol=1e-6)[0]
    x -= np.median(x)
    return x


def _kriging_kernel(coords: np.ndarray, disp_y: np.ndarray, sigma_um: float) -> np.ndarray:
    """Spatial Kriging interpolation matrix K [C, C] mapping drifted signal -> registered coords."""
    pos = coords.astype(np.float64)
    if float(np.max(np.abs(disp_y))) < 1e-5:
        return np.eye(len(pos), dtype=np.float32)
    target = pos.copy()
    target[:, 1] += disp_y
    d_ss = cdist(pos, pos)
    d_ts = cdist(target, pos)
    K_ss = np.exp(-((d_ss / sigma_um) ** 2))
    K_ts = np.exp(-((d_ts / sigma_um) ** 2))
    K_ss[np.diag_indices(len(pos))] += 1e-4
    W = np.linalg.solve(K_ss, K_ts.T)  # [C_src, C_tgt]
    # Preserve unit ZCA noise variance across interior contacts while preventing edge blow-up
    col_norm = np.sqrt(np.maximum(np.sum(W**2, axis=0), 1e-6))
    y_min, y_max = float(pos[:, 1].min()), float(pos[:, 1].max())
    inside = (target[:, 1] >= y_min - 1e-3) & (target[:, 1] <= y_max + 1e-3)
    denom = np.where(inside, col_norm, np.maximum(col_norm, 0.55))
    W /= denom[None, :]
    return W.astype(np.float32)


@torch.inference_mode()
def estimate_and_register_drift(
    zca: np.ndarray,
    coords: np.ndarray,
    fs: float,
    *,
    mode: str = "auto",
    min_pitch_frac: float = 0.25,
    pre_landmarks: dict | None = None,
    W_zca: np.ndarray | None = None,
    z_bias: np.ndarray | None = None,
    device: torch.device = torch.device("cuda"),
    log_fn: Callable[[str], None] | None = None,
    keep_unwarped: bool = False,
    ks4_drift_align: bool = False,
    drift_polar_eps: float = 0.0,
) -> dict:
    """Stage 1b: Estimate rigid or gated non-rigid depth drift from interior polarity-neutral
    pre-ZCA bandpass landmarks (un-quantized physical extracellular CoM), run closed-loop
    zero-residual motion gain calibration on GPU, and Kriging-register `zca` in-place on GPU.
    """
    t0 = time.perf_counter()
    n_samp, n_ch = zca.shape
    dur_s = n_samp / fs
    pitch = estimate_probe_pitch(coords)
    y_coords = coords[:, 1].astype(np.float64)
    y_min, y_max = float(y_coords.min()), float(y_coords.max())
    y_span = y_max - y_min

    if mode == "off" or y_span < 2.0 * pitch or dur_s < 10.0:
        return dict(active=False, nonrigid=False, span_um=0.0, pitch=pitch, seconds=0.0)

    # Interior-row mask: excludes 1-sided probe-edge CoM clamping on top/bottom rows when >= 6 rows exist
    u_ys = np.unique(np.round(y_coords, 1))
    dy_row = float(np.median(np.diff(u_ys))) if len(u_ys) >= 2 else pitch
    y_pitch = dy_row if (dy_row >= 5.0 and dy_row <= pitch) else pitch
    has_interior = len(u_ys) >= 6
    is_interior = (
        (y_coords > u_ys[0] + 1e-3) & (y_coords < u_ys[-1] - 1e-3) if has_interior else np.ones(n_ch, dtype=bool)
    )

    dmat = cdist(coords, coords)
    k_com = min(8, n_ch)
    nbrs_com = np.argsort(dmat, axis=1)[:, :k_com]
    nbrs_ok = dmat[np.arange(n_ch)[:, None], nbrs_com] <= max(2.8 * pitch, 60.0)
    thresh = 5.2
    use_car_lm = n_ch >= 32
    W_pinv_g = None
    zb_g_cal = None
    if W_zca is not None:
        W_pinv = np.linalg.pinv(W_zca.astype(np.float64), rcond=1e-3).astype(np.float32)
        W_pinv_g = torch.from_numpy(W_pinv).to(device)
        if z_bias is not None:
            zb_g_cal = torch.from_numpy(z_bias.astype(np.float32)).to(device)

    def _harvest_block_landmarks(blk_g: torch.Tensor, t_offset_s: float, interior_only: bool, cap_rate: float = 600.0):
        # Map warped ZCA block back to un-quantized physical bandpass space for smooth sub-micron CoM!
        if W_pinv_g is not None:
            bp_g = (blk_g + zb_g_cal) @ W_pinv_g if zb_g_cal is not None else blk_g @ W_pinv_g
            if use_car_lm:
                bp_g = bp_g - bp_g.median(dim=1, keepdim=True).values
        else:
            bp_g = blk_g
        ax = bp_g.abs()
        lm = torch.nn.functional.max_pool1d(ax.T.unsqueeze(0), kernel_size=21, stride=1, padding=10).squeeze(0).T
        max_v, max_c = ax.max(dim=1)
        row_arange = torch.arange(len(ax), device=device)
        pks = (max_v >= thresh) & (ax[row_arange, max_c] == lm[row_arange, max_c])
        t_idx = torch.nonzero(pks, as_tuple=False).reshape(-1)
        if len(t_idx) == 0:
            return np.empty(0, np.float64), np.empty(0, np.float64), np.empty(0, np.float64)
        cap_c = max(200, int(cap_rate * len(bp_g) / fs))
        if len(t_idx) > cap_c:
            t_idx = t_idx[torch.linspace(0, len(t_idx) - 1, cap_c, device=device).long()]
        c_idx = max_c[t_idx].cpu().numpy()
        t_np = t_idx.cpu().numpy()
        if interior_only:
            m_in = is_interior[c_idx]
            if not np.any(m_in):
                return np.empty(0, np.float64), np.empty(0, np.float64), np.empty(0, np.float64)
            c_idx, t_np = c_idx[m_in], t_np[m_in]
            t_idx = t_idx[torch.from_numpy(m_in).to(device)]
        bp_sel = bp_g[t_idx].cpu().numpy()
        local_vals = np.abs(bp_sel[np.arange(len(c_idx))[:, None], nbrs_com[c_idx]])
        wts = np.where(nbrs_ok[c_idx], np.maximum(local_vals - 2.0, 0.0) ** 1.5, 0.0)
        wsum = np.maximum(wts.sum(axis=1), 1e-6)
        ys = (wts * y_coords[nbrs_com[c_idx]]).sum(axis=1) / wsum
        return t_offset_s + t_np / fs, ys, local_vals[:, 0]

    # 1) Use free pre-ZCA bandpass landmarks harvested in Stage 1a (fallback to ZCA scan if called standalone)
    if pre_landmarks is not None and len(pre_landmarks.get("t", [])) >= 200:
        ev_t = np.asarray(pre_landmarks["t"], dtype=np.float64)
        ev_y = np.asarray(pre_landmarks["y"], dtype=np.float64)
        ev_amp = np.asarray(pre_landmarks["amp"], dtype=np.float64)
        ev_in = is_interior[np.asarray(pre_landmarks["ch"], dtype=np.int32)]
    else:
        chunk_s = 131072
        ev_t_all, ev_y_all, ev_a_all, ev_in_all = [], [], [], []
        for s in range(0, n_samp, chunk_s):
            e = min(n_samp, s + chunk_s)
            xg = slice_to_gpu_f32(zca, s, e, device)
            tb_k, yb_k, ab_k = _harvest_block_landmarks(xg, s / fs, interior_only=False, cap_rate=400.0)
            if len(tb_k):
                ev_t_all.append(tb_k)
                ev_y_all.append(yb_k)
                ev_a_all.append(ab_k)
                ev_in_all.append(
                    (yb_k > u_ys[0] + 0.5 * pitch) & (yb_k < u_ys[-1] - 0.5 * pitch)
                    if has_interior
                    else np.ones(len(tb_k), bool)
                )
        if not ev_t_all:
            return dict(active=False, nonrigid=False, span_um=0.0, pitch=pitch, seconds=time.perf_counter() - t0)
        ev_t = np.concatenate(ev_t_all)
        ev_y = np.concatenate(ev_y_all)
        ev_amp = np.concatenate(ev_a_all)
        ev_in = np.concatenate(ev_in_all)

    # Use strictly interior landmarks when plentiful (eliminates stationary edge clamping on short probes!)
    use_interior = has_interior and (int(ev_in.sum()) >= max(2000, int(0.25 * len(ev_t))))
    if use_interior:
        ev_t, ev_y, ev_amp = ev_t[ev_in], ev_y[ev_in], ev_amp[ev_in]

    rate = len(ev_t) / max(dur_s, 1.0)
    if len(ev_t) < 200:
        return dict(active=False, nonrigid=False, span_um=0.0, pitch=pitch, seconds=time.perf_counter() - t0)

    bin_um = max(1.5, min(2.5, pitch / 8.0))
    n_y = max(12, int(math.ceil(y_span / bin_um)) + 1)

    def _align_hist_gpu_iter(h: np.ndarray, max_lag_um: float | None = None) -> np.ndarray:
        """KS4 datashift.align_block2-inspired GPU iterative mean-fingerprint alignment:
        - Uses F.conv1d trimmed normalized cosine (zero circular wrap-around, firing-rate invariant)
        - 8 global-template refinement iterations (zero temporal smoothing smear on 0.2-0.5s jolts!)
        - 10x Gaussian kernel sub-bin peak upsampling; ~300x faster than CPU pairwise IRLS on n_t=2400."""
        nt, ny, na = h.shape
        if nt <= 1 or ny < 8:
            return np.zeros(nt, dtype=np.float64)
        lag_lim_um = float(max_lag_um) if max_lag_um is not None else max(5.0 * pitch, 100.0)
        max_lag = max(1, min(int(round(lag_lim_um / bin_um)), ny // 3))
        trim = max(1, min(int(round(0.5 * pitch / bin_um)), (ny - 4) // 2))
        w_kern = ny - 2 * trim
        if w_kern < 4:
            return np.zeros(nt, dtype=np.float64)

        h_orig = torch.from_numpy(np.ascontiguousarray(h, dtype=np.float32)).to(device)  # [nt, ny, na]
        # Format [nt, na, ny] for F.conv1d directly on non-negative log1p histogram (matching CPU xcorr)
        H_cur = h_orig.permute(0, 2, 1).contiguous()
        H_raw = H_cur.clone()
        # Initialize consensus fingerprint from robust central quartile around median time
        t_mid = nt // 2
        w_init = max(1, min(10, nt // 8))
        F0 = H_cur[max(0, t_mid - w_init) : min(nt, t_mid + w_init + 1)].mean(dim=0, keepdim=True)  # [1, na, ny]

        cum_shift = torch.zeros(nt, device=device, dtype=torch.long)  # integer bin shift (+ => spikes moved up)
        y_base = torch.arange(ny, device=device, dtype=torch.long).unsqueeze(0)  # [1, ny]

        n_iter = 8
        ones_k = torch.ones((1, 1, w_kern), device=device, dtype=torch.float32)

        for it in range(n_iter):
            # Narrow lag window after first 2 global passes for crisp convergence
            lag_it = max_lag if it < 2 else min(max_lag, max(6, max_lag // 3))
            kern_f0 = F0[:, :, trim : ny - trim].contiguous()  # [1, na, w_kern]
            f0_norm = torch.sqrt((kern_f0 * kern_f0).sum().clamp_min(1e-12))
            # Pad H_cur by lag_it on both sides (zero pad, no circular wrap!)
            H_pad = torch.nn.functional.pad(H_cur, (lag_it, lag_it), mode="constant", value=0.0)
            # conv1d output index p corresponds to comparing H_pad[:, :, p : p + w_kern] with kern_f0
            # Since kern_f0 sits at H_cur[trim : ny - trim], zero-lag is at p0 = lag_it + trim!
            # We only need offsets k in [-lag_it, +lag_it] => p in [trim, trim + 2*lag_it]
            sub_h = H_pad[:, :, trim : trim + w_kern + 2 * lag_it]
            dots = torch.nn.functional.conv1d(sub_h, kern_f0).squeeze(1)  # [nt, 2*lag_it + 1]
            e_y = (sub_h * sub_h).sum(dim=1, keepdim=True)  # [nt, 1, w_kern + 2*lag_it]
            win_e = torch.nn.functional.conv1d(e_y, ones_k).squeeze(1).clamp_min(1e-12)
            scores = dots / (torch.sqrt(win_e) * f0_norm)  # [nt, 2*lag_it + 1]

            best_idx = torch.argmax(scores, dim=1)
            step_k = best_idx - lag_it  # +k means H_cur[y + k] matches F0[y] => spikes moved UP by +k!
            cum_shift = (cum_shift + step_k).clamp(-max_lag, max_lag)

            # Re-align H_raw by exact total cum_shift (zero-filled out-of-bounds, no repeated blur/wrap!)
            src_y = y_base + cum_shift.unsqueeze(1)  # [nt, ny]
            valid_y = (src_y >= 0) & (src_y < ny)
            src_cl = src_y.clamp(0, ny - 1).unsqueeze(1).expand(nt, na, ny)
            H_cur = torch.gather(H_raw, 2, src_cl) * valid_y.unsqueeze(1).to(H_raw.dtype)
            # Update global consensus fingerprint (unweighted mean of all aligned bins)
            F0 = H_cur.mean(dim=0, keepdim=True)
            if it >= 2 and int(step_k.abs().max().item()) == 0:
                break

        # Final fine sub-bin alignment via 10x Gaussian kernel upsampling (matching KS4 datashift.py:135!)
        lag_f = min(max_lag, 5)
        kern_f0 = F0[:, :, trim : ny - trim].contiguous()
        f0_norm = torch.sqrt((kern_f0 * kern_f0).sum().clamp_min(1e-12))
        H_pad = torch.nn.functional.pad(H_cur, (lag_f, lag_f), mode="constant", value=0.0)
        sub_h = H_pad[:, :, trim : trim + w_kern + 2 * lag_f]
        dots = torch.nn.functional.conv1d(sub_h, kern_f0).squeeze(1)
        e_y = (sub_h * sub_h).sum(dim=1, keepdim=True)
        win_e = torch.nn.functional.conv1d(e_y, ones_k).squeeze(1).clamp_min(1e-12)
        scores_f = dots / (torch.sqrt(win_e) * f0_norm)  # [nt, 2*lag_f + 1]

        dt_f = torch.arange(-lag_f, lag_f + 1, device=device, dtype=torch.float32)
        dt_up = torch.linspace(-float(lag_f), float(lag_f), 2 * lag_f * 10 + 1, device=device, dtype=torch.float32)
        Kn = torch.exp(-((dt_f.unsqueeze(1) - dt_up.unsqueeze(0)) ** 2) / 2.0)  # [2*lag_f+1, up]
        Kn = Kn / Kn.sum(dim=0, keepdim=True).clamp_min(1e-6)
        sc_up = scores_f @ Kn
        fine_k = dt_up[torch.argmax(sc_up, dim=1)]
        traj_raw = (cum_shift.float() + fine_k).cpu().numpy().astype(np.float64) * float(bin_um)
        # Edge-preserving 1D Cauchy temporal denoiser (<1ms tridiagonal solve):
        # Regularization scales inversely with bin duration (measurement variance ~ 1/dt_bin):
        # lam=0.15 at dt=0.5s (beats CPU IRLS on GT RMSE & half-noise without smearing jolts),
        # lam=0.0375 at dt=2.0s (preserves smooth extrema and initial dt=2s jump detection!).
        if nt >= 4:
            dt_est = max(dur_s / max(float(nt), 1.0), 0.25)
            lam_d = 0.15 * min(1.0, 0.5 / dt_est)
            s_edge = max(1.6, 0.10 * float(pitch))
            x = traj_raw.copy()
            for _ in range(5):
                dx = np.diff(x)
                w = lam_d / (1.0 + (dx / s_edge) ** 2)
                # Solve symmetric positive-definite tridiagonal (I + D^T diag(w) D) x = traj_raw
                diag = np.ones(nt, dtype=np.float64)
                diag[:-1] += w
                diag[1:] += w
                off = -w
                # Thomas algorithm (O(nt), exact!)
                c_p = np.empty(nt - 1, dtype=np.float64)
                d_p = np.empty(nt, dtype=np.float64)
                c_p[0] = off[0] / diag[0]
                d_p[0] = traj_raw[0] / diag[0]
                for i_t in range(1, nt):
                    denom = diag[i_t] - off[i_t - 1] * c_p[i_t - 1]
                    if i_t < nt - 1:
                        c_p[i_t] = off[i_t] / denom
                    d_p[i_t] = (traj_raw[i_t] - off[i_t - 1] * d_p[i_t - 1]) / denom
                x[nt - 1] = d_p[nt - 1]
                for i_t in range(nt - 2, -1, -1):
                    x[i_t] = d_p[i_t] - c_p[i_t] * x[i_t + 1]
            traj_out = x
        else:
            traj_out = traj_raw
        traj_out -= float(np.median(traj_out))
        return traj_out

    def _align_hist(h: np.ndarray, max_lag_um: float | None = None) -> np.ndarray:
        if ks4_drift_align and device.type == "cuda":
            return _align_hist_gpu_iter(h, max_lag_um=max_lag_um)
        nt, ny, na = h.shape
        pairs = _build_graph_pairs(nt)
        if len(pairs) == 0:
            return np.zeros(nt, dtype=np.float64)
        lag_lim_um = float(max_lag_um) if max_lag_um is not None else max(5.0 * pitch, 100.0)
        max_lag = max(1, min(int(round(lag_lim_um / bin_um)), ny // 3))
        trim = max(1, int(round(0.5 * pitch / bin_um)))
        h32 = np.ascontiguousarray(h, dtype=np.float32)
        h_flat = h32.reshape(nt, ny * na)
        csum = np.zeros((nt, ny + 1), dtype=np.float64)
        csum[:, 1:] = np.cumsum(np.sum(h32.astype(np.float64) ** 2, axis=2), axis=1)
        sh, co = _xcorr_pairs_numba(h_flat, csum, pairs, ny, na, max_lag, trim, float(bin_um))
        return _solve_irls_trajectory(nt, pairs, sh, co, pitch)

    def _build_hist_for_dt(
        t_arr: np.ndarray, y_arr: np.ndarray, a_arr: np.ndarray, edges: np.ndarray, mask: np.ndarray | None = None
    ) -> np.ndarray:
        nt_b = len(edges) - 1
        ta = t_arr if mask is None else t_arr[mask]
        ya = y_arr if mask is None else y_arr[mask]
        aa = a_arr if mask is None else a_arr[mask]
        tb = np.clip(np.searchsorted(edges, ta, side="right") - 1, 0, nt_b - 1)
        yb = np.clip(np.rint((ya - y_min) / bin_um).astype(np.int64), 0, n_y - 1)
        aq = np.quantile(aa, [0.25, 0.50, 0.75]) if len(aa) >= 8 else np.array([6.0, 8.0, 11.0])
        ab = np.searchsorted(aq, aa)
        h = np.zeros((nt_b, n_y, 4), dtype=np.float32)
        np.add.at(h, (tb, yb, ab), 1.0)
        h = np.log1p(h)
        sig = max(0.6, 0.25 * pitch / bin_um)
        return gaussian_filter1d(h, sigma=sig, axis=1)

    # 2) Adaptive time binning: start at dt=2.0s (low variance), refine to dt=1.0s or 0.5s if sharp step bump detected!
    dt_bin = 2.0
    n_t = max(2, int(round(dur_s / dt_bin)))
    t_edges = np.linspace(0.0, dur_s, n_t + 1)
    hist_all = _build_hist_for_dt(ev_t, ev_y, ev_amp, t_edges, None)
    rigid_traj = _align_hist(hist_all)
    max_step_um = float(np.max(np.abs(np.diff(rigid_traj)))) if len(rigid_traj) >= 4 else 0.0
    max_step2_um = float(np.max(np.abs(rigid_traj[2:] - rigid_traj[:-2]))) if len(rigid_traj) >= 5 else 0.0
    if rate >= 100.0 and len(rigid_traj) >= 4 and (max_step_um > 0.25 * y_pitch or max_step2_um > 0.35 * y_pitch):
        dt_bin = 0.5 if (rate >= 220.0 and (max_step_um > 0.30 * y_pitch or max_step2_um > 0.45 * y_pitch)) else 1.0
        n_t = max(2, int(round(dur_s / dt_bin)))
        t_edges = np.linspace(0.0, dur_s, n_t + 1)
        hist_all = _build_hist_for_dt(ev_t, ev_y, ev_amp, t_edges, None)
        rigid_traj = _align_hist(hist_all)

    # Split-half consistency gate (prevents registering pure noise on static recordings!)
    half_mask = (np.arange(len(ev_t)) & 1) == 0
    hist_h0 = _build_hist_for_dt(ev_t, ev_y, ev_amp, t_edges, half_mask)
    hist_h1 = _build_hist_for_dt(ev_t, ev_y, ev_amp, t_edges, ~half_mask)
    traj_h0 = _align_hist(hist_h0)
    traj_h1 = _align_hist(hist_h1)
    half_diff_rms = float(np.sqrt(np.mean((traj_h0 - traj_h1) ** 2)))
    half_corr = float(np.corrcoef(traj_h0, traj_h1)[0, 1]) if np.std(traj_h0) > 1e-4 and np.std(traj_h1) > 1e-4 else 0.0
    span_um = float(np.percentile(rigid_traj, 98) - np.percentile(rigid_traj, 2))

    # Gated non-rigid check for tall probes (y_span >= 12 * y_pitch)
    nonrigid = False
    band_centers = None
    band_trajs = None
    if y_span >= 12.0 * y_pitch and span_um >= 0.14 * y_pitch and half_corr >= 0.55:
        n_bands = 3 if y_span < 28.0 * pitch else 5
        centers = np.linspace(y_min + 0.15 * y_span, y_min + 0.85 * y_span, n_bands)
        bw = 0.45 * y_span / max(n_bands - 1, 1) * 1.6
        b_all, b_h0, b_h1 = [], [], []
        ok_bands = True
        for yc in centers:
            y0_b = max(0, int(round((yc - bw - y_min) / bin_um)))
            y1_b = min(n_y, int(round((yc + bw - y_min) / bin_um)))
            if y1_b - y0_b < 16:
                ok_bands = False
                break
            b_all.append(_align_hist(hist_all[:, y0_b:y1_b, :]))
            b_h0.append(_align_hist(hist_h0[:, y0_b:y1_b, :]))
            b_h1.append(_align_hist(hist_h1[:, y0_b:y1_b, :]))
        if ok_bands:
            b_all_a = np.stack(b_all, axis=0)
            b_h0_a = np.stack(b_h0, axis=0)
            b_h1_a = np.stack(b_h1, axis=0)
            # Top-minus-bottom cross-band divergence scaled to full probe span (exact motion_field.py gate!)
            diff_f = b_all_a[-1] - b_all_a[0]
            diff_f -= float(np.median(diff_f))
            diff_0 = b_h0_a[-1] - b_h0_a[0]
            diff_0 -= float(np.median(diff_0))
            diff_1 = b_h1_a[-1] - b_h1_a[0]
            diff_1 -= float(np.median(diff_1))
            diff_corr = float(np.corrcoef(diff_0, diff_1)[0, 1]) if min(diff_0.std(), diff_1.std()) > 1e-4 else 0.0
            diff_rms = float(np.sqrt(np.mean(diff_f**2)))
            diff_noise = float(np.sqrt(np.mean((diff_0 - diff_1) ** 2)) / math.sqrt(2.0))
            probe_diff_rms = diff_rms * (y_span / max(float(centers[-1] - centers[0]), 1.0))
            if diff_corr >= 0.65 and diff_rms >= 2.2 * diff_noise and probe_diff_rms >= 0.08 * pitch:
                nonrigid = True
                band_centers = centers
                # Fit low-variance linear depth gradient unless repeatable nonlinear curvature exists
                y_mid = float(np.mean(centers))
                yc = centers - y_mid
                den_y = max(float(np.sum(yc * yc)), 1e-8)
                a_t = np.mean(b_all_a, axis=0)
                b_t = (yc @ b_all_a) / den_y
                lin_bands = a_t[None, :] + b_t[None, :] * yc[:, None]
                res_f = b_all_a - lin_bands
                a0, b0 = np.mean(b_h0_a, axis=0), (yc @ b_h0_a) / den_y
                a1, b1 = np.mean(b_h1_a, axis=0), (yc @ b_h1_a) / den_y
                res0 = b_h0_a - (a0[None, :] + b0[None, :] * yc[:, None])
                res1 = b_h1_a - (a1[None, :] + b1[None, :] * yc[:, None])
                nl_rms = float(np.sqrt(np.mean(res_f**2)))
                nl_corr = (
                    float(np.corrcoef(res0.ravel(), res1.ravel())[0, 1]) if min(res0.std(), res1.std()) > 1e-4 else 0.0
                )
                band_trajs = b_all_a if (nl_corr >= 0.70 and nl_rms >= 0.06 * pitch) else lin_bands
                span_um = float(max(np.percentile(bt, 98) - np.percentile(bt, 2) for bt in band_trajs))

    thresh_um = float(min_pitch_frac) * y_pitch
    active = (mode == "on" and half_corr >= 0.45 and span_um >= 1.5) or (
        mode == "auto" and span_um >= thresh_um and half_corr >= 0.60 and span_um >= 2.2 * half_diff_rms
    )

    sigma_k = max(1.0 * pitch, 20.0)
    gain_alpha = 1.0

    def _eval_band_disp(bi: int, offset: float = 0.0) -> np.ndarray:
        if not (nonrigid and band_centers is not None and band_trajs is not None):
            return np.full(n_ch, float(rigid_traj[bi] - offset), dtype=np.float64)
        vals = band_trajs[:, bi] - offset
        disp = np.interp(y_coords, band_centers, vals)
        slope_y = float((vals[-1] - vals[0]) / max(float(band_centers[-1] - band_centers[0]), 1.0))
        lo_m = y_coords < band_centers[0]
        if np.any(lo_m):
            disp[lo_m] = vals[0] + slope_y * (y_coords[lo_m] - band_centers[0])
        hi_m = y_coords > band_centers[-1]
        if np.any(hi_m):
            disp[hi_m] = vals[-1] + slope_y * (y_coords[hi_m] - band_centers[-1])
        return disp

    # 3) Closed-loop zero-residual GPU motion gain calibration (auto-corrects CoM/Kriging shrinkage on short probes!)
    if active and n_t >= 6 and float(np.ptp(rigid_traj)) >= 0.15 * pitch:
        ptp0 = float(np.ptp(rigid_traj))
        alpha_cap = min(2.8, max(1.0, 0.50 * y_span / max(ptp0, 1e-6)))
        if alpha_cap > 1.08:
            if ks4_drift_align:
                n_pick = min(48, max(24 if n_ch <= 64 else 16, n_t // 40), n_t)
            else:
                n_pick = min(24 if n_ch <= 64 else 16, n_t)
            pick_bins = np.sort(np.argsort(rigid_traj)[np.linspace(0, n_t - 1, n_pick, dtype=int)])
            med0 = float(np.median(rigid_traj))
            block_d0 = rigid_traj[pick_bins] - med0
            if float(np.std(block_d0)) > 1e-3:
                blocks_z = []
                block_disp = []
                for bi in pick_bins:
                    s_b = int(round(t_edges[bi] * fs))
                    e_b = min(n_samp, int(round(t_edges[bi + 1] * fs)))
                    blocks_z.append(zca[s_b:e_b])
                    block_disp.append(_eval_band_disp(bi, med0))
                t_edges_sub = np.arange(n_pick + 1, dtype=np.float64)

                def _eval_alpha(alpha: float):
                    ts_l, ys_l, as_l = [], [], []
                    for idx_b in range(n_pick):
                        zb = blocks_z[idx_b]
                        if len(zb) < 64:
                            continue
                        if alpha > 1e-5:
                            K_b = _kriging_kernel(coords, alpha * block_disp[idx_b], sigma_k)
                            Kg_b = torch.from_numpy(K_b).to(device)
                            zw_g = torch.from_numpy(zb).to(device) @ Kg_b
                        else:
                            zw_g = torch.from_numpy(zb).to(device)
                        tb_ev, yb_ev, ab_ev = _harvest_block_landmarks(
                            zw_g, 0.0, interior_only=has_interior, cap_rate=600.0
                        )
                        if len(tb_ev):
                            ts_l.append(np.full(len(tb_ev), idx_b + 0.5, dtype=np.float64))
                            ys_l.append(yb_ev)
                            as_l.append(ab_ev)
                    if not ts_l:
                        return None
                    ts_all = np.concatenate(ts_l)
                    ys_all = np.concatenate(ys_l)
                    as_all = np.concatenate(as_l)
                    if len(ts_all) < max(120, 10 * n_pick):
                        return None
                    h_sub = _build_hist_for_dt(ts_all, ys_all, as_all, t_edges_sub, None)
                    d_res = _align_hist(h_sub)
                    slope = float(np.polyfit(block_d0, d_res, 1)[0])
                    return dict(alpha=float(alpha), slope=slope, res_ptp=float(np.ptp(d_res)))

                # Fast 1-pass exit for tall probes (alpha=1.0 already leaves near-zero residual!)
                # Lower slope gate (0.09 vs 0.18) catches large 30-40um step jumps with ~13% CoM
                # shrinkage (e.g. 4um residual on a 30um step!) while keeping strict secant verification.
                r1 = _eval_alpha(1.0)
                if r1 is not None and r1["slope"] > 0.09 and r1["res_ptp"] >= 0.14 * pitch:
                    r0 = _eval_alpha(0.0)
                    if (
                        r0 is not None
                        and r0["slope"] >= 0.30
                        and (r0["slope"] - r1["slope"]) >= 0.12 * r0["slope"]
                        and r1["slope"] > 0.09 * r0["slope"]
                    ):
                        s0, s1 = r0["slope"], r1["slope"]
                        a2 = float(np.clip(s0 / (s0 - s1), 1.0, alpha_cap))
                        r2 = _eval_alpha(a2)
                        if r2 is not None:
                            best = r2
                            if abs(r2["slope"]) > 0.08 * s0 and abs(r2["slope"] - s1) > 1e-4 and abs(a2 - 1.0) > 0.05:
                                a3 = float(np.clip(a2 - r2["slope"] * (a2 - 1.0) / (r2["slope"] - s1), 1.0, alpha_cap))
                                if abs(a3 - a2) >= 0.05:
                                    r3 = _eval_alpha(a3)
                                    if r3 is not None and abs(r3["slope"]) < abs(best["slope"]):
                                        best = r3
                            if best["alpha"] > 1.05 and abs(best["slope"]) < 0.55 * abs(s1):
                                gain_alpha = float(best["alpha"])
                                rigid_traj = (rigid_traj - med0) * gain_alpha
                                rigid_traj -= float(np.median(rigid_traj))
                                if nonrigid and band_trajs is not None:
                                    band_trajs = (band_trajs - med0) * gain_alpha
                                    band_trajs -= float(np.median(band_trajs))
                                    span_um = float(
                                        max(np.percentile(bt, 98) - np.percentile(bt, 2) for bt in band_trajs)
                                    )
                                else:
                                    span_um = float(np.percentile(rigid_traj, 98) - np.percentile(rigid_traj, 2))

    zca_warped = None
    zca_warped_path = None
    zca_unwarped = None
    zca_unwarped_path = None
    if active:
        if keep_unwarped:
            # Zero-copy unwarped preservation: leave original `zca` untouched as zca_raw and write
            # warped output ONCE into `zca_warped` (halves total I/O vs copy-then-warp-in-place!).
            zca_warped, zca_warped_path, _ = alloc_zca_buffer(
                n_samp,
                n_ch,
                force_f16=isinstance(zca, CompactF16Array),
                ram_f16_limit_gb=7.5,
                f32_to_f16_gb=6.0,
                tag="zca_warp",
            )
            dst_arr = zca_warped
            dst_is_f16 = isinstance(dst_arr, CompactF16Array)
        else:
            dst_arr = zca
            dst_is_f16 = isinstance(dst_arr, CompactF16Array)

        # Precompute K_ss^{-1} ONCE on GPU + batched Polar ZCA eigh + coalesced async 65536-sample slabs!
        pos_f64 = coords.astype(np.float64)
        d_ss_w = cdist(pos_f64, pos_f64)
        K_ss_w = np.exp(-((d_ss_w / sigma_k) ** 2))
        K_ss_w[np.diag_indices(n_ch)] += 1e-4
        K_ss_inv_g = torch.from_numpy(np.linalg.inv(K_ss_w)).to(device=device, dtype=torch.float64)
        pos_g = torch.from_numpy(pos_f64).to(device=device, dtype=torch.float64)
        inv_sig2_g = 1.0 / float(sigma_k * sigma_k)
        eye_f32_g = torch.eye(n_ch, device=device, dtype=torch.float32)
        polar_eps_f = float(drift_polar_eps)
        polar_disp_thr = 0.35 * float(y_pitch)

        def _kriging_kernels_batch_gpu(disp_batch_np: np.ndarray) -> torch.Tensor:
            """Compute [M, C_src, C_tgt] float32 Polar-ZCA Kriging kernels in one batched GPU pass (exact float64)."""
            M_b = len(disp_batch_np)
            dy_g = torch.from_numpy(np.ascontiguousarray(disp_batch_np, dtype=np.float64)).to(device)  # [M, C]
            tgt_g = pos_g.unsqueeze(0).expand(M_b, -1, -1).clone()
            tgt_g[:, :, 1] += dy_g
            diff_g = tgt_g.unsqueeze(2) - pos_g.unsqueeze(0).unsqueeze(1)  # [M, C_tgt, C_src, 2]
            d2_g = (diff_g * diff_g).sum(dim=3)
            K_ts_g = torch.exp(-d2_g * inv_sig2_g)  # [M, C_tgt, C_src]
            W_g = torch.matmul(K_ss_inv_g.unsqueeze(0), K_ts_g.transpose(1, 2))  # [M, C_src, C_tgt] float64
            inside = (tgt_g[:, :, 1] >= y_min - 1e-3) & (tgt_g[:, :, 1] <= y_max + 1e-3)
            # 1) Column-normalize raw Kriging kernel FIRST (exact match to _kriging_kernel before Polar-ZCA!)
            col_norm0 = torch.sqrt(torch.sum(W_g * W_g, dim=1).clamp_min(1e-6))
            denom0 = torch.where(inside, col_norm0, col_norm0.clamp_min(0.55))
            W_g = W_g / denom0.unsqueeze(1)
            # 2) Polar-ZCA spatial covariance restoration on column-normalized K (gated on |disp| >= 0.35*y_pitch)
            if polar_eps_f > 0.0:
                max_d = np.max(np.abs(disp_batch_np), axis=1)
                p_idx = np.flatnonzero(max_d >= polar_disp_thr)
                if len(p_idx) > 0:
                    p_idx_g = torch.from_numpy(p_idx.astype(np.int64)).to(device)
                    Wp = W_g[p_idx_g]
                    Gp = torch.bmm(Wp.transpose(1, 2), Wp)
                    evals_g, evecs_g = torch.linalg.eigh(Gp)
                    inv_sq = torch.rsqrt(evals_g.clamp_min(0.0) + polar_eps_f)
                    Wp_out = torch.bmm(torch.bmm(Wp, evecs_g) * inv_sq.unsqueeze(1), evecs_g.transpose(1, 2))
                    cn_p = torch.sqrt(torch.sum(Wp_out * Wp_out, dim=1).clamp_min(1e-6))
                    dn_p = torch.where(inside[p_idx_g], cn_p, cn_p.clamp_min(0.55))
                    W_g[p_idx_g] = Wp_out / dn_p.unsqueeze(1)
            K_out = W_g.float()
            zero_m = np.max(np.abs(disp_batch_np), axis=1) < 1e-5
            if np.any(zero_m):
                K_out[torch.from_numpy(np.flatnonzero(zero_m).astype(np.int64)).to(device)] = eye_f32_g
            return K_out

        disps = [_eval_band_disp(bi, 0.0) for bi in range(n_t)]
        jump_thr = 0.35 * pitch
        # Build list of (s, e, bin_s, bin_e, d_s, d_e, is_id) sub-ranges split to <= 65536 samples
        warp_items: list[tuple[int, int, int, int, np.ndarray, np.ndarray, bool]] = []
        for bi in range(n_t):
            s = int(round(t_edges[bi] * fs))
            e = min(n_samp, int(round(t_edges[bi + 1] * fs)))
            if e <= s:
                continue
            d_cur = disps[bi]
            d_prv = disps[bi - 1] if bi > 0 else d_cur
            d_nxt = disps[bi + 1] if bi + 1 < n_t else d_cur
            d_s = 0.5 * (d_prv + d_cur) if (bi > 0 and float(np.max(np.abs(d_cur - d_prv))) <= jump_thr) else d_cur
            d_e = (
                0.5 * (d_cur + d_nxt) if (bi + 1 < n_t and float(np.max(np.abs(d_nxt - d_cur))) <= jump_thr) else d_cur
            )
            is_id = bool(float(np.max(np.abs(d_s))) < 0.20 and float(np.max(np.abs(d_e))) < 0.20)
            for cs in range(s, e, 65536):
                ce = min(e, cs + 65536)
                warp_items.append((cs, ce, s, e, d_s, d_e, is_id))

        # Coalesce adjacent items into contiguous ~65536-sample I/O slabs (cuts 2400 tiny reads/writes to ~550!)
        slabs: list[tuple[int, int, list[tuple[int, int, int, int, np.ndarray, np.ndarray, bool]]]] = []
        idx_w = 0
        while idx_w < len(warp_items):
            sl_s = warp_items[idx_w][0]
            sl_e = warp_items[idx_w][1]
            sl_items = [warp_items[idx_w]]
            idx_w += 1
            while idx_w < len(warp_items) and warp_items[idx_w][0] == sl_e and (warp_items[idx_w][1] - sl_s) <= 65536:
                sl_e = warp_items[idx_w][1]
                sl_items.append(warp_items[idx_w])
                idx_w += 1
            if (not keep_unwarped) and all(it[6] for it in sl_items):
                continue
            slabs.append((sl_s, sl_e, sl_items))

        src_is_f16 = isinstance(zca, CompactF16Array)

        def _write_warp_slab(s0_: int, e0_: int, arr_out: np.ndarray) -> None:
            if dst_is_f16:
                dst_arr._data[s0_:e0_] = arr_out
            else:
                dst_arr[s0_:e0_] = arr_out

        # Process slabs in groups of 8 (~520k samples) so batched GPU eigh amortizes kernel compute with <40MB VRAM
        use_async_wr = bool(keep_unwarped)
        fut_wr = None
        spans = ((s, e) for s, e, _ in slabs)
        with zca_blocks(zca, spans, "warp") as blocks, ThreadPoolExecutor(max_workers=1) as wr_pool:
            for g0 in track(log_fn, range(0, len(slabs), 8), "Register drift", 0.18):
                g1 = min(len(slabs), g0 + 8)
                # Deduplicate & batch-compute all unique Kriging kernels for this group of 8 slabs
                uniq_d: list[np.ndarray] = []
                item_kmap: dict[tuple[int, int], tuple[int, int]] = {}
                for si_loc in range(g0, g1):
                    _, _, sl_items = slabs[si_loc]
                    for ii_loc, it in enumerate(sl_items):
                        if it[6]:
                            continue
                        d_s_, d_e_ = it[4], it[5]
                        ks_i = -1
                        for qi, qd in enumerate(uniq_d):
                            if float(np.max(np.abs(d_s_ - qd))) < 1e-4:
                                ks_i = qi
                                break
                        if ks_i < 0:
                            ks_i = len(uniq_d)
                            uniq_d.append(d_s_)
                        ke_i = -1
                        for qi, qd in enumerate(uniq_d):
                            if float(np.max(np.abs(d_e_ - qd))) < 1e-4:
                                ke_i = qi
                                break
                        if ke_i < 0:
                            ke_i = len(uniq_d)
                            uniq_d.append(d_e_)
                        item_kmap[(si_loc, ii_loc)] = (ks_i, ke_i)
                K_grp = _kriging_kernels_batch_gpu(np.stack(uniq_d, axis=0)) if uniq_d else None

                for si_loc in range(g0, g1):
                    sl_s, sl_e, sl_items = slabs[si_loc]
                    raw_slab = next(blocks)

                    if all(it[6] for it in sl_items):
                        # A queued writer must not retain a view into a reusable read buffer.
                        out_np = raw_slab.astype(np.float16 if dst_is_f16 else np.float32, copy=use_async_wr)
                    else:
                        xg_slab = torch.from_numpy(raw_slab).to(device, non_blocking=True)
                        if src_is_f16:
                            xg_slab = xg_slab.float()
                        out_slab_g = torch.empty_like(xg_slab)
                        for ii_loc, (cs, ce, bs_o, be_o, _, _, is_id) in enumerate(sl_items):
                            rs, re = cs - sl_s, ce - sl_s
                            if is_id:
                                out_slab_g[rs:re] = xg_slab[rs:re]
                            else:
                                ks_i, ke_i = item_kmap[(si_loc, ii_loc)]
                                Ks_g = K_grp[ks_i]
                                if ks_i == ke_i:
                                    out_slab_g[rs:re] = xg_slab[rs:re] @ Ks_g
                                else:
                                    Kd_g = K_grp[ke_i] - Ks_g
                                    span_f = max(be_o - bs_o, 1)
                                    mix = (
                                        torch.arange(cs - bs_o, ce - bs_o, device=device, dtype=torch.float32)
                                        / float(span_f)
                                    ).unsqueeze(1)
                                    out_slab_g[rs:re] = (xg_slab[rs:re] @ Ks_g) + (xg_slab[rs:re] @ Kd_g) * mix
                        out_np = (out_slab_g.half() if dst_is_f16 else out_slab_g).cpu().numpy()
                        del xg_slab, out_slab_g
                    del raw_slab

                    if use_async_wr:
                        if fut_wr is not None:
                            fut_wr.result()
                        fut_wr = wr_pool.submit(_write_warp_slab, sl_s, sl_e, out_np)
                    else:
                        _write_warp_slab(sl_s, sl_e, out_np)
                del K_grp
            if fut_wr is not None:
                fut_wr.result()
        del K_ss_inv_g, pos_g, eye_f32_g
        if isinstance(dst_arr, CompactF16Array):
            dst_arr.flush()

    dt = time.perf_counter() - t0
    info = dict(
        active=bool(active),
        nonrigid=bool(nonrigid),
        polar_eps=float(drift_polar_eps),
        span_um=round(span_um, 2),
        gain_alpha=round(gain_alpha, 3),
        dt_bin_s=float(dt_bin),
        half_corr=round(half_corr, 3),
        half_noise_um=round(half_diff_rms, 2),
        pitch=round(pitch, 1),
        y_pitch=round(y_pitch, 1),
        n_landmarks=int(len(ev_t)),
        t_edges=[round(float(v), 3) for v in t_edges],
        rigid_traj=[round(float(v), 3) for v in rigid_traj],
        band_centers=[round(float(v), 2) for v in band_centers] if (nonrigid and band_centers is not None) else None,
        band_trajs=[[round(float(v), 3) for v in bt] for bt in band_trajs]
        if (nonrigid and band_trajs is not None)
        else None,
        seconds=dt,
    )
    if keep_unwarped:
        info["_zca_warped"] = zca_warped
        info["_zca_warped_path"] = zca_warped_path
        info["_zca_unwarped"] = zca_unwarped
        info["_zca_unwarped_path"] = zca_unwarped_path
    if log_fn:
        log_fn(
            f"  [Stage 1b] Drift check done in {dt:.2f}s | active={active} (nonrigid={nonrigid}, dt={dt_bin:g}s, gain={gain_alpha:.2f}x) | "
            f"span={span_um:.1f}um (thr={thresh_um:.1f}um, half_r={half_corr:.2f}, landmarks={len(ev_t):,})"
        )
    return info
