"""Bandpass filtering and spatial whitening for the detector and sorter."""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import numpy as np
import torch
from scipy.spatial.distance import cdist

from .buffers import CompactF16Array, alloc_zca_buffer
from .progress import track


def estimate_probe_pitch(coords: np.ndarray) -> float:
    """Estimate vertical/nearest-neighbor electrode pitch in micrometers."""
    coords = np.asarray(coords, dtype=np.float64)
    if len(coords) < 2:
        return 20.0
    d = cdist(coords, coords)
    np.fill_diagonal(d, np.inf)
    nn = d.min(axis=1)
    # Also check vertical step if multi-column
    ys = np.unique(np.round(coords[:, 1], 1))
    if len(ys) >= 2:
        dy = float(np.median(np.diff(ys)))
        if dy > 1.0:
            return float(max(dy, min(float(np.median(nn)), 2.0 * dy)))
    return float(max(float(np.median(nn)), 5.0))


def compute_local_zca_matrix(
    samples: np.ndarray,
    coords: np.ndarray,
    k_neighbors: int = 32,
    eps: float = 1e-2,
) -> np.ndarray:
    """Local k-nearest-neighbor ZCA spatial whitening matrix W [C, C].
    Automatically eliminates even/odd ADC checkerboard common-mode noise and
    heterogeneous channel gains without fragile CAR switches.
    """
    n_ch = samples.shape[1]
    x = np.asarray(samples, dtype=np.float64)
    x = x - np.median(x, axis=0, keepdims=True)
    cov = (x.T @ x) / max(len(x) - 1, 1)
    diag = np.maximum(np.diag(cov), 1e-6)
    dmat = cdist(coords, coords)
    k = min(int(k_neighbors), n_ch)
    W = np.zeros((n_ch, n_ch), dtype=np.float32)

    nbrs_all = np.argsort(dmat, axis=1)[:, :k]  # [C, k]
    sub_covs = cov[nbrs_all[:, :, None], nbrs_all[:, None, :]].copy()  # [C, k, k]
    regs = float(eps) * np.median(diag[nbrs_all], axis=1)  # [C]
    diag_k = np.arange(k)
    sub_covs[:, diag_k, diag_k] += regs[:, None]
    evals, evecs = np.linalg.eigh(sub_covs)  # [C, k], [C, k, k]
    inv_sqrt = 1.0 / np.sqrt(np.maximum(evals, regs[:, None]))
    ar_c = np.arange(n_ch)
    loc_idx = (nbrs_all == ar_c[:, None]).argmax(axis=1)
    v_loc = evecs[ar_c, loc_idx, :]  # [C, k]
    rows = np.einsum("ck,cjk->cj", v_loc * inv_sqrt, evecs)  # [C, k]
    W[nbrs_all, ar_c[:, None]] = rows.astype(np.float32)
    return W


def _build_smooth_car_plan(
    coords: np.ndarray, band_size: int = 64, even_odd: bool = False
) -> tuple[list[np.ndarray], np.ndarray]:
    """Build C^0 smooth depth-banded median CAR groups & interpolation weights [B, C].
    When `even_odd=True`, builds separate depth bands for even and odd channel indices to cancel
    Neuropixels 1.0 even/odd ADC checkerboard common-mode noise without touching local spikes."""
    n_ch = len(coords)
    sub_groups = (
        [np.arange(0, n_ch, 2, dtype=np.int64), np.arange(1, n_ch, 2, dtype=np.int64)]
        if (even_odd and n_ch >= 16)
        else [np.arange(n_ch, dtype=np.int64)]
    )
    bands: list[np.ndarray] = []
    w_rows: list[np.ndarray] = []
    eff_band = max(16, band_size // 2) if even_odd else band_size
    for g_ids in sub_groups:
        if len(g_ids) == 0:
            continue
        if len(g_ids) <= (eff_band * 3) // 2:
            bands.append(g_ids)
            row = np.zeros(n_ch, dtype=np.float32)
            row[g_ids] = 1.0
            w_rows.append(row)
            continue
        order = g_ids[np.argsort(coords[g_ids, 1], kind="stable")]
        n_b = max(2, int(round(len(order) / eff_band)))
        sub_b = [np.asarray(b, dtype=np.int64) for b in np.array_split(order, n_b)]
        centers = np.array([float(np.median(coords[b, 1])) for b in sub_b], dtype=np.float64)
        local_w = np.zeros((n_b, n_ch), dtype=np.float32)
        for c in order:
            yc = float(coords[c, 1])
            if yc <= centers[0]:
                local_w[0, c] = 1.0
            elif yc >= centers[-1]:
                local_w[-1, c] = 1.0
            else:
                hi = int(np.searchsorted(centers, yc, side="right"))
                lo = hi - 1
                t = float((yc - centers[lo]) / max(centers[hi] - centers[lo], 1e-8))
                local_w[lo, c] = 1.0 - t
                local_w[hi, c] = t
        bands.extend(sub_b)
        w_rows.extend(local_w)
    return bands, np.ascontiguousarray(np.vstack(w_rows), dtype=np.float32)


def _apply_smooth_car_np(x: np.ndarray, bands: list[np.ndarray], W_car: np.ndarray) -> np.ndarray:
    if len(bands) == 1 and len(bands[0]) == x.shape[1]:
        return x - np.median(x, axis=1, keepdims=True)
    meds = np.column_stack([np.median(x[:, b], axis=1) for b in bands]).astype(np.float32)
    return x - meds @ W_car


def _apply_smooth_car_gpu(x_g: torch.Tensor, bands_g: list[torch.Tensor], W_car_g: torch.Tensor) -> torch.Tensor:
    if len(bands_g) == 1 and len(bands_g[0]) == x_g.shape[1]:
        return x_g - x_g.median(dim=1, keepdim=True).values
    meds = torch.stack([x_g[:, b].median(dim=1).values for b in bands_g], dim=1)
    return x_g - meds @ W_car_g


@torch.inference_mode()
def gpu_bandpass_and_zca(
    read_chunk_fn: Callable[[int, int], np.ndarray],
    n_samples: int,
    n_channels: int,
    fs: float,
    coords: np.ndarray,
    *,
    low_hz: float = 300.0,
    high_hz: float = 5000.0,
    order: int = 5,
    zca_k: int = 32,
    zca_eps: float = 1e-2,
    adaptive_car: str = "off",
    det_input_mode: str = "zca",
    det_zca_eps: float = 0.0,
    gain_to_uV: float = 1.0,
    device: torch.device = torch.device("cuda"),
    log_fn: Callable[[str], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Two-pass streaming GPU zero-phase Butterworth bandpass + local k-NN ZCA whitening.

    Pass 1 (~0.5s): Filter 24 strided 2-second calibration blocks to estimate robust per-channel
    median/MAD and the local k=32 ZCA matrix W.
    Pass 2 (~2-4s): Stream the full recording in overlap-add FFT chunks on GPU, apply
    exact zero-phase 5th-order Butterworth |H(f)|^2, robust-scale, multiply by W, and normalize
    each ZCA channel to exact unit MAD=1.0.
    """
    t0 = time.perf_counter()
    pad = 1024
    chunk_len = 131072  # ~4.37s @ 30 kHz

    def _fft_filter_gpu(raw_tc: np.ndarray, freq_resp_cache: dict) -> torch.Tensor:
        # raw_tc: [L, C] float32 -> returns [L, C] float32 on GPU
        L = raw_tc.shape[0]
        n_fft = 1 << (L - 1).bit_length()
        resp = freq_resp_cache.get(n_fft)
        if resp is None:
            freqs = torch.fft.rfftfreq(n_fft, d=1.0 / fs, device=device, dtype=torch.float32)
            f_safe = freqs.clamp_min(1e-3)
            # Exact squared magnitude of Butterworth bandpass (matches sosfiltfilt zero-phase response)
            hp = 1.0 / (1.0 + (low_hz / f_safe) ** (2 * order))
            hp[0] = 0.0
            lp = 1.0 / (1.0 + (f_safe / high_hz) ** (2 * order))
            resp = (hp * lp).unsqueeze(1)  # [F, 1]
            freq_resp_cache[n_fft] = resp
        arr_in = raw_tc if (raw_tc.flags.c_contiguous and raw_tc.flags.writeable) else np.array(raw_tc, copy=True)
        x = torch.from_numpy(arr_in).to(device, non_blocking=True)
        if x.dtype != torch.float32:
            x = x.float()
        if gain_to_uV != 1.0:
            x = x * float(gain_to_uV)
        # Subtract chunk DC to avoid edge ringing
        x = x - x.mean(dim=0, keepdim=True)
        # Reflect-pad to n_fft if needed
        if n_fft > L:
            x_pad = torch.zeros((n_fft, x.shape[1]), device=device, dtype=torch.float32)
            x_pad[:L] = x
            X = torch.fft.rfft(x_pad, dim=0)
            y = torch.fft.irfft(X * resp, n=n_fft, dim=0)[:L]
        else:
            X = torch.fft.rfft(x, dim=0)
            y = torch.fft.irfft(X * resp, n=n_fft, dim=0)
        return y

    resp_cache: dict[int, torch.Tensor] = {}

    # --- Pass 1: Calibration on 20 strided blocks (~48k samples) ---
    n_cal_blocks = min(20, max(4, n_samples // 60000))
    blk_len = min(4096, max(1024, n_samples // max(n_cal_blocks, 1)))
    starts = np.linspace(0, max(0, n_samples - blk_len), n_cal_blocks, dtype=np.int64)
    cal_parts = []
    for s in starts:
        s0 = max(0, int(s) - pad)
        s1 = min(n_samples, int(s) + blk_len + pad)
        raw_blk = read_chunk_fn(s0, s1)
        filt_blk = _fft_filter_gpu(raw_blk, resp_cache)
        lo = int(s) - s0
        cal_parts.append(filt_blk[lo : lo + blk_len].cpu().numpy())
    cal_bp = np.concatenate(cal_parts, axis=0)  # [~48k..80k, C]
    if len(cal_bp) > 50000:
        cal_bp = cal_bp[np.linspace(0, len(cal_bp) - 1, 50000, dtype=int)]

    # Optional distant-pair gated Adaptive Smooth-Banded (+ Even/Odd checkerboard) Median CAR
    car_mode = "off"
    car_bands: list[np.ndarray] | None = None
    car_W: np.ndarray | None = None
    car_far_corr = 0.0
    car_mad_ratio = 1.0
    use_adap_car = (str(adaptive_car).lower() == "auto") or (
        str(det_input_mode).lower() == "bp" and str(adaptive_car).lower() != "off_force"
    )
    if use_adap_car and n_channels >= 4:
        dmat_c = cdist(coords, coords)
        if n_channels > 96:
            far_m = (dmat_c >= 60.0) & (dmat_c <= 450.0)
            if not np.any(far_m):
                far_m = dmat_c >= 60.0
        else:
            pos_d = dmat_c[dmat_c > 0]
            far_m = dmat_c >= (max(60.0, float(np.quantile(pos_d, 0.60))) if len(pos_d) else 60.0)
        if not np.any(far_m):
            far_m = ~np.eye(n_channels, dtype=bool)
        off_m = ~np.eye(n_channels, dtype=bool)
        with np.errstate(divide="ignore", invalid="ignore"):
            c0 = np.corrcoef(cal_bp[::4].T)
        car_far_corr = float(np.nanmedian(c0[far_m])) if np.any(far_m) else 0.0
        all_c0 = float(np.nanmedian(c0[off_m])) if np.any(off_m) else 0.0
        b_sm, w_sm = _build_smooth_car_plan(coords, band_size=64, even_odd=False)
        mr0 = np.median(np.abs(cal_bp - np.median(cal_bp, axis=0)), axis=0)
        cal_sm = _apply_smooth_car_np(cal_bp, b_sm, w_sm)
        mc_sm = np.median(np.abs(cal_sm - np.median(cal_sm, axis=0)), axis=0)
        car_mad_ratio = float(np.median(mc_sm / np.maximum(mr0, 1e-8)))
        trig_sm = (n_channels >= 16 and car_far_corr >= 0.10 and car_mad_ratio <= 0.92) or (
            4 <= n_channels < 16 and all_c0 >= 0.60 and car_mad_ratio <= 0.55
        )
        cal_bp_orig = cal_bp
        mc_cur = mr0
        if trig_sm:
            car_mode = "smooth"
            car_bands, car_W = b_sm, w_sm
            cal_bp = cal_sm
            mc_cur = mc_sm
        # Check for residual (or pure) even/odd ADC checkerboard common-mode noise (e.g. Neuropixels 1.0 NYU37!)
        if n_channels >= 16:
            if trig_sm:
                with np.errstate(divide="ignore", invalid="ignore"):
                    c_cur = np.corrcoef(cal_sm[::4].T)
            else:
                c_cur = c0
            far_abs_cur = float(np.nanmedian(np.abs(c_cur[far_m])))
            if far_abs_cur >= 0.10:
                b_eo, w_eo = _build_smooth_car_plan(coords, band_size=64, even_odd=True)
                cal_eo = _apply_smooth_car_np(cal_bp_orig, b_eo, w_eo)
                mc_eo = np.median(np.abs(cal_eo - np.median(cal_eo, axis=0)), axis=0)
                eo_rat = float(np.median(mc_eo / np.maximum(mc_cur, 1e-8)))
                if eo_rat <= 0.92:
                    car_mode = "smooth_eo"
                    car_bands, car_W = b_eo, w_eo
                    cal_bp = cal_eo
                    car_mad_ratio = float(np.median(mc_eo / np.maximum(mr0, 1e-8)))

    bp_med = np.median(cal_bp, axis=0).astype(np.float32)
    bp_sc = np.maximum(np.median(np.abs(cal_bp - bp_med), axis=0) * 1.4826, 1e-6).astype(np.float32)
    cal_bp_n = (cal_bp - bp_med) / bp_sc

    # Compute local k=32 ZCA matrix W
    W = compute_local_zca_matrix(cal_bp_n, coords, k_neighbors=zca_k, eps=zca_eps)
    cal_zca = cal_bp_n @ W
    z_med = np.median(cal_zca, axis=0).astype(np.float32)
    z_sc = np.maximum(np.median(np.abs(cal_zca - z_med), axis=0) * 1.4826, 1e-6).astype(np.float32)
    # Fold post-ZCA scale directly into W_eff so Pass 2 is one fused GEMM!
    W_eff = (W / z_sc[None, :]).astype(np.float32)
    z_bias = (z_med / z_sc).astype(np.float32)

    # Diagnostics: residual correlation after ZCA
    cal_zca_n = cal_bp_n @ W_eff - z_bias
    with np.errstate(divide="ignore", invalid="ignore"):
        corr_after = np.corrcoef(cal_zca_n[::4].T)

    def residual_correlation(offset):
        # Constant channels have no defined correlation. Ignore only those pairs.
        correlations = np.abs(np.diag(corr_after, offset))
        valid = correlations[np.isfinite(correlations)]
        return float(np.median(valid)) if valid.size else 0.0

    diag1, diag2 = residual_correlation(1), residual_correlation(2)

    # Zero-RAM Stage-2 Detector projection M_det [C, C] (~64-576 KB):
    # - det_input_mode=="bp": exact inverse pinv(W_eff) recovers native BP(+Adaptive-CAR)+MAD (corr=1.00000!)
    # - det_zca_eps > zca_eps: gentle-ZCA projection
    M_det = None
    b_det = None
    if str(det_input_mode).lower() == "bp":
        M_raw = np.linalg.pinv(W_eff.astype(np.float64), rcond=1e-3).astype(np.float32)
        cal_m = cal_zca_n @ M_raw
        m_med = np.median(cal_m, axis=0).astype(np.float32)
        m_sc = np.maximum(np.median(np.abs(cal_m - m_med), axis=0) * 1.4826, 1e-6).astype(np.float32)
        M_det = (M_raw / m_sc[None, :]).astype(np.float32)
        b_det = (-m_med / m_sc).astype(np.float32)
    elif det_zca_eps is not None and float(det_zca_eps) > float(zca_eps) + 1e-6:
        W_det = compute_local_zca_matrix(cal_bp_n, coords, k_neighbors=zca_k, eps=float(det_zca_eps))
        cal_det = cal_bp_n @ W_det
        d_med = np.median(cal_det, axis=0).astype(np.float32)
        d_sc = np.maximum(np.median(np.abs(cal_det - d_med), axis=0) * 1.4826, 1e-6).astype(np.float32)
        W_det_eff = (W_det / d_sc[None, :]).astype(np.float64)
        M_raw = (np.linalg.pinv(W_eff.astype(np.float64), rcond=1e-3) @ W_det_eff).astype(np.float32)
        cal_m = cal_zca_n @ M_raw
        m_med = np.median(cal_m, axis=0).astype(np.float32)
        m_sc = np.maximum(np.median(np.abs(cal_m - m_med), axis=0) * 1.4826, 1e-6).astype(np.float32)
        M_det = (M_raw / m_sc[None, :]).astype(np.float32)
        b_det = (-m_med / m_sc).astype(np.float32)

    # --- Pass 2: Full-recording streaming GPU bandpass (+ Adaptive CAR) + ZCA (+ free pre-ZCA landmarks!) ---
    zca_out, zca_memmap_path, zca_store_tag = alloc_zca_buffer(n_samples, n_channels, tag="zca_work")
    bp_med_g = torch.from_numpy(bp_med).to(device)
    bp_inv_g = torch.from_numpy(1.0 / bp_sc).to(device)
    W_g = torch.from_numpy(W_eff).to(device)
    zb_g = torch.from_numpy(z_bias).to(device)
    car_bands_g = [torch.from_numpy(b).to(device) for b in car_bands] if car_bands is not None else None
    car_W_g = torch.from_numpy(car_W).to(device) if car_W is not None else None

    # Precompute neighborhood for smooth pre-ZCA extracellular CoM landmark harvesting (zero extra pass!)
    pitch_lm = estimate_probe_pitch(coords)
    y_coords_lm = coords[:, 1].astype(np.float64)
    dmat_lm = cdist(coords, coords)
    k_com_lm = min(8, n_channels)
    nbrs_lm = np.argsort(dmat_lm, axis=1)[:, :k_com_lm]
    nbrs_ok_lm = dmat_lm[np.arange(n_channels)[:, None], nbrs_lm] <= max(2.8 * pitch_lm, 60.0)
    lm_t_parts, lm_y_parts, lm_a_parts, lm_c_parts = [], [], [], []
    use_car_lm = n_channels >= 32
    lm_cap_rate = min(2400.0, max(450.0, 4.0 * float(n_channels)))
    use_f16_store = isinstance(zca_out, CompactF16Array)

    chunk_ranges = [(s, min(n_samples, s + chunk_len)) for s in range(0, n_samples, chunk_len)]

    def _read_padded(s_: int, e_: int) -> tuple[int, np.ndarray]:
        s0_ = max(0, s_ - pad)
        e0_ = min(n_samples, e_ + pad)
        raw_c = read_chunk_fn(s0_, e0_)
        if not (raw_c.flags.c_contiguous and raw_c.flags.writeable):
            raw_c = np.array(raw_c, copy=True)
        return s0_, raw_c

    def _write_zca_chunk(s_: int, e_: int, arr_np: np.ndarray) -> None:
        if use_f16_store:
            zca_out._data[s_:e_] = arr_np
        else:
            zca_out[s_:e_] = arr_np

    use_async_wr1 = bool(len(chunk_ranges) > 1)
    with ThreadPoolExecutor(max_workers=1) as rd_pool, ThreadPoolExecutor(max_workers=1) as wr_pool:
        fut_rd = rd_pool.submit(_read_padded, chunk_ranges[0][0], chunk_ranges[0][1]) if chunk_ranges else None
        fut_wr = None
        for ci_r, (s, e) in enumerate(track(log_fn, chunk_ranges, "ZCA blocks", 0.06)):
            s0, raw_blk = fut_rd.result()
            if ci_r + 1 < len(chunk_ranges):
                ns, ne = chunk_ranges[ci_r + 1]
                fut_rd = rd_pool.submit(_read_padded, ns, ne)
            filt_g = _fft_filter_gpu(raw_blk, resp_cache)
            lo = s - s0
            core_g = filt_g[lo : lo + (e - s)]
            if car_bands_g is not None and car_W_g is not None:
                core_g = _apply_smooth_car_gpu(core_g, car_bands_g, car_W_g)
            norm_g = (core_g - bp_med_g) * bp_inv_g
            zca_g = norm_g @ W_g - zb_g
            out_np = (zca_g.half() if use_f16_store else zca_g).cpu().numpy()
            if use_async_wr1:
                if fut_wr is not None:
                    fut_wr.result()
                fut_wr = wr_pool.submit(_write_zca_chunk, s, e, out_np)
            else:
                _write_zca_chunk(s, e, out_np)

            # Harvest un-quantized physical bandpass depth landmarks directly on GPU (~0.2s total!)
            bp_lm = norm_g - norm_g.median(dim=1, keepdim=True).values if use_car_lm else norm_g
            ax_lm = bp_lm.abs()
            loc_max = (
                torch.nn.functional.max_pool1d(ax_lm.T.unsqueeze(0), kernel_size=21, stride=1, padding=10).squeeze(0).T
            )
            max_v, max_c = ax_lm.max(dim=1)
            row_ar = torch.arange(len(ax_lm), device=device)
            pks = (max_v >= 5.2) & (ax_lm[row_ar, max_c] == loc_max[row_ar, max_c])
            t_idx = torch.nonzero(pks, as_tuple=False).reshape(-1)
            if len(t_idx) > 0:
                cap_c = max(200, int(lm_cap_rate * (e - s) / fs))
                if len(t_idx) > cap_c:
                    t_idx = t_idx[torch.linspace(0, len(t_idx) - 1, cap_c, device=device).long()]
                c_np = max_c[t_idx].cpu().numpy().astype(np.int32)
                t_np = t_idx.cpu().numpy()
                bp_sel = bp_lm[t_idx].cpu().numpy()
                lv = np.abs(bp_sel[np.arange(len(c_np))[:, None], nbrs_lm[c_np]])
                wts = np.where(nbrs_ok_lm[c_np], np.maximum(lv - 2.0, 0.0) ** 1.5, 0.0)
                wsum = np.maximum(wts.sum(axis=1), 1e-6)
                ys = (wts * y_coords_lm[nbrs_lm[c_np]]).sum(axis=1) / wsum
                lm_t_parts.append((s + t_np) / fs)
                lm_y_parts.append(ys)
                lm_a_parts.append(lv[:, 0])
                lm_c_parts.append(c_np)
        if fut_wr is not None:
            fut_wr.result()

    bp_landmarks = dict(
        t=np.concatenate(lm_t_parts) if lm_t_parts else np.empty(0, np.float64),
        y=np.concatenate(lm_y_parts) if lm_y_parts else np.empty(0, np.float64),
        amp=np.concatenate(lm_a_parts) if lm_a_parts else np.empty(0, np.float64),
        ch=np.concatenate(lm_c_parts) if lm_c_parts else np.empty(0, np.int32),
    )

    if isinstance(zca_out, CompactF16Array):
        zca_out.flush()
    elif isinstance(zca_out, np.memmap):
        zca_out.flush()

    dt = time.perf_counter() - t0
    info = dict(
        seconds=dt,
        bp_mad_median=float(np.median(bp_sc)),
        car_mode=car_mode,
        car_far_corr=round(car_far_corr, 3),
        car_mad_ratio=round(car_mad_ratio, 3),
        zca_corr_d1=diag1,
        zca_corr_d2=diag2,
        z_bias=z_bias,
        bp_landmarks=bp_landmarks,
        M_det=M_det,
        b_det=b_det,
        det_input_mode=str(det_input_mode),
        det_zca_eps=float(det_zca_eps or 0.0),
        storage=zca_store_tag,
        _zca_memmap_path=zca_memmap_path,
    )
    if log_fn:
        car_s = f" | CAR={car_mode}(far_r={car_far_corr:.2f},mad_r={car_mad_ratio:.2f})" if car_mode != "off" else ""
        log_fn(
            f"  [Stage 1a] Bandpass+ZCA(k={min(zca_k, n_channels)}) done in {dt:.2f}s{car_s} | {zca_store_tag} | "
            f"raw_MAD={info['bp_mad_median']:.2f} | post-ZCA |r(d=1,2)|=({diag1:.3f},{diag2:.3f})"
        )
    return zca_out, W_eff, info
