"""Select neighborhoods, learn temporal bases and detect candidates."""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from numba import njit
from scipy.ndimage import maximum_filter1d
from scipy.spatial.distance import cdist


def build_phys_neighbors(coords: np.ndarray, k: int) -> np.ndarray:
    """For each channel c, return its k nearest channels sorted in physical (y, x) order."""
    n_ch = len(coords)
    k_eff = min(int(k), n_ch)
    dmat = cdist(coords, coords)
    out = np.empty((n_ch, k_eff), dtype=np.int32)
    for c in range(n_ch):
        nbrs = np.argsort(dmat[c])[:k_eff]
        out[c] = nbrs[np.lexsort((coords[nbrs, 0], coords[nbrs, 1]))]
    return out


def _fit_temporal_bases(
    sc41: np.ndarray,
    n_temporal_pcs: int,
    n_template_pcs: int,
    n_core_pcs: int = 6,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Fit un-centered SVD temporal bases on full 41-samp [-20..+20] (for OMP/conv1d)
    and tight 21-samp core [-10..+10] (for Stage 4-5 HuiduRep clustering features)."""
    sgn = np.where(sc41[:, 20] >= 0, 1.0, -1.0).astype(np.float32)
    sc41_al = sc41 * sgn[:, None]
    n_ev = len(sc41_al)
    k_fit = min(max(n_temporal_pcs, n_template_pcs), 41, max(1, n_ev - 2))
    _, sv, vt = np.linalg.svd(sc41_al.astype(np.float64), full_matrices=False)
    U_t6 = vt[: min(n_template_pcs, k_fit)].T.astype(np.float32)
    U_t4 = U_t6[:, : min(n_temporal_pcs, U_t6.shape[1])].copy()
    sv2 = sv**2
    evr4 = float(np.sum(sv2[: min(4, len(sv2))]) / max(float(np.sum(sv2)), 1e-12))

    sc21_al = sc41_al[:, 10:31]
    k21 = min(int(n_core_pcs), 21, max(1, n_ev - 2))
    _, sv21, vt21 = np.linalg.svd(sc21_al.astype(np.float64), full_matrices=False)
    U21_6 = vt21[:k21].T.astype(np.float32)
    sv21_2 = sv21**2
    evr21 = float(np.sum(sv21_2[:k21]) / max(float(np.sum(sv21_2)), 1e-12))
    return U_t4, U_t6, U21_6, evr4, evr21


@torch.inference_mode()
def harvest_detector_clean_spikes(
    zca: np.ndarray,
    coords: np.ndarray,
    det,
    chunk_len: int,
    *,
    max_events: int = 10000,
    prob_thresh: float = 0.45,
    huidu_k_ch: int = 11,
    n_temporal_pcs: int = 4,
    n_template_pcs: int = 6,
    device: torch.device = torch.device("cuda"),
    log_fn: Callable[[str], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Run BF16 VanillaDet on full-probe stratified ZCA chunks (~1-2.5s) using its calibrated
    operating thresholds (0.45 -> 0.25 -> 0.12 -> 0.06) to harvest clean, polarity-neutral,
    peak-aligned spikes across ALL probe depths & epochs for U_t4/U_t6 and HuiduRep FT.
    """
    t0 = time.perf_counter()
    n_samp, n_ch = zca.shape
    dmat = cdist(coords, coords)
    nbrs11 = build_phys_neighbors(coords, huidu_k_ch)

    # Full-probe non-overlapping 4-channel depth patches (covers 100% of channels up to 384ch!)
    depth_ord = np.lexsort((coords[:, 0], coords[:, 1]))
    patches4 = []
    for i in range(0, n_ch, 4):
        ch_grp = depth_ord[i : i + 4]
        if len(ch_grp) < min(4, n_ch):
            ch_grp = np.argsort(dmat[ch_grp[0]])[: min(4, n_ch)]
        patches4.append(np.sort(ch_grp).astype(np.int32))
    if len(patches4) > 96:
        sel_p = np.linspace(0, len(patches4) - 1, 96, dtype=int)
        patches4 = [patches4[k] for k in sel_p]
    n_patches = len(patches4)

    # Choose temporal chunks for ~2-3s total GPU scan (~384-1152 chunks) covering the entire duration
    n_possible = max(1, (n_samp - 120) // chunk_len)
    target_total_chunks = 384 if n_patches <= 8 else (1024 if n_patches <= 32 else 1152)
    n_time_chunks = min(max(10, target_total_chunks // max(n_patches, 1)), n_possible)
    chunk_starts = np.linspace(40, max(40, n_samp - chunk_len - 40), n_time_chunks, dtype=np.int64)

    xs_list, xy_list, meta_list = [], [], []
    for pi, ch4 in enumerate(patches4):
        xy4 = coords[ch4] - coords[ch4].mean(axis=0, keepdims=True)
        for cs in chunk_starts:
            xs_list.append(zca[cs : cs + chunk_len, ch4])
            xy_list.append(xy4)
            meta_list.append((pi, int(cs)))

    xs = torch.from_numpy(np.stack(xs_list, axis=0).astype(np.float32))
    xys = torch.from_numpy(np.stack(xy_list, axis=0).astype(np.float32))

    probs_parts = []
    bs = 128
    use_bf16 = device.type == "cuda"
    for s in range(0, len(xs), bs):
        xb = xs[s : s + bs].to(device, non_blocking=True)
        cb = xys[s : s + bs].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits = det(xb, channel_position=cb)
        probs_parts.append(torch.sigmoid(logits.float()).cpu().numpy())
    probs_all = np.concatenate(probs_parts, axis=0)

    # Calibrated VanillaDet probability ladder (default.json prior_prob=0.01 -> clean spikes down to 0.06!)
    target_min = min(max_events, max(4000, int(0.8 * max_events)))
    ladder = tuple(dict.fromkeys([float(prob_thresh), 0.25, 0.12, 0.06]))
    events = []
    used_thr = ladder[0]
    for thr in ladder:
        used_thr = thr
        events.clear()
        for idx_c, (pi, cs) in enumerate(meta_list):
            p = probs_all[idx_c]
            lm = maximum_filter1d(p, size=25)
            pks = np.flatnonzero((p >= thr) & (p == lm))
            pks = pks[(pks >= 40) & (pks < chunk_len - 40)]
            if len(pks) == 0:
                continue
            ch4 = patches4[pi]
            for pk in pks:
                tg = cs + int(pk)
                # Polarity-neutral peak alignment (+/- 4 samples) & true primary channel
                seg = np.abs(zca[tg - 4 : tg + 5, ch4])
                flat_max = int(np.argmax(seg))
                dt_off, loc_c = divmod(flat_max, seg.shape[1])
                t_al = tg - 4 + dt_off
                if 40 <= t_al < n_samp - 40:
                    events.append((t_al, int(ch4[loc_c]), float(p[pk])))
        if len(events) >= target_min:
            break

    # Fallback: add peak-centered high-SNR polarity-neutral ZCA peaks ONLY if Detector yielded < 1500 spikes
    if len(events) < 1500:
        step = max(1, n_samp // 300000)
        sub = np.abs(zca[40 : n_samp - 40 : step])
        mv = sub.max(axis=1)
        mc = sub.argmax(axis=1)
        top = np.argsort(mv)[-min(3000, len(mv)) :]
        for k in top:
            if mv[k] >= 4.2:
                tg = 40 + int(k) * step
                c_k = int(mc[k])
                dt_off = int(np.argmax(np.abs(zca[tg - 10 : tg + 11, c_k]))) - 10
                t_al = tg + dt_off
                if 40 <= t_al < n_samp - 40:
                    events.append((t_al, c_k, 0.5))

    # Stratified cap across (channel, time) so every depth & epoch is evenly represented for HuiduRep FT!
    if len(events) > max_events:
        events.sort(key=lambda e: (e[1], e[0]))
        sel = np.linspace(0, len(events) - 1, max_events, dtype=int)
        events = [events[k] for k in sel]

    n_ev = len(events)
    c_out = nbrs11.shape[1]
    w60 = np.empty((n_ev, 60, c_out), dtype=np.float32)
    sc41 = np.empty((n_ev, 41), dtype=np.float32)
    for i, (t_al, mc, _) in enumerate(events):
        w60[i] = zca[t_al - 30 : t_al + 30, nbrs11[mc]]
        sc41[i] = zca[t_al - 20 : t_al + 21, mc]

    # Fit universal recording-specific temporal PCs via UN-CENTERED SVD (never subtract mean spike shape!)
    U_t4, U_t6, U21_6, evr4, evr21 = _fit_temporal_bases(sc41, n_temporal_pcs, n_template_pcs, n_core_pcs=6)

    dt = time.perf_counter() - t0
    info = dict(
        seconds=dt,
        n_harvested=n_ev,
        prob_thresh_used=used_thr,
        n_chunks_scanned=len(meta_list),
        wpca4_evr=evr4,
        wpca21_6_evr=round(evr21, 3),
        _U21_6=U21_6,
    )
    if log_fn:
        log_fn(
            f"  [Stage 2a] Detector clean harvest done in {dt:.2f}s | "
            f"n={n_ev:,} (thr={used_thr:.2f}) | wPCA(4) EVR={info['wpca4_evr']:.3f} | Core21(6) EVR={evr21:.3f}"
        )
    return w60, U_t4, U_t6, info


@njit(cache=True, nogil=True)
def _spacetime_nms_numba(
    times: np.ndarray,
    channels: np.ndarray,
    scores: np.ndarray,
    nbr_ptr: np.ndarray,
    nbr_ids: np.ndarray,
    nms_dt: int,
) -> np.ndarray:
    """Fast chronological space-time NMS: suppress weaker detections on spatial neighbors within +/- nms_dt."""
    n = len(times)
    order = np.argsort(-scores)
    keep = np.ones(n, dtype=np.bool_)
    # Sort indices by time for fast window lookup -> build inverse map
    t_ord = np.argsort(times)
    t_sorted = times[t_ord]
    c_sorted = channels[t_ord]
    inv = np.empty(n, dtype=np.int64)
    for k in range(n):
        inv[t_ord[k]] = k

    # Build fast neighbor check via dense bitset or linear scan over tiny neighbor list
    for rank in range(n):
        idx = order[rank]
        if not keep[idx]:
            continue
        t0 = times[idx]
        c0 = channels[idx]
        p0 = nbr_ptr[c0]
        p1 = nbr_ptr[c0 + 1]
        pos = inv[idx]
        # Scan backward in time
        j = pos - 1
        while j >= 0 and t0 - t_sorted[j] <= nms_dt:
            orig_j = t_ord[j]
            if keep[orig_j]:
                cj = c_sorted[j]
                for p in range(p0, p1):
                    if nbr_ids[p] == cj:
                        keep[orig_j] = False
                        break
            j -= 1
        # Scan forward in time
        j = pos + 1
        while j < n and t_sorted[j] - t0 <= nms_dt:
            orig_j = t_ord[j]
            if keep[orig_j]:
                cj = c_sorted[j]
                for p in range(p0, p1):
                    if nbr_ids[p] == cj:
                        keep[orig_j] = False
                        break
            j += 1
    return keep


@torch.inference_mode()
def detect_universal_gpu(
    zca: np.ndarray,
    coords: np.ndarray,
    U_t4: np.ndarray,
    *,
    th_universal: float = 5.4,
    nms_samples: int = 12,
    pitch: float = 20.0,
    chunk_samples: int = 65536,
    device: torch.device = torch.device("cuda"),
    log_fn: Callable[[str], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Polarity-neutral universal multi-channel wPCA energy detector on GPU (~1-2s for 384ch x 180s).

    Combines single-channel wPCA energy (sharp sparse-probe spikes) AND local Gaussian spatial-smoothed
    wPCA energy (low-SNR distributed spikes on dense probes), completely symmetric for positive & negative spikes.
    """
    t0 = time.perf_counter()
    n_samp, n_ch = zca.shape
    dmat = cdist(coords, coords)

    # Spatial smoothing kernel S [C, C] over local neighborhood (L2-normalized rows preserve unit chi^2_4 null!)
    sigma_sp = max(1.15 * pitch, 18.0)
    S = np.exp(-0.5 * (dmat / sigma_sp) ** 2).astype(np.float32)
    S[dmat > 2.6 * sigma_sp] = 0.0
    S /= np.maximum(np.linalg.norm(S, axis=1, keepdims=True), 1e-6)
    S_g = torch.from_numpy(S).to(device)

    # Spatial NMS neighbor graph (radius ~ 1.8*pitch, at least 35 um)
    r_nms = max(35.0, 1.8 * pitch)
    nbr_lists = [np.flatnonzero(dmat[c] <= r_nms).astype(np.int32) for c in range(n_ch)]
    nbr_ptr = np.zeros(n_ch + 1, dtype=np.int64)
    for c, nl in enumerate(nbr_lists):
        nbr_ptr[c + 1] = nbr_ptr[c] + len(nl)
    nbr_ids = np.concatenate(nbr_lists).astype(np.int32)

    # Temporal conv kernels: [K_t, 1, 41]

    kern = torch.from_numpy(np.ascontiguousarray(U_t4.T[:, None, :])).to(device)  # [4, 1, 41]
    th2 = float(th_universal) ** 2
    pad = 40

    # Calibrate EXACT empirical temporal-autocorrelation noise std per (c, k) via MAD across 4 strided chunks!
    cal_starts = np.linspace(
        0, max(0, n_samp - min(chunk_samples, n_samp)), min(4, max(1, n_samp // max(chunk_samples, 1))), dtype=np.int64
    )
    s1_list, s2_list = [], []
    for cs in cal_starts:
        ce = min(n_samp, int(cs) + min(chunk_samples, n_samp))
        xg_c = torch.from_numpy(zca[int(cs) : ce].T.copy()).to(device).unsqueeze(1)
        xp_c = F.conv1d(xg_c, kern, padding=20)[:, :, ::7]
        xp_sp_c = torch.einsum("cd,dkl->ckl", S_g, xp_c)
        s1_list.append(xp_c.abs().median(dim=2).values * 1.4826)
        s2_list.append(xp_sp_c.abs().median(dim=2).values * 1.4826)
    inv_sig1 = (1.0 / torch.stack(s1_list, dim=0).median(dim=0).values.clamp_min(1e-4)).unsqueeze(2)  # [C, k_t, 1]
    inv_sig2 = (1.0 / torch.stack(s2_list, dim=0).median(dim=0).values.clamp_min(1e-4)).unsqueeze(2)  # [C, k_t, 1]

    all_t, all_c, all_s = [], [], []
    for s in range(0, n_samp, chunk_samples):
        e = min(n_samp, s + chunk_samples)
        s0 = max(0, s - pad)
        e0 = min(n_samp, e + pad)
        lo = s - s0
        L_core = e - s

        # [C, 1, L_pad]
        xg = torch.from_numpy(zca[s0:e0].T.copy()).to(device).unsqueeze(1)
        # Project all C channels onto k_t universal temporal PCs: [C, k_t, L_pad]
        xp = F.conv1d(xg, kern, padding=20)
        xp = xp[:, :, lo : lo + L_core]  # [C, k_t, L_core]

        # MAD-calibrated single-channel energy E1 ~ chi^2_4 under pure bandpassed noise!
        xp_n = xp * inv_sig1
        e1 = (xp_n * xp_n).sum(dim=1)
        # MAD-calibrated local spatial-pooled energy E2 ~ chi^2_4 under pure noise!
        xp_sp_n = torch.einsum("cd,dkl->ckl", S_g, xp) * inv_sig2
        e2 = (xp_sp_n * xp_sp_n).sum(dim=1)
        e_max = torch.maximum(e1, e2)  # [C, L_core]

        # Temporal local maximum over +/- nms_samples
        lm = F.max_pool1d(e_max.unsqueeze(0), kernel_size=2 * nms_samples + 1, stride=1, padding=nms_samples).squeeze(0)
        cand = (e_max >= th2) & (e_max == lm)
        # Exclude recording boundary [40 .. n_samp-40]
        if s < 40:
            cand[:, : min(L_core, 40 - s)] = False
        if e > n_samp - 40:
            cut = max(0, (n_samp - 40) - s)
            cand[:, cut:] = False

        idx = torch.nonzero(cand, as_tuple=False)  # [M, 2] -> (c, t_rel)
        if len(idx) == 0:
            continue
        c_np = idx[:, 0].cpu().numpy().astype(np.int32)
        t_np = idx[:, 1].cpu().numpy().astype(np.int64) + s
        sc_np = torch.sqrt(e_max[idx[:, 0], idx[:, 1]]).cpu().numpy().astype(np.float32)

        # Space-time NMS within this chunk
        keep = _spacetime_nms_numba(t_np, c_np, sc_np, nbr_ptr, nbr_ids, int(nms_samples))
        t_np, c_np, sc_np = t_np[keep], c_np[keep], sc_np[keep]
        all_t.append(t_np)
        all_c.append(c_np)
        all_s.append(sc_np)

    if not all_t:
        return (
            np.empty(0, np.int64),
            np.empty(0, np.int32),
            np.empty(0, np.float32),
            dict(seconds=time.perf_counter() - t0, n_events=0),
        )

    times = np.concatenate(all_t)
    channels = np.concatenate(all_c)
    scores = np.concatenate(all_s)

    # Polarity-neutral fine peak alignment (+/- 3 samples on primary channel's max |zca|)
    offsets = np.arange(-3, 4, dtype=np.int64)
    # Process in batches to avoid huge temporary arrays
    bs_al = 262144
    for i in range(0, len(times), bs_al):
        ts = times[i : i + bs_al]
        cs = channels[i : i + bs_al]
        seg = np.abs(zca[ts[:, None] + offsets[None, :], cs[:, None]])
        dt_best = np.argmax(seg, axis=1) - 3
        times[i : i + bs_al] = np.clip(ts + dt_best, 40, n_samp - 41)

    # Sort chronologically
    order = np.argsort(times, kind="mergesort")
    times, channels, scores = times[order], channels[order], scores[order]

    dt = time.perf_counter() - t0
    sig1_med = float((1.0 / inv_sig1).median().item())
    info = dict(
        seconds=dt,
        n_events=int(len(times)),
        rate_hz_per_ch=round(len(times) / max(n_ch * (n_samp / 30000.0), 1e-6), 2),
        wpca_noise_std=round(sig1_med, 3),
    )
    if log_fn:
        log_fn(
            f"  [Stage 2b] Universal GPU ZCA detection done in {dt:.2f}s | "
            f"events={len(times):,} ({info['rate_hz_per_ch']:.1f} Hz/ch, th={th_universal}, noise_std={sig1_med:.2f})"
        )
    return times, channels, scores, info


@torch.inference_mode()
def detect_vanilladet_stratified_gpu(
    zca: np.ndarray,
    coords: np.ndarray,
    fs: float,
    det,
    chunk_len: int,
    *,
    prob_thresh: float = 0.18,
    target_sec: float = 30.0,
    patch_stride: int = 4,
    max_harvest_events: int = 10000,
    huidu_k_ch: int = 11,
    n_temporal_pcs: int = 4,
    n_template_pcs: int = 6,
    pitch: float = 20.0,
    nms_samples: int = 12,
    device: torch.device = torch.device("cuda"),
    log_fn: Callable[[str], None] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Route A: Unified full-probe stratified VanillaDet(ZCA) discovery pass.

    Replaces BOTH Stage 2a harvest AND the noisy 60%-FP Stage 2b threshold detector with a
    single BF16 VanillaDet(ZCA) scan over uniformly stratified time chunks covering ALL channels
    and ALL drift epochs (~14-22% FP, 92-97% recall across 16ch-384ch!).

    Returns:
        det_t, det_c, det_s, w60_clean, U_t4, U_t6, info
    """
    t0 = time.perf_counter()
    n_samp, n_ch = zca.shape
    dur_s = n_samp / fs
    dmat = cdist(coords, coords)
    nbrs11 = build_phys_neighbors(coords, huidu_k_ch)

    # Non-overlapping 4-channel physical depth patches covering 100% of channels
    depth_ord = np.lexsort((coords[:, 0], coords[:, 1]))
    patches4 = []
    stride_eff = max(1, min(4, int(patch_stride)))
    if stride_eff >= 4 or n_ch <= 4:
        for i in range(0, n_ch, 4):
            ch_grp = depth_ord[i : i + 4]
            if len(ch_grp) < min(4, n_ch):
                ch_grp = np.argsort(dmat[ch_grp[0]])[: min(4, n_ch)]
            patches4.append(np.sort(ch_grp).astype(np.int32))
    else:
        seen_p: set[tuple[int, ...]] = set()
        for i in range(0, max(1, n_ch - 3), stride_eff):
            ch_t = tuple(int(c) for c in np.sort(depth_ord[i : i + 4]))
            if ch_t not in seen_p:
                seen_p.add(ch_t)
                patches4.append(np.asarray(ch_t, dtype=np.int32))
        ch_last = tuple(int(c) for c in np.sort(depth_ord[-4:]))
        if ch_last not in seen_p:
            patches4.append(np.asarray(ch_last, dtype=np.int32))
    n_patches = len(patches4)

    # Adaptive stratified temporal coverage: full scan on short/small probes, uniform stratified epochs on long/large probes
    n_possible = max(1, (n_samp - 80) // chunk_len)
    if n_patches <= 8:
        eff_target_s = min(dur_s, max(target_sec, 120.0))
    elif n_patches <= 16:
        eff_target_s = min(dur_s, max(target_sec, 60.0))
    elif n_patches <= 40:
        eff_target_s = min(dur_s, max(target_sec, 36.0))
    else:
        eff_target_s = min(dur_s, min(target_sec, 22.0))
    n_time_chunks = min(n_possible, max(12, int(round(eff_target_s * fs / chunk_len))))
    if n_time_chunks >= n_possible:
        chunk_starts = np.arange(0, n_possible * chunk_len, chunk_len, dtype=np.int64)
    else:
        # Uniformly spaced non-overlapping chunks spanning the entire recording (shared across ALL patches for exact NMS!)
        chunk_starts = np.linspace(0, max(0, n_samp - chunk_len), n_time_chunks, dtype=np.int64)
        # Ensure strictly non-overlapping starts
        if len(chunk_starts) > 1 and int(np.min(np.diff(chunk_starts))) < chunk_len:
            chunk_starts = np.arange(0, n_possible * chunk_len, chunk_len, dtype=np.int64)
            n_time_chunks = len(chunk_starts)
    scanned_s = float(n_time_chunks) * float(chunk_len - 80) / float(fs)
    cov_frac = min(1.0, scanned_s / max(dur_s, 1e-6))

    # Stream batches of 4ch patches through BF16 VanillaDet and extract peaks on the fly (minimal RAM!)
    bs = 128
    use_bf16 = device.type == "cuda"
    offs = np.arange(-3, 4, dtype=np.int64)
    thr_use = float(prob_thresh)
    raw_t_l, raw_c_l, raw_s_l = [], [], []
    xs_b, xy_b, meta_b = [], [], []

    def _flush():
        if not xs_b:
            return
        xg = torch.from_numpy(np.stack(xs_b, axis=0)).to(device, non_blocking=True)
        cg = torch.from_numpy(np.stack(xy_b, axis=0)).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            pr = torch.sigmoid(det(xg, channel_position=cg).float()).cpu().numpy()
        for k, (ch4, cs) in enumerate(meta_b):
            p = pr[k]
            lm = maximum_filter1d(p, size=2 * int(nms_samples) + 1)
            pks = np.flatnonzero((p >= thr_use) & (p == lm))
            pks = pks[(pks >= 40) & (pks < chunk_len - 40)]
            if len(pks) == 0:
                continue
            tg = cs + pks
            seg = np.abs(zca[tg[:, None, None] + offs[None, :, None], ch4[None, None, :]])
            flat = np.argmax(seg.reshape(len(pks), -1), axis=1)
            dt_off, loc_c = np.divmod(flat, len(ch4))
            t_al = np.clip(tg + dt_off - 3, 40, n_samp - 41)
            raw_t_l.append(t_al.astype(np.int64))
            raw_c_l.append(ch4[loc_c].astype(np.int32))
            raw_s_l.append(p[pks].astype(np.float32))
        xs_b.clear()
        xy_b.clear()
        meta_b.clear()

    for ch4 in patches4:
        xy4 = (coords[ch4] - coords[ch4].mean(axis=0, keepdims=True)).astype(np.float32)
        for cs in chunk_starts:
            xs_b.append(zca[int(cs) : int(cs) + chunk_len, ch4])
            xy_b.append(xy4)
            meta_b.append((ch4, int(cs)))
            if len(xs_b) >= bs:
                _flush()
    _flush()

    if not raw_t_l:
        # Rare fallback if recording has ultra-low probability: fall back to harvest + universal GPU
        w60, U_t4, U_t6, _ = harvest_detector_clean_spikes(
            zca,
            coords,
            det,
            chunk_len,
            max_events=max_harvest_events,
            huidu_k_ch=huidu_k_ch,
            n_temporal_pcs=n_temporal_pcs,
            n_template_pcs=n_template_pcs,
            device=device,
        )
        dt_fb, dc_fb, ds_fb, fb_info = detect_universal_gpu(zca, coords, U_t4, pitch=pitch, device=device)
        fb_info["scanned_s"] = dur_s
        fb_info["cov_frac"] = 1.0
        fb_info["mode"] = "fallback_thresh"
        return dt_fb, dc_fb, ds_fb, w60, U_t4, U_t6, fb_info

    det_t = np.concatenate(raw_t_l)
    det_c = np.concatenate(raw_c_l)
    det_s = np.concatenate(raw_s_l)

    # Cross-patch space-time NMS (eliminates patch-boundary duplicates!)
    r_nms = max(45.0, 2.5 * float(pitch))
    nbr_lists = [np.flatnonzero(dmat[c] <= r_nms).astype(np.int32) for c in range(n_ch)]
    nbr_ptr = np.zeros(n_ch + 1, dtype=np.int64)
    for c, nl in enumerate(nbr_lists):
        nbr_ptr[c + 1] = nbr_ptr[c] + len(nl)
    nbr_ids = np.concatenate(nbr_lists).astype(np.int32)
    keep = _spacetime_nms_numba(det_t, det_c, det_s, nbr_ptr, nbr_ids, int(nms_samples))
    det_t, det_c, det_s = det_t[keep], det_c[keep], det_s[keep]

    order = np.argsort(det_t, kind="mergesort")
    det_t, det_c, det_s = det_t[order], det_c[order], det_s[order]

    # Harvest stratified clean events directly from detected spikes for HuiduRep FT & UN-CENTERED SVD U_t4/U_t6!
    hi_mask = det_s >= max(thr_use, 0.35)
    harv_idx = np.flatnonzero(hi_mask) if int(hi_mask.sum()) >= 2000 else np.arange(len(det_t))
    if len(harv_idx) > max_harvest_events:
        # Stratified across (channel, time)
        ord_ct = np.lexsort((det_t[harv_idx], det_c[harv_idx]))
        harv_idx = harv_idx[ord_ct[np.linspace(0, len(ord_ct) - 1, max_harvest_events, dtype=int)]]
    n_h = len(harv_idx)

    win60 = np.arange(-30, 30, dtype=np.int64)
    win41 = np.arange(-20, 21, dtype=np.int64)
    ht = det_t[harv_idx]
    hc = det_c[harv_idx]
    w60_clean = zca[ht[:, None, None] + win60[None, :, None], nbrs11[hc][:, None, :]].astype(np.float32)
    sc41 = zca[ht[:, None] + win41[None, :], hc[:, None]].astype(np.float32)

    U_t4, U_t6, U21_6, evr4, evr21 = _fit_temporal_bases(sc41, n_temporal_pcs, n_template_pcs, n_core_pcs=6)

    dt = time.perf_counter() - t0
    rate_hz_ch = float(len(det_t)) / max(n_ch * scanned_s, 1e-6)
    info = dict(
        seconds=dt,
        mode="vanilladet_stratified",
        n_events=int(len(det_t)),
        n_harvested=int(n_h),
        n_chunks_scanned=int(n_patches * n_time_chunks),
        scanned_s=round(scanned_s, 2),
        cov_frac=round(cov_frac, 3),
        rate_hz_per_ch=round(rate_hz_ch, 2),
        prob_thresh=thr_use,
        wpca4_evr=round(evr4, 3),
        wpca21_6_evr=round(evr21, 3),
        _U21_6=U21_6,
    )
    if log_fn:
        log_fn(
            f"  [Stage 2]  Stratified VanillaDet(ZCA, thr={thr_use:.2f}) done in {dt:.2f}s | "
            f"scanned={scanned_s:.1f}s/{dur_s:.0f}s ({100 * cov_frac:.0f}%, {n_patches * n_time_chunks:,} chunks) -> "
            f"events={len(det_t):,} ({rate_hz_ch:.1f} Hz/ch) | SVD4 EVR={evr4:.3f} Core21(6) EVR={evr21:.3f}"
        )
    return det_t, det_c, det_s, w60_clean, U_t4, U_t6, info
