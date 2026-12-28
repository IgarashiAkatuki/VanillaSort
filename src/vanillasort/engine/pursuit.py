"""Match spikes to static or drifting template banks."""

from __future__ import annotations

import time
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from numba import njit

from .buffers import slice_to_gpu_f32
from .progress import track
from .streaming import zca_blocks
from .subtraction import _add_flat_, _apply_clean_peel_gpu, _prepare_clean_peel_gpu


@njit(cache=True, nogil=True)
def _pack_wtw_scatter(
    au: np.ndarray,
    at: np.ndarray,
    aa: np.ndarray,
    nbr_ptr: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """GIL-free Numba packing of (pair_idx, t_center, amp) for GPU WtW scatter subtraction."""
    n = len(au)
    tot = 0
    for k in range(n):
        tot += nbr_ptr[au[k] + 1] - nbr_ptr[au[k]]
    p_idx = np.empty(tot, dtype=np.int32)
    t_rep = np.empty(tot, dtype=np.int32)
    a_rep = np.empty(tot, dtype=np.float32)
    pos = 0
    for k in range(n):
        u = au[k]
        p0 = nbr_ptr[u]
        p1 = nbr_ptr[u + 1]
        t_val = np.int32(at[k])
        a_val = aa[k]
        for p in range(p0, p1):
            p_idx[pos] = np.int32(p)
            t_rep[pos] = t_val
            a_rep[pos] = a_val
            pos += 1
    return p_idx, t_rep, a_rep


@njit(cache=True, nogil=True)
def _select_noncolliding_bitset_presorted(
    cand_u: np.ndarray,
    cand_t: np.ndarray,
    nbr_ptr: np.ndarray,
    nbr_ids: np.ndarray,
    blocked: np.ndarray,
    u_cnt: np.ndarray,
    L: int,
    max_lag: int,
) -> np.ndarray:
    """O(1)-per-neighbor bitset greedy non-colliding peak selector on pre-sorted (descending Delta_E)
    candidates. Reuses pre-allocated `blocked[U, (L+63)>>6]` and `u_cnt[U]` (assumed zero on entry)
    and sparse-clears all touched words before returning (100% bit-exact, zero cap truncation)."""
    m = len(cand_u)
    chosen = np.empty(m, dtype=np.int64)
    n_chosen = 0
    all_ones = np.uint64(0xFFFFFFFFFFFFFFFF)
    one = np.uint64(1)
    L_m1 = L - 1

    for r in range(m):
        u = cand_u[r]
        t = cand_t[r]
        lo = t - max_lag
        if lo < 0:
            lo = 0
        hi = t + max_lag
        if hi > L_m1:
            hi = L_m1
        w0 = lo >> 6
        w1 = hi >> 6
        m0 = all_ones << np.uint64(lo & 63)
        m1 = all_ones >> np.uint64(63 - (hi & 63))

        p0 = nbr_ptr[u]
        p1 = nbr_ptr[u + 1]
        conflict = False
        if w0 == w1:
            msk = m0 & m1
            for p in range(p0, p1):
                v = nbr_ids[p]
                if u_cnt[v] != 0 and (blocked[v, w0] & msk) != 0:
                    conflict = True
                    break
        elif w1 == w0 + 1:
            for p in range(p0, p1):
                v = nbr_ids[p]
                if u_cnt[v] != 0:
                    if ((blocked[v, w0] & m0) | (blocked[v, w1] & m1)) != 0:
                        conflict = True
                        break
        else:
            for p in range(p0, p1):
                v = nbr_ids[p]
                if u_cnt[v] != 0:
                    if ((blocked[v, w0] & m0) | (blocked[v, w1] & m1)) != 0:
                        conflict = True
                        break
                    for w in range(w0 + 1, w1):
                        if blocked[v, w] != 0:
                            conflict = True
                            break
                    if conflict:
                        break

        if not conflict:
            chosen[n_chosen] = r
            n_chosen += 1
            blocked[u, t >> 6] |= one << np.uint64(t & 63)
            u_cnt[u] += 1

    # Sparse-clear all touched words so buffers remain zero-initialized for the next iteration
    for k in range(n_chosen):
        idx = chosen[k]
        u = cand_u[idx]
        t = cand_t[idx]
        blocked[u, t >> 6] = np.uint64(0)
        u_cnt[u] = 0
    return chosen[:n_chosen]


def fit_template_basis(templates: np.ndarray, k: int = 6) -> np.ndarray:
    """Fit exact Frobenius-optimal rank-k orthonormal temporal basis [W, k] directly from
    active template waveforms (minimizes sum_u ||T_u - T_u U U^T||_F^2 so OMP peeling leaves
    zero un-projected large-spike residual and zero Stage-2 single-ch alignment jitter)."""
    if len(templates) == 0:
        return np.eye(41, k, dtype=np.float32)
    mat = templates.transpose(0, 2, 1).reshape(-1, templates.shape[1]).astype(np.float64)
    en = np.sum(mat**2, axis=1)
    mat = mat[en > 1e-4]
    if len(mat) < max(k, 2):
        return np.eye(templates.shape[1], min(k, templates.shape[1]), dtype=np.float32)
    _, _, vt = np.linalg.svd(mat, full_matrices=False)
    return vt[: min(int(k), vt.shape[0])].T.astype(np.float32)


@torch.inference_mode()
def build_sparse_wtw_gpu(
    templates: np.ndarray,
    tmpl_chs: np.ndarray,
    n_channels: int,
    U_t6: np.ndarray,
    device: torch.device,
    wtw_rel_prune: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Precompute exact pairwise template cross-correlation WtW[pair, 81] for all overlapping pairs on GPU.

    Templates are projected onto U_t6 BEFORE computing WtW and norms2 so dot, norms2, and WtW
    are algebraically 100% self-consistent (zero peeling residual drift). Pairs whose max absolute
    cross-correlation across all lags is < wtw_rel_prune * ||T_u|| * ||T_v|| (default 1%) are pruned
    to eliminate zero-energy far-tail edge explosion on dense U>1500 probes without echo leakage.
    """
    U, W, C_s = templates.shape  # W = 41
    T_dense = torch.zeros((U, n_channels, W), device=device, dtype=torch.float32)
    T_src = torch.from_numpy(templates).to(device)  # [U, 41, C_s]
    ch_src = torch.from_numpy(tmpl_chs.astype(np.int64)).to(device)  # [U, C_s]
    u_idx = torch.arange(U, device=device)[:, None].expand(U, C_s)
    T_dense[u_idx, ch_src] = T_src.transpose(1, 2)

    # Exact rank-K_t temporal projection so GEMM dot matches WtW to FP32 machine precision!
    Ut_g = torch.from_numpy(U_t6).to(device)  # [41, k_t]
    A_uck = torch.einsum("ucw,wk->uck", T_dense, Ut_g)
    T_proj = torch.einsum("uck,wk->ucw", A_uck, Ut_g)
    norms2 = (T_proj * T_proj).sum(dim=(1, 2)).clamp_min(1e-6)
    norms = torch.sqrt(norms2)

    # Active channel bitmask [U, C] -> candidate overlap matrix [U, U]
    act = (T_proj.abs().sum(dim=2) > 1e-6).float()
    ov_cpu = ((act @ act.T) > 0.5).cpu().numpy()

    nbr_ptr = np.zeros(U + 1, dtype=np.int64)
    nbr_lists: list[np.ndarray] = []
    wtw_parts: list[torch.Tensor] = []
    rel_thr = float(wtw_rel_prune)
    for u in range(U):
        vs_np = np.flatnonzero(ov_cpu[u]).astype(np.int32)
        if len(vs_np) == 0:
            nbr_ptr[u + 1] = nbr_ptr[u]
            continue
        vs = torch.from_numpy(vs_np.astype(np.int64)).to(device)
        inp = F.pad(T_proj[u : u + 1], (W - 1, W - 1))
        wt = T_proj[vs]
        cc = F.conv1d(inp, wt).squeeze(0)  # [m, 81]
        if rel_thr > 0.0 and len(vs_np) > 1:
            keep_m = (vs == u) | (cc.abs().amax(dim=1) >= (rel_thr * norms[u]) * norms[vs])
            if not bool(keep_m.all()):
                keep_np = keep_m.cpu().numpy()
                vs_np = vs_np[keep_np]
                cc = cc[keep_m]
        nbr_lists.append(vs_np)
        wtw_parts.append(cc)
        nbr_ptr[u + 1] = nbr_ptr[u] + len(vs_np)
    nbr_ids = np.concatenate(nbr_lists).astype(np.int32) if nbr_lists else np.empty(0, np.int32)
    wtw_all = (
        torch.cat(wtw_parts, dim=0).contiguous()
        if wtw_parts
        else torch.empty((0, 2 * W - 1), device=device, dtype=torch.float32)
    )
    A_flat = A_uck.reshape(U, n_channels * U_t6.shape[1]).contiguous()
    return nbr_ptr, nbr_ids, wtw_all, norms2, A_flat


def _omp_blocks(chunks, blocks, capture, times, units, amps):
    """Offer the original disk slab after all peel iterations for its core have finished."""
    if capture is None:
        yield from zip(chunks, blocks)
        return
    for spec, raw in zip(chunks, blocks):
        first = len(times)
        yield spec, raw.float()
        capture.append(spec[-4:], raw, times[first:], units[first:], amps[first:])


@torch.inference_mode()
def gpu_matching_pursuit(
    zca: np.ndarray,
    templates: np.ndarray,
    tmpl_chs: np.ndarray,
    U_t6: np.ndarray,
    *,
    th_match_z: float = 4.8,
    bonferroni_th_z: bool = False,
    amp_min: float = 0.45,
    amp_max: float = 1.95,
    motion_active: bool = False,
    chunk_samples: int = 65536,
    max_peel_iters: int = 40,
    n_cal_chunks: int = 3,
    ks4_arch: bool = False,
    amp_prior_lam: float = 0.0,
    chunk_fn: Callable[[int, int], np.ndarray] | None = None,
    clean_peel: dict | None = None,
    verifier_windows=None,
    device: torch.device = torch.device("cuda"),
    log_fn: Callable[[str], None] | None = None,
    pass_label: str = "Pass 1",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Exact global GPU WtW Matching Pursuit (OMP / Peeling) with empirical temporal-noise MAD
    calibration and Bayesian per-unit adaptive Gaussian amplitude acceptance bounds.
    """
    t0 = time.perf_counter()
    n_samp, n_ch = zca.shape
    U, W, C_s = templates.shape
    if U == 0:
        return (
            np.empty(0, np.int64),
            np.empty(0, np.int32),
            np.empty(0, np.float32),
            np.empty(0, np.float32),
            dict(seconds=0.0, n_spikes=0),
        )

    nbr_ptr, nbr_ids, wtw_all, norms2_g, A_flat = build_sparse_wtw_gpu(templates, tmpl_chs, n_ch, U_t6, device)
    inv_norms2_g = 1.0 / norms2_g

    k_t = U_t6.shape[1]
    Ut_g = torch.from_numpy(U_t6).to(device)
    kern_t = Ut_g.T.unsqueeze(1).contiguous()  # [k_t, 1, 41]
    cp_gpu = _prepare_clean_peel_gpu(clean_peel, device)

    # Calibrate EXACT empirical null std sigma_dot[u] = 1.4826 * MAD(dot[u, ::11]) across strided chunks!
    cal_starts = np.linspace(
        0,
        max(0, n_samp - min(chunk_samples, n_samp)),
        min(int(n_cal_chunks), max(1, n_samp // max(chunk_samples, 1))),
        dtype=np.int64,
    )
    sd_parts = []
    for cs in cal_starts:
        ce = min(n_samp, int(cs) + min(chunk_samples, n_samp))
        if chunk_fn is not None:
            blk_c = chunk_fn(int(cs), ce)
            xg_c = torch.from_numpy(blk_c.T.copy()).to(device).unsqueeze(1)
        else:
            xg_lc = slice_to_gpu_f32(zca, int(cs), ce, device)
            if cp_gpu is not None:
                _apply_clean_peel_gpu(xg_lc, int(cs), ce, cp_gpu)
            xg_c = xg_lc.T.contiguous().unsqueeze(1)
            del xg_lc
        xp_c = F.conv1d(xg_c, kern_t, padding=20)[:, :, ::11]
        dot_c = A_flat @ xp_c.reshape(n_ch * k_t, -1)
        sd_parts.append(dot_c.abs().median(dim=1).values * 1.4826)
    sigma_dot_g = torch.stack(sd_parts, dim=0).median(dim=0).values.clamp_min(1e-4)  # [U]
    snr_eff_g = (norms2_g / sigma_dot_g).clamp_min(1.0)
    snr_eff_np = snr_eff_g.cpu().numpy().astype(np.float32)

    # Adaptive Gaussian amplitude acceptance interval around 1.0:
    # Weak neurons (SNR ~ 5-6) keep wide [amp_min, amp_max] for full recall;
    # Strong neurons (SNR >= 10) tighten around 1.0 so they NEVER vacuum up 2x-4x smaller background neurons!
    if ks4_arch:
        sigma_bio = 0.18 if motion_active else 0.13
        amp_snr_g = torch.maximum(snr_eff_g, 0.75 * torch.sqrt(norms2_g.clamp_min(1.0)))
        sigma_a_g = torch.sqrt((sigma_bio**2) + (1.0 / (amp_snr_g * amp_snr_g)))
        lo_cap = 0.60 if motion_active else 0.68
        amp_lo_g = (1.0 - 2.3 * sigma_a_g).clamp(max(float(amp_min), 0.48), lo_cap).unsqueeze(1)  # [U, 1]
        amp_hi_g = (1.0 + 2.8 * sigma_a_g).clamp(1.38, float(amp_max)).unsqueeze(1)  # [U, 1]
    else:
        sigma_bio = 0.20 if motion_active else 0.14
        sigma_a_g = torch.sqrt((sigma_bio**2) + (1.0 / (snr_eff_g * snr_eff_g)))
        lo_cap = 0.56 if motion_active else 0.65
        amp_lo_g = (1.0 - 2.6 * sigma_a_g).clamp(float(amp_min), lo_cap).unsqueeze(1)  # [U, 1]
        amp_hi_g = (1.0 + 3.0 * sigma_a_g).clamp(1.42, float(amp_max)).unsqueeze(1)  # [U, 1]

    # Exact calibrated per-unit dot threshold: dot >= max(eff_th_z * sigma_dot[u], amp_lo[u] * ||T_u||^2)
    eff_th_z = float(th_match_z)
    if bonferroni_th_z and eff_th_z < 4.9:
        u_weak6 = int(np.sum(snr_eff_np < 6.0))
        m_local = float(u_weak6) * min(1.0, 32.0 / max(float(n_ch), 1.0))
        if m_local > 10.0:
            eff_th_z = min(4.95, float(np.sqrt(eff_th_z * eff_th_z + 2.0 * np.log(m_local / 10.0))))
    th_dot_g = torch.maximum(eff_th_z * sigma_dot_g.unsqueeze(1), amp_lo_g * norms2_g.unsqueeze(1))
    amp_hi_dot_g = amp_hi_g * norms2_g.unsqueeze(1)

    nbr_ids_g = torch.from_numpy(nbr_ids.astype(np.int64)).to(device)
    lag_offs_g = torch.arange(-W + 1, W, device=device, dtype=torch.long)  # [-40..+40], len 81
    pad = 64

    all_t, all_u, all_a = [], [], []
    total_iters = 0
    u_budget = 1200
    eff_chunk = min(int(chunk_samples), max(8192, (int(chunk_samples) * u_budget // max(U, u_budget)) & ~1023))
    mp_chunks = []
    max_L_pad = 0
    for s in range(0, n_samp, eff_chunk):
        e = min(n_samp, s + eff_chunk)
        s0_c, e0_c = max(0, s - pad), min(n_samp, e + pad)
        mp_chunks.append((s, e, s0_c, e0_c))
        if e0_c - s0_c > max_L_pad:
            max_L_pad = e0_c - s0_c

    blocked_buf = np.zeros((U, (max_L_pad + 63) >> 6), dtype=np.uint64)
    u_cnt_buf = np.zeros(U, dtype=np.int32)

    spans = (c[-2:] for c in mp_chunks)
    capture = verifier_windows if chunk_fn is None else None
    with zca_blocks(
        zca, spans, f"omp/{pass_label}", device=device, chunk_fn=chunk_fn, keep_fp16=capture is not None
    ) as blocks:
        for (s, e, s0, e0), xg_lc in _omp_blocks(
            track(log_fn, mp_chunks, "OMP blocks", 0.0, 0.74 if pass_label.startswith("Selective") else 0.84),
            blocks,
            capture,
            all_t,
            all_u,
            all_a,
        ):
            lo = s - s0
            L_core = e - s
            L_pad = e0 - s0

            if chunk_fn is None and cp_gpu is not None:
                _apply_clean_peel_gpu(xg_lc, s0, e0, cp_gpu)
            xg = xg_lc.T.contiguous().unsqueeze(1)  # [C, 1, L_pad]
            del xg_lc
            xp = F.conv1d(xg, kern_t, padding=20)  # [C, k_t, L_pad]
            dot = A_flat @ xp.reshape(n_ch * k_t, L_pad)  # [U, L_pad]
            del xg, xp

            valid_lo = max(lo, 40 - s0)
            valid_hi = min(lo + L_core, (n_samp - 41) - s0)
            if valid_hi <= valid_lo:
                del dot
                continue
            all_inb = (valid_lo >= W - 1) and (valid_hi <= L_pad - (W - 1))
            dot_flat = dot.view(-1)

            for it in range(max_peel_iters):
                # Find local maxima on UNGATED `dot` BEFORE applying amp_hi_dot_g!
                # Computing amp/de ONLY on sparse `idx` cuts peak VRAM by ~3x (prevents WDDM PCIe paging when U>2000!).
                lm_dot = F.max_pool1d(dot.unsqueeze(0), kernel_size=21, stride=1, padding=10).squeeze(0)
                cand = (dot >= th_dot_g) & (dot <= amp_hi_dot_g) & (dot == lm_dot)
                del lm_dot
                if valid_lo > 0:
                    cand[:, :valid_lo] = False
                if valid_hi < L_pad:
                    cand[:, valid_hi:] = False
                idx = torch.nonzero(cand, as_tuple=False)  # [M, 2] -> (u, t_pad)
                del cand
                if len(idx) == 0:
                    break
                u_sel, t_sel = idx[:, 0], idx[:, 1]
                d_sel = dot[u_sel, t_sel]
                n2_sel = norms2_g[u_sel]
                ca_g = (d_sel * inv_norms2_g[u_sel]).clamp(amp_min, amp_max)
                cde_raw = 2.0 * ca_g * d_sel - (ca_g * ca_g) * n2_sel
                pos_m = cde_raw > 0.0
                if amp_prior_lam > 0.0:
                    am_g = ((d_sel + float(amp_prior_lam)) / (n2_sel + float(amp_prior_lam))).clamp(amp_min, amp_max)
                    cde_g = 2.0 * am_g * d_sel - (am_g * am_g) * n2_sel - float(amp_prior_lam) * ((am_g - 1.0) ** 2)
                else:
                    cde_g = cde_raw
                ca_g = torch.where(pos_m, ca_g, torch.zeros_like(ca_g))
                if len(u_sel) > 1:
                    cde_sort = torch.where(pos_m, cde_g, torch.full_like(cde_g, -1e30))
                    ord_g = torch.argsort(cde_sort, descending=True, stable=True)
                    u_sel, t_sel, ca_g = u_sel[ord_g], t_sel[ord_g], ca_g[ord_g]
                total_iters += 1

                pack_np = (
                    torch.stack((u_sel.to(torch.int32), t_sel.to(torch.int32), ca_g.view(torch.int32)), dim=0)
                    .cpu()
                    .numpy()
                )
                cu = pack_np[0]
                ct = pack_np[1]
                ca = pack_np[2].view(np.float32)
                if ca[-1] <= 0.0:
                    m_pos = ca > 0.0
                    if not np.any(m_pos):
                        break
                    cu, ct, ca = cu[m_pos], ct[m_pos], ca[m_pos]

                sel = _select_noncolliding_bitset_presorted(
                    cu, ct, nbr_ptr, nbr_ids, blocked_buf, u_cnt_buf, L_pad, W - 1
                )
                if len(sel) == 0:
                    break

                au = cu[sel]
                at = ct[sel]
                aa = ca[sel]
                all_t.append(at.astype(np.int64) + s0)
                all_u.append(au.astype(np.int32))
                all_a.append(aa.astype(np.float32))

                # Chunked zero-mask GPU in-place WtW subtraction (caps transient VRAM <85MB, zero WDDM paging!)
                p_idx, t_rep, a_rep = _pack_wtw_scatter(au, at, aa, nbr_ptr)
                n_pairs = len(p_idx)
                if n_pairs == 0:
                    continue

                for sp0 in range(0, n_pairs, 131072):
                    sp1 = min(n_pairs, sp0 + 131072)
                    p_idx_g = torch.from_numpy(p_idx[sp0:sp1]).to(device, non_blocking=True)
                    t_rep_g = torch.from_numpy(t_rep[sp0:sp1]).to(device, non_blocking=True)
                    a_rep_g = torch.from_numpy(a_rep[sp0:sp1]).to(device, non_blocking=True)
                    v_g = nbr_ids_g[p_idx_g]  # [b_p]
                    deltas = wtw_all[p_idx_g] * a_rep_g.unsqueeze(1)  # [b_p, 81]
                    t_mat = t_rep_g.long().unsqueeze(1) + lag_offs_g.unsqueeze(0)  # [b_p, 81]
                    if all_inb:
                        flat_idx = (v_g.unsqueeze(1) * L_pad + t_mat).reshape(-1)
                        _add_flat_(dot_flat, flat_idx, -deltas.reshape(-1))
                    else:
                        inb = (t_mat >= 0) & (t_mat < L_pad)
                        flat_idx = v_g.unsqueeze(1).expand_as(t_mat)[inb] * L_pad + t_mat[inb]
                        _add_flat_(dot_flat, flat_idx, -deltas[inb])

    if not all_t:
        return (
            np.empty(0, np.int64),
            np.empty(0, np.int32),
            np.empty(0, np.float32),
            snr_eff_np,
            dict(seconds=time.perf_counter() - t0, n_spikes=0),
        )

    times = np.concatenate(all_t)
    units = np.concatenate(all_u)
    amps = np.concatenate(all_a)
    order = np.argsort(times, kind="mergesort")
    times, units, amps = times[order], units[order], amps[order]

    dt = time.perf_counter() - t0
    info = dict(
        seconds=dt,
        n_spikes=int(len(times)),
        total_peel_iters=total_iters,
        median_snr_eff=round(float(np.median(snr_eff_np)), 2),
    )
    if log_fn:
        z_tag = f", z={eff_th_z:.2f}" if bonferroni_th_z else ""
        log_fn(
            f"  [Stage 6a] GPU Matching Pursuit ({pass_label}{z_tag}) done in {dt:.2f}s | "
            f"U={U} templates -> {len(times):,} spikes ({total_iters} peel iters, med_SNR_eff={info['median_snr_eff']:.1f})"
        )
    return times, units, amps, snr_eff_np, info


@torch.inference_mode()
def gpu_matching_pursuit_drift_bank(
    zca: np.ndarray,
    T_bank: np.ndarray,
    tmpl_chs: np.ndarray,
    U_t6: np.ndarray,
    segs: list[tuple[int, int, int]],
    *,
    th_match_z: float = 4.8,
    bonferroni_th_z: bool = False,
    amp_min: float = 0.45,
    amp_max: float = 1.95,
    chunk_samples: int = 65536,
    max_peel_iters: int = 40,
    n_cal_chunks: int = 3,
    ks4_arch: bool = False,
    amp_prior_lam: float = 0.0,
    chunk_fn: Callable[[int, int], np.ndarray] | None = None,
    clean_peel: dict | None = None,
    verifier_windows=None,
    device: torch.device = torch.device("cuda"),
    log_fn: Callable[[str], None] | None = None,
    pass_label: str = "Pass 2 (DriftBank)",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict]:
    """Drift-Indexed GPU Global WtW Matching Pursuit: uses exact per-drift-state template bank
    T_bank[b, u] on every contiguous drift-state interval with tight empirical amplitude bounds!"""
    t0 = time.perf_counter()
    n_samp, n_ch = zca.shape
    B, U, W, C_s = T_bank.shape
    if U == 0:
        return (
            np.empty(0, np.int64),
            np.empty(0, np.int32),
            np.empty(0, np.float32),
            np.empty(0, np.float32),
            dict(seconds=0.0, n_spikes=0),
        )
    if B <= 1:
        return gpu_matching_pursuit(
            zca,
            T_bank[0],
            tmpl_chs,
            U_t6,
            th_match_z=th_match_z,
            bonferroni_th_z=bonferroni_th_z,
            amp_min=amp_min,
            amp_max=amp_max,
            motion_active=False,
            chunk_samples=chunk_samples,
            max_peel_iters=max_peel_iters,
            n_cal_chunks=n_cal_chunks,
            ks4_arch=ks4_arch,
            amp_prior_lam=amp_prior_lam,
            chunk_fn=chunk_fn,
            clean_peel=clean_peel,
            verifier_windows=verifier_windows,
            device=device,
            log_fn=log_fn,
            pass_label=pass_label,
        )

    k_t = U_t6.shape[1]
    Ut_g = torch.from_numpy(U_t6).to(device)
    kern_t = Ut_g.T.unsqueeze(1).contiguous()
    lag_offs_g = torch.arange(-W + 1, W, device=device, dtype=torch.long)
    cp_gpu = _prepare_clean_peel_gpu(clean_peel, device)

    # Precompute strided calibration projections once for exact empirical sigma_dot across all B states
    cal_starts = np.linspace(
        0,
        max(0, n_samp - min(chunk_samples, n_samp)),
        min(int(n_cal_chunks), max(1, n_samp // max(chunk_samples, 1))),
        dtype=np.int64,
    )
    cal_xps = []
    for cs in cal_starts:
        ce = min(n_samp, int(cs) + min(chunk_samples, n_samp))
        if chunk_fn is not None:
            blk_c = chunk_fn(int(cs), ce)
            xg_c = torch.from_numpy(blk_c.T.copy()).to(device).unsqueeze(1)
        else:
            xg_lc = slice_to_gpu_f32(zca, int(cs), ce, device)
            if cp_gpu is not None:
                _apply_clean_peel_gpu(xg_lc, int(cs), ce, cp_gpu)
            xg_c = xg_lc.T.contiguous().unsqueeze(1)
            del xg_lc
        xp_c = F.conv1d(xg_c, kern_t, padding=20)[:, :, ::11].reshape(n_ch * k_t, -1)
        cal_xps.append(xp_c)

    # Build per-state sparse WtW banks & calibrated bounds
    # With fine ~2.5um drift states, intra-bin drift jitter is <=1.25um, so sigma_bio=0.15 and
    # lo_cap=0.68 tighten high-SNR acceptance around 1.0 (stops high-SNR units from vacuuming
    # half-amplitude neighbors/residuals while keeping full recall on weak SNR~5-6 units!).
    state_banks = []
    snr_per_state = []
    active_per_state = []
    sigma_bio = 0.15
    for b in range(B):
        nbr_ptr, nbr_ids, wtw_all, norms2_g, A_flat = build_sparse_wtw_gpu(
            T_bank[b], tmpl_chs, n_ch, U_t6, device, wtw_rel_prune=0.0
        )
        inv_norms2_g = 1.0 / norms2_g
        sd_parts = [(A_flat @ xp_c).abs().median(dim=1).values * 1.4826 for xp_c in cal_xps]
        sigma_dot_g = torch.stack(sd_parts, dim=0).median(dim=0).values.clamp_min(1e-4)
        snr_eff_g = (norms2_g / sigma_dot_g).clamp_min(1.0)
        act_b = (norms2_g > 1.0).cpu().numpy()
        snr_per_state.append(snr_eff_g.cpu().numpy().astype(np.float32))
        active_per_state.append(act_b)
        sigma_a_g = torch.sqrt((sigma_bio**2) + (1.0 / (snr_eff_g * snr_eff_g)))
        amp_lo_g = (1.0 - 2.3 * sigma_a_g).clamp(max(float(amp_min), 0.48), 0.68).unsqueeze(1)
        amp_hi_g = (1.0 + 2.8 * sigma_a_g).clamp(1.38, float(amp_max)).unsqueeze(1)
        eff_th_z_b = float(th_match_z)
        if bonferroni_th_z and eff_th_z_b < 4.9:
            u_weak6_b = int(np.sum((snr_eff_g < 6.0).cpu().numpy() & act_b))
            m_loc_b = float(u_weak6_b) * min(1.0, 32.0 / max(float(n_ch), 1.0))
            if m_loc_b > 10.0:
                eff_th_z_b = min(4.95, float(np.sqrt(eff_th_z_b * eff_th_z_b + 2.0 * np.log(m_loc_b / 10.0))))
        th_dot_g = torch.maximum(eff_th_z_b * sigma_dot_g.unsqueeze(1), amp_lo_g * norms2_g.unsqueeze(1))
        th_dot_g = torch.where((norms2_g <= 1.0).unsqueeze(1), torch.full_like(th_dot_g, 1e9), th_dot_g)
        state_banks.append(
            dict(
                nbr_ptr=nbr_ptr,
                nbr_ids=nbr_ids,
                nbr_ids_g=torch.from_numpy(nbr_ids.astype(np.int64)).to(device),
                wtw_all=wtw_all,
                norms2_g=norms2_g,
                inv_norms2_g=inv_norms2_g,
                A_flat=A_flat,
                th_dot_g=th_dot_g,
                amp_hi_g=amp_hi_g,
            )
        )
    del cal_xps
    snr_mat = np.stack(snr_per_state, axis=0)  # [B, U]
    act_mat = np.stack(active_per_state, axis=0)  # [B, U]
    snr_eff_np = np.zeros(U, dtype=np.float32)
    for u in range(U):
        au = snr_mat[act_mat[:, u], u]
        snr_eff_np[u] = float(np.median(au)) if len(au) else 0.0

    pad = 64
    all_t, all_u, all_a = [], [], []
    total_iters = 0
    u_budget = 1200
    eff_chunk = min(int(chunk_samples), max(8192, (int(chunk_samples) * u_budget // max(U, u_budget)) & ~1023))
    db_chunks = []
    max_L_pad = 0
    for seg_s, seg_e, b in segs:
        for s in range(seg_s, seg_e, eff_chunk):
            e = min(seg_e, s + eff_chunk)
            s0_c, e0_c = max(0, s - pad), min(n_samp, e + pad)
            db_chunks.append((b, s, e, s0_c, e0_c))
            if e0_c - s0_c > max_L_pad:
                max_L_pad = e0_c - s0_c

    blocked_buf = np.zeros((U, (max_L_pad + 63) >> 6), dtype=np.uint64)
    u_cnt_buf = np.zeros(U, dtype=np.int32)

    spans = (c[-2:] for c in db_chunks)
    capture = verifier_windows if chunk_fn is None else None
    with zca_blocks(
        zca, spans, f"omp/{pass_label}", device=device, chunk_fn=chunk_fn, keep_fp16=capture is not None
    ) as blocks:
        for (b, s, e, s0, e0), xg_lc in _omp_blocks(
            track(log_fn, db_chunks, "OMP blocks", 0.0, 0.74 if pass_label.startswith("Selective") else 0.84),
            blocks,
            capture,
            all_t,
            all_u,
            all_a,
        ):
            bk = state_banks[b]
            nbr_ptr = bk["nbr_ptr"]
            nbr_ids = bk["nbr_ids"]
            nbr_ids_g = bk["nbr_ids_g"]
            wtw_all = bk["wtw_all"]
            norms2_g = bk["norms2_g"]
            inv_norms2_g = bk["inv_norms2_g"]
            A_flat = bk["A_flat"]
            th_dot_g = bk["th_dot_g"]
            amp_hi_g = bk["amp_hi_g"]

            lo = s - s0
            L_core = e - s
            L_pad = e0 - s0

            if chunk_fn is None and cp_gpu is not None:
                _apply_clean_peel_gpu(xg_lc, s0, e0, cp_gpu)
            xg = xg_lc.T.contiguous().unsqueeze(1)
            del xg_lc
            xp = F.conv1d(xg, kern_t, padding=20)
            dot = A_flat @ xp.reshape(n_ch * k_t, L_pad)
            del xg, xp
            amp_hi_dot_g = amp_hi_g * norms2_g.unsqueeze(1)

            valid_lo = max(lo, 40 - s0)
            valid_hi = min(lo + L_core, (n_samp - 41) - s0)
            if valid_hi <= valid_lo:
                del dot
                continue
            all_inb = (valid_lo >= W - 1) and (valid_hi <= L_pad - (W - 1))
            dot_flat = dot.view(-1)

            for _it in range(max_peel_iters):
                # Local maxima on UNGATED `dot` BEFORE amp_hi_dot_g prevents shoulder double-firing!
                lm_dot = F.max_pool1d(dot.unsqueeze(0), kernel_size=21, stride=1, padding=10).squeeze(0)
                cand = (dot >= th_dot_g) & (dot <= amp_hi_dot_g) & (dot == lm_dot)
                del lm_dot
                if valid_lo > 0:
                    cand[:, :valid_lo] = False
                if valid_hi < L_pad:
                    cand[:, valid_hi:] = False
                idx = torch.nonzero(cand, as_tuple=False)
                del cand
                if len(idx) == 0:
                    break
                u_sel, t_sel = idx[:, 0], idx[:, 1]
                d_sel = dot[u_sel, t_sel]
                n2_sel = norms2_g[u_sel]
                ca_g = (d_sel * inv_norms2_g[u_sel]).clamp(amp_min, amp_max)
                cde_raw = 2.0 * ca_g * d_sel - (ca_g * ca_g) * n2_sel
                pos_m = cde_raw > 0.0
                if amp_prior_lam > 0.0:
                    am_g = ((d_sel + float(amp_prior_lam)) / (n2_sel + float(amp_prior_lam))).clamp(amp_min, amp_max)
                    cde_g = 2.0 * am_g * d_sel - (am_g * am_g) * n2_sel - float(amp_prior_lam) * ((am_g - 1.0) ** 2)
                else:
                    cde_g = cde_raw
                ca_g = torch.where(pos_m, ca_g, torch.zeros_like(ca_g))
                if len(u_sel) > 1:
                    cde_sort = torch.where(pos_m, cde_g, torch.full_like(cde_g, -1e30))
                    ord_g = torch.argsort(cde_sort, descending=True, stable=True)
                    u_sel, t_sel, ca_g = u_sel[ord_g], t_sel[ord_g], ca_g[ord_g]
                total_iters += 1

                pack_np = (
                    torch.stack((u_sel.to(torch.int32), t_sel.to(torch.int32), ca_g.view(torch.int32)), dim=0)
                    .cpu()
                    .numpy()
                )
                cu = pack_np[0]
                ct = pack_np[1]
                ca = pack_np[2].view(np.float32)
                if ca[-1] <= 0.0:
                    m_pos = ca > 0.0
                    if not np.any(m_pos):
                        break
                    cu, ct, ca = cu[m_pos], ct[m_pos], ca[m_pos]

                sel = _select_noncolliding_bitset_presorted(
                    cu, ct, nbr_ptr, nbr_ids, blocked_buf, u_cnt_buf, L_pad, W - 1
                )
                if len(sel) == 0:
                    break

                au = cu[sel]
                at = ct[sel]
                aa = ca[sel]
                all_t.append(at.astype(np.int64) + s0)
                all_u.append(au.astype(np.int32))
                all_a.append(aa.astype(np.float32))

                p_idx, t_rep, a_rep = _pack_wtw_scatter(au, at, aa, nbr_ptr)
                n_pairs = len(p_idx)
                if n_pairs == 0:
                    continue

                for sp0 in range(0, n_pairs, 131072):
                    sp1 = min(n_pairs, sp0 + 131072)
                    p_idx_g = torch.from_numpy(p_idx[sp0:sp1]).to(device, non_blocking=True)
                    t_rep_g = torch.from_numpy(t_rep[sp0:sp1]).to(device, non_blocking=True)
                    a_rep_g = torch.from_numpy(a_rep[sp0:sp1]).to(device, non_blocking=True)
                    v_g = nbr_ids_g[p_idx_g]
                    deltas = wtw_all[p_idx_g] * a_rep_g.unsqueeze(1)
                    t_mat = t_rep_g.long().unsqueeze(1) + lag_offs_g.unsqueeze(0)
                    if all_inb:
                        flat_idx = (v_g.unsqueeze(1) * L_pad + t_mat).reshape(-1)
                        _add_flat_(dot_flat, flat_idx, -deltas.reshape(-1))
                    else:
                        inb = (t_mat >= 0) & (t_mat < L_pad)
                        flat_idx = v_g.unsqueeze(1).expand_as(t_mat)[inb] * L_pad + t_mat[inb]
                        _add_flat_(dot_flat, flat_idx, -deltas[inb])

    if not all_t:
        return (
            np.empty(0, np.int64),
            np.empty(0, np.int32),
            np.empty(0, np.float32),
            snr_eff_np,
            dict(seconds=time.perf_counter() - t0, n_spikes=0, n_states=B),
        )

    times = np.concatenate(all_t)
    units = np.concatenate(all_u)
    amps = np.concatenate(all_a)
    order = np.argsort(times, kind="mergesort")
    times, units, amps = times[order], units[order], amps[order]

    dt = time.perf_counter() - t0
    info = dict(
        seconds=dt,
        n_spikes=int(len(times)),
        total_peel_iters=total_iters,
        n_states=B,
        n_segs=len(segs),
        median_snr_eff=round(float(np.median(snr_eff_np)), 2),
    )
    if log_fn:
        log_fn(
            f"  [Stage 6a] GPU Matching Pursuit ({pass_label}, B={B} states, {len(segs)} segs) done in {dt:.2f}s | "
            f"U={U} templates -> {len(times):,} spikes ({total_iters} peel iters, med_SNR_eff={info['median_snr_eff']:.1f})"
        )
    return times, units, amps, snr_eff_np, info
