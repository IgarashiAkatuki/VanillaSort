"""Denoise and re-estimate templates from aligned snippets."""

from __future__ import annotations

import math
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .peeling import _extract_peeled_waves_sequential, _pack_reestimate_jobs


def denoise_template_channels(
    tpl: np.ndarray,
    n_eff: float,
    *,
    is_huber: bool = False,
    svd_shrink: bool = True,
) -> np.ndarray:
    """Physically calibrated multi-channel template denoiser:
    1) Dynamic energy-ranked channel activation (NEVER hardcoded [:, 4:], works under large drift!)
       using exact n_eff-calibrated median/Huber white-noise energy floor + relative-peak gate.
    2) James-Stein soft shrinkage on surviving outer channels (eliminates outer-channel norm inflation).
    3) Marchenko-Pastur SVD low-rank soft shrinkage on active [W, C_act] submatrix (rank-1 intact).
    """
    out = tpl.astype(np.float32, copy=True)
    W, C_s = out.shape
    if C_s <= 1:
        return out
    var_scale = 1.05 if is_huber else (0.5 * math.pi)
    n_c = max(float(n_eff), 4.0)
    sigma_s = math.sqrt(var_scale / n_c)
    e_noise = float(W) * (sigma_s * sigma_s)

    ch_e = np.sum(out.astype(np.float64) ** 2, axis=0)
    ch_pk = np.max(np.abs(out), axis=0)
    ord_c = np.argsort(-ch_e)
    e_max = float(ch_e[ord_c[0]])
    if e_max < 1e-8:
        out.fill(0.0)
        return out

    e_floor = max(1.8, 1.55 * e_noise)
    min_keep = min(2, C_s)
    active = np.zeros(C_s, dtype=bool)
    active[ord_c[:min_keep]] = True
    for r in range(min_keep, C_s):
        c = int(ord_c[r])
        ec = float(ch_e[c])
        if ec < e_floor:
            continue
        if ec < 0.015 * e_max and float(ch_pk[c]) < 1.15:
            continue
        active[c] = True
        w_js = math.sqrt(max(0.0, 1.0 - 0.80 * e_noise / max(ec, 1e-6)))
        out[:, c] *= float(w_js)
    out[:, ~active] = 0.0

    if svd_shrink:
        act_idx = np.flatnonzero(active)
        c_act = len(act_idx)
        if c_act >= 3:
            sub = out[:, act_idx].astype(np.float64)
            u_m, s_v, vt_m = np.linalg.svd(sub, full_matrices=False)
            s_edge = 0.85 * sigma_s * (math.sqrt(float(W)) + math.sqrt(float(c_act)))
            s_new = s_v.copy()
            if len(s_new) > 1:
                s_new[1:] = np.sqrt(np.maximum(0.0, s_v[1:] ** 2 - s_edge * s_edge))
            out[:, act_idx] = ((u_m * s_new[None, :]) @ vt_m).astype(np.float32)
    return out


def _robust_aligned_template(waves: np.ndarray) -> np.ndarray:
    """Huber-weighted + 3-point Lagrange sub-sample micro-aligned template estimator.
    Achieves ~95% Gaussian efficiency (vs 63.7% for median) while rejecting collisions & jitter!"""
    n, W, C_s = waves.shape
    m0 = np.median(waves, axis=0).astype(np.float32)
    if n < 12 or W < 5:
        return m0
    # Active core channels in [-10..+10]
    w_sl = slice(max(0, W // 2 - 10), min(W, W // 2 + 11))
    ch_e = np.sum(m0[w_sl] ** 2, axis=0)
    k_c = min(6, C_s)
    top_c = np.argsort(-ch_e)[:k_c]
    m_core = m0[w_sl][:, top_c]  # [21, k_c]
    w_core = waves[:, w_sl, :][:, :, top_c]  # [n, 21, k_c]

    diff = w_core - m_core[None, :, :]
    r = np.sqrt(np.sum(diff * diff, axis=(1, 2)) + 1e-8)
    r_med = float(np.median(r))
    r_mad = float(1.4826 * np.median(np.abs(r - r_med))) + 1e-4
    c_hub = r_med + 1.5 * r_mad
    wt = np.minimum(1.0, c_hub / np.maximum(r, 1e-6)).astype(np.float32)
    wt /= max(float(wt.sum()), 1e-8)

    # Sub-sample temporal micro-alignment via central derivative + 3-point Lagrange fractional shift
    dT = np.zeros_like(m_core)
    dT[1:-1] = 0.5 * (m_core[2:] - m_core[:-2])
    dT_e = float(np.sum(dT * dT))
    if dT_e >= 4.0:
        dt = np.clip(np.einsum("ntc,tc->n", diff, dT) / (dT_e + 1e-4), -0.75, 0.75).astype(np.float32)
        # Keep mean shift anchored at 0 so template peak timing never drifts!
        dt -= float(np.sum(wt * dt))
        dt = np.clip(dt, -0.75, 0.75)
        w_al = waves.copy()
        wm = waves[:, :-2, :]
        wc = waves[:, 1:-1, :]
        wp = waves[:, 2:, :]
        d1 = 0.5 * (wp - wm)
        d2 = wp - 2.0 * wc + wm
        dt_b = dt[:, None, None]
        w_al[:, 1:-1, :] = wc - dt_b * d1 + (0.5 * dt_b * dt_b) * d2
        return np.tensordot(wt, w_al, axes=(0, 0)).astype(np.float32)
    return np.tensordot(wt, waves, axes=(0, 0)).astype(np.float32)


def reestimate_peeled_templates(
    zca: np.ndarray,
    times: np.ndarray,
    units: np.ndarray,
    amps: np.ndarray,
    templates: np.ndarray,
    tmpl_chs: np.ndarray,
    max_per_unit: int = 300,
    update_mask: np.ndarray | None = None,
    adaptive_denoise: bool = False,
    driftbank_v2: bool = False,
) -> np.ndarray:
    """Re-estimate unbiased multi-channel templates using peeled residuals + own template (removes collisions!).
    Uses time-sequential chunked Numba peeling so CompactF16 RAM/memmap buffers have zero random page faults."""
    U, W, C_s = templates.shape
    new_tmpls = templates.copy()
    if len(times) == 0 or U == 0:
        return new_tmpls
    ord_u = np.argsort(units, kind="mergesort")
    u_s = units[ord_u]
    uniq_u, starts, counts = np.unique(u_s, return_index=True, return_counts=True)
    n_ch = zca.shape[1]
    jobs: list[tuple[int, np.ndarray]] = []
    for u, st, cnt in zip(uniq_u, starts, counts):
        u_i = int(u)
        if cnt < 10 or u_i >= U or (update_mask is not None and not bool(update_mask[u_i])):
            continue
        idxs = ord_u[st : st + cnt]
        if len(idxs) > max_per_unit:
            idxs = idxs[np.linspace(0, len(idxs) - 1, max_per_unit, dtype=int)]
        jobs.append((u_i, idxs.astype(np.int64)))
    if not jobs:
        return new_tmpls

    ch_luts = np.full((U, n_ch), -1, dtype=np.int32)
    loc_arange = np.arange(C_s, dtype=np.int32)
    for u_i in range(U):
        ch_luts[u_i, tmpl_chs[u_i]] = loc_arange
    T4 = np.ascontiguousarray(templates[None, :, :, :], dtype=np.float32)

    from .buffers import CompactF16Array

    is_mm_s = isinstance(zca, np.memmap) or (isinstance(zca, CompactF16Array) and isinstance(zca._data, np.memmap))
    max_batch_waves = 700000 if is_mm_s else 250000
    raw = _pack_reestimate_jobs(zca, times, units, tmpl_chs, [j[1] for j in jobs], max_batch_waves, W)
    packed_pos = 0
    j_pos = 0
    while j_pos < len(jobs):
        b_jobs: list[tuple[int, int, int]] = []
        idx_parts: list[np.ndarray] = []
        u_parts: list[np.ndarray] = []
        tot_w = 0
        while j_pos < len(jobs):
            u_i, idxs = jobs[j_pos]
            n_j = len(idxs)
            if tot_w > 0 and tot_w + n_j > max_batch_waves:
                break
            b_jobs.append((u_i, tot_w, tot_w + n_j))
            idx_parts.append(idxs)
            u_parts.append(np.full(n_j, u_i, dtype=np.int32))
            tot_w += n_j
            j_pos += 1
        ev_idxs = np.concatenate(idx_parts)
        ev_units = np.concatenate(u_parts)
        ev_states = np.zeros(tot_w, dtype=np.int32)
        all_waves = _extract_peeled_waves_sequential(
            zca,
            times,
            units,
            amps,
            T4,
            tmpl_chs,
            ch_luts,
            ev_idxs,
            ev_units,
            ev_states,
            packed=None if raw is None else raw[packed_pos : packed_pos + tot_w],
        )
        packed_pos += tot_w
        n_w_re = max(1, min(16, max(1, (os.cpu_count() or 4) - 2)))

        def _fit_one_static(job_item: tuple[int, int, int]) -> None:
            u_i_, w0_, w1_ = job_item
            waves = all_waves[w0_:w1_]
            tpl = _robust_aligned_template(waves) if driftbank_v2 else np.median(waves, axis=0).astype(np.float32)
            if adaptive_denoise:
                tpl = denoise_template_channels(tpl, w1_ - w0_, is_huber=driftbank_v2)
            else:
                ch_e = np.sum(tpl**2, axis=0)
                tpl[:, 4:] *= (ch_e[4:] >= 2.5)[None, :]
            if float(np.linalg.norm(tpl)) > 1.0:
                new_tmpls[u_i_] = tpl

        if n_w_re > 1 and len(b_jobs) >= 16:
            with ThreadPoolExecutor(max_workers=min(n_w_re, len(b_jobs))) as t_pool:
                list(t_pool.map(_fit_one_static, b_jobs))
        else:
            for jb_ in b_jobs:
                _fit_one_static(jb_)
        del all_waves
    return new_tmpls
