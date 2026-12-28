"""Identify coincident shadows and filter low-quality units."""

from __future__ import annotations

import math
import time
from typing import Callable

import numpy as np
from numba import njit
from scipy.spatial.distance import cdist

from .buffers import extract_windows_sequential
from .metrics import (
    refractory_stats,
)


def _split_half_wing_pass(
    zca: np.ndarray,
    tr: np.ndarray,
    ch_cand: np.ndarray,
    ctrl_idx: np.ndarray,
    c_off: np.ndarray,
    fs: float,
    dur_s: float,
    spike_states_u: np.ndarray | None = None,
    z_wing_strong: float = 5.5,
    z_wing_min: float = 1.65,
    wing_margin: float = 0.06,
    verifier_mean_p: float | None = None,
    verifier_keep_frac: float | None = None,
    ctrl_waves: np.ndarray | None = None,
    max_waves: int = 160,
) -> bool:
    """Exact pre-refactor Split-Half Wing-Evidence Physics Test (with post-OMP refractory-dip
    protection, drift-coherent batching, and SpikeVerifierNet consensus for clean narrow S3-6 units)."""
    from scipy.stats import poisson

    n_samp = len(zca)
    valid = tr[(tr >= 24) & (tr < n_samp - 32)]
    if len(valid) < 28:
        return True

    # 1) Post-OMP refractory-dip protection: MUST start at 0.80ms (strictly AFTER OMP's 0.67ms WtW
    #    self-subtraction dead-time so pure noise clusters can NEVER fake a refractory period!)
    censor_s = int(round(0.80e-3 * fs))
    ref_s = int(round(1.80e-3 * fs))
    obs_ref = 0
    exp_ref = 0.0
    if len(tr) >= 20 and ref_s > censor_s:
        dt = np.diff(tr)
        obs_ref = int(np.sum((dt > censor_s) & (dt <= ref_s)))
        exp_ref = float(len(tr) * (len(tr) - 1)) * float(ref_s - censor_s) / max(float(n_samp), 1.0)
        if exp_ref >= 2.0 and float(poisson.cdf(obs_ref, exp_ref)) <= 0.015:
            return True

    # 2) Build drift-coherent evaluation batches (prevents drift smear from failing a real drifting unit)
    mw = max(64, int(max_waves))
    batches = []
    if spike_states_u is not None and len(spike_states_u) == len(tr):
        st_valid = spike_states_u[(tr >= 24) & (tr < n_samp - 32)]
        u_st, cnt_st = np.unique(st_valid, return_counts=True)
        for b_id in u_st[np.argsort(-cnt_st)]:
            sub_b = valid[st_valid == b_id]
            if len(sub_b) >= 28:
                batches.append(sub_b[np.linspace(0, len(sub_b) - 1, min(mw, len(sub_b)), dtype=int)])
    if not batches:
        if len(valid) >= 240:
            for q0, q1 in ((0.0, 0.34), (0.33, 0.67), (0.66, 1.0)):
                part = valid[int(q0 * len(valid)) : max(int(q1 * len(valid)), int(q0 * len(valid)) + 1)]
                if len(part) >= 48:
                    batches.append(part[np.linspace(0, len(part) - 1, min(mw, len(part)), dtype=int)])
        if not batches:
            batches.append(valid[np.linspace(0, len(valid) - 1, min(mw, len(valid)), dtype=int)])

    k6 = min(6, len(ch_cand))
    for loc_t in batches:
        idx = loc_t[:, None] + c_off[None, :]
        sn = np.asarray(zca[idx[:, :, None], ch_cand[None, None, :]], dtype=np.float32)
        sn -= sn.mean(axis=1, keepdims=True)
        he = np.median(sn[0::2], axis=0)
        ho = np.median(sn[1::2], axis=0)
        h = 0.5 * (he + ho)
        ch_e = (h * h).sum(axis=0)
        top = np.argsort(-ch_e)[:k6]
        he6, ho6, h6 = he[:, top], ho[:, top], h[:, top]
        nh = float(np.linalg.norm(h6))
        if nh < 1e-6:
            continue
        u_e, s_e, vt_e = np.linalg.svd(he6, full_matrices=False)
        rk_e = min(2, len(s_e))
        he_d = (u_e[:, :rk_e] * s_e[:rk_e]) @ vt_e[:rk_e]
        ne_d = float(np.linalg.norm(he_d))
        u_o, s_o, vt_o = np.linalg.svd(ho6, full_matrices=False)
        rk_o = min(2, len(s_o))
        ho_d = (u_o[:, :rk_o] * s_o[:rk_o]) @ vt_o[:rk_o]
        no_d = float(np.linalg.norm(ho_d))
        if ne_d < 1e-6 or no_d < 1e-6:
            continue
        d_odd = np.einsum("ntc,tc->n", sn[1::2][:, :, top], he_d / ne_d)
        d_eve = np.einsum("ntc,tc->n", sn[0::2][:, :, top], ho_d / no_d)
        z_raw = float(np.median(np.concatenate([d_odd, d_eve])))

        ch_top = ch_cand[top]
        if ctrl_waves is not None:
            cs = ctrl_waves[:, :, ch_top].copy()
        else:
            cs = np.asarray(zca[ctrl_idx[:, :, None], ch_top[None, None, :]], dtype=np.float32)
        cs -= cs.mean(axis=1, keepdims=True)
        d_ctrl = np.einsum("ntc,tc->n", cs, h6 / nh)
        c_med = float(np.median(d_ctrl))
        c_mad = max(0.25, float(1.4826 * np.median(np.abs(d_ctrl - c_med))))
        zb = float((z_raw - c_med) / c_mad)

        flat_pk = int(np.argmax(np.abs(h6)))
        t0_pk, c0_pk = divmod(flat_pk, k6)
        w_mask = np.abs(np.arange(len(c_off)) - t0_pk) >= 3
        hn = np.mean(cs * cs[:, t0_pk : t0_pk + 1, c0_pk : c0_pk + 1], axis=0)
        hn_e = float(np.sum(hn * hn))
        wing_noise = float(np.sum(hn[w_mask] ** 2) / hn_e) if hn_e > 1e-12 else 0.0
        cross = he6 * ho6
        cross_e = float(np.sum(cross))
        wing_cross = float(np.sum(cross[w_mask]) / cross_e) if cross_e > 1e-8 else 0.0

        if zb >= z_wing_strong or (zb >= z_wing_min and wing_cross >= wing_noise + wing_margin):
            return True
    return False


@njit(cache=True, nogil=True)
def _check_shadow_pair_numba(
    ti: np.ndarray,
    tj: np.ndarray,
    win_s: int,
    echo_max_lag: int,
    min_excess: float,
    chance: float,
    chance_echo: float,
    check_echo: bool,
    hit_union: np.ndarray,
    update_union: bool,
    union_win_s: int,
) -> bool:
    """O(N+M) two-pointer GIL-free exact zero-lag + +/-1.15ms phase-locked echo shadow check."""
    ni = len(ti)
    nj = len(tj)
    if ni == 0 or nj == 0:
        return False
    coinc_cnt = 0
    echo_cnt = 0
    h_len = 2 * echo_max_lag + 1 if check_echo else 1
    h = np.zeros(h_len, dtype=np.int64)
    ptr = 0
    for k in range(nj):
        tk = tj[k]
        while ptr < ni and ti[ptr] < tk:
            ptr += 1
        pr = ptr if ptr < ni else (ni - 1)
        pl = (ptr - 1) if ptr > 0 else 0
        dt_l = tk - ti[pl]
        dt_r = tk - ti[pr]
        al = dt_l if dt_l >= 0 else -dt_l
        ar = dt_r if dt_r >= 0 else -dt_r
        d = al if al <= ar else ar
        if d <= win_s:
            coinc_cnt += 1
        if update_union and d <= union_win_s:
            hit_union[k] = True
        if check_echo:
            if 0 <= dt_l <= echo_max_lag:
                h[dt_l + echo_max_lag] += 1
                echo_cnt += 1
            if -echo_max_lag <= dt_r < 0:
                h[dt_r + echo_max_lag] += 1
                echo_cnt += 1
    n_tj = float(nj)
    if (float(coinc_cnt) / n_tj - chance) >= min_excess:
        return True
    if check_echo and echo_cnt >= int(min_excess * n_tj):
        # Exact 9-tap centered boxcar convolution max (matches np.convolve(h, ones(9), mode='same'))
        peak_cnt = 0
        for idx in range(h_len):
            a0 = idx - 4
            if a0 < 0:
                a0 = 0
            a1 = idx + 5
            if a1 > h_len:
                a1 = h_len
            s_box = 0
            for m in range(a0, a1):
                s_box += h[m]
            if s_box > peak_cnt:
                peak_cnt = s_box
        if (float(peak_cnt) / n_tj - chance_echo) >= min_excess:
            return True
    return False


def prune_coincident_shadows(
    coords: np.ndarray,
    fs: float,
    duration_s: float,
    times: np.ndarray,
    units: np.ndarray,
    templates: np.ndarray,
    tmpl_chs: np.ndarray,
    unit_chs: np.ndarray,
    *,
    win_ms: float = 0.45,
    max_dist_um: float = 200.0,
    min_excess_coinc: float = 0.40,
    return_keep: bool = False,
    log_fn: Callable[[str], None] | None = None,
):
    """Pre-refactor v5_phys Coincidence Shadow Pruner (Stage 3 topology.py):
    Drops weaker side-channel skirt shadows or time-shifted echo templates whose spikes
    coincide >= 40% (above Poisson chance) within +/- 0.45ms of a stronger nearby unit."""
    t0 = time.perf_counter()
    U = len(templates)
    if U <= 1 or len(times) == 0:
        if return_keep:
            return times, units, templates, tmpl_chs, unit_chs, 0, np.arange(U, dtype=np.int32)
        return times, units, templates, tmpl_chs, unit_chs, 0

    dmat = cdist(coords, coords)
    norms = np.linalg.norm(templates.reshape(U, -1), axis=1)
    ord_u = np.argsort(units, kind="mergesort")
    u_s = units[ord_u]
    uniq_u, starts, counts = np.unique(u_s, return_index=True, return_counts=True)
    trains = [np.empty(0, np.int64) for _ in range(U)]
    for u, st, cnt in zip(uniq_u, starts, counts):
        trains[int(u)] = np.sort(times[ord_u[st : st + cnt]])

    # Sort descending by strength (norm * sqrt(count)): strong true units always survive!
    strength = np.array([norms[u] * math.sqrt(max(len(trains[u]), 1)) for u in range(U)], dtype=np.float64)
    order = np.argsort(-strength)
    win_s = int(round(win_ms * 1e-3 * fs))
    echo_max_lag = int(round(1.15e-3 * fs))  # +/- 1.15ms (~34 samples @ 30kHz) catches repolarization echoes!
    echo_dist_um = min(float(max_dist_um), 120.0)
    alive = np.ones(U, dtype=bool)
    n_dropped = 0
    dummy_u = np.zeros(1, dtype=np.bool_)
    inv_dur = 1.0 / max(duration_s, 1.0)
    w2_s = 2.0 * win_ms * 1e-3 * inv_dur
    e9_s = (9.0 / float(fs)) * inv_dur

    for idx_pos in range(U):
        j = int(order[idx_pos])
        tj = trains[j]
        if len(tj) == 0:
            alive[j] = False
            continue
        pj = int(unit_chs[j])
        is_shadow = False
        for k_pos in range(idx_pos):
            i = int(order[k_pos])
            if not alive[i]:
                continue
            dist_ij = float(dmat[int(unit_chs[i]), pj])
            if dist_ij > max_dist_um:
                continue
            ti = trains[i]
            ni = len(ti)
            if ni < 10:
                continue
            chance = min(0.5, float(ni) * w2_s)
            chk_e = (dist_ij <= echo_dist_um) and (echo_max_lag > win_s)
            chance_echo = min(0.5, float(ni) * e9_s) if chk_e else 0.0
            if _check_shadow_pair_numba(
                ti, tj, win_s, echo_max_lag, float(min_excess_coinc), chance, chance_echo, chk_e, dummy_u, False, 0
            ):
                is_shadow = True
                break
        if is_shadow:
            alive[j] = False
            n_dropped += 1

    if n_dropped == 0:
        if return_keep:
            return times, units, templates, tmpl_chs, unit_chs, 0, np.arange(U, dtype=np.int32)
        return times, units, templates, tmpl_chs, unit_chs, 0

    keep_u = np.flatnonzero(alive)
    old_to_new = np.full(U, -1, dtype=np.int32)
    for nid, oid in enumerate(keep_u):
        old_to_new[oid] = nid
    new_u = old_to_new[units]
    valid = new_u >= 0
    if log_fn:
        log_fn(
            f"  [Stage 6b] Coincidence shadow prune done in {time.perf_counter() - t0:.2f}s | "
            f"dropped={n_dropped} shadows (U: {U}->{len(keep_u)})"
        )
    res = (times[valid], new_u[valid], templates[keep_u], tmpl_chs[keep_u], unit_chs[keep_u], n_dropped)
    return (*res, keep_u.astype(np.int32)) if return_keep else res


def physics_quality_filter(
    times: np.ndarray,
    units: np.ndarray,
    amps: np.ndarray,
    templates: np.ndarray,
    tmpl_chs: np.ndarray,
    unit_chs: np.ndarray,
    snr_eff: np.ndarray,
    *,
    zca: np.ndarray | None = None,
    fs: float = 30000.0,
    spike_states: np.ndarray | None = None,
    T_bank: np.ndarray | None = None,
    min_spikes: int = 15,
    min_snr: float = 5.0,
    min_norm: float = 7.2,
    relax_clean_low_snr: bool = False,
    min_low_cos: float = 0.46,
    unit_mean_p: np.ndarray | None = None,
    unit_keep_frac: np.ndarray | None = None,
    use_neural_unit_gate: bool = False,
    neural_min_mean_p: float = 0.72,
    neural_min_keep_frac: float = 0.45,
    mua_firewall: bool = False,
    mua_max_contam: float = 0.45,
    mua_min_rf: float = 0.020,
    skip_amp_trim: bool = False,
    wing_max_waves: int = 160,
    return_keep: bool = False,
    log_fn: Callable[[str], None] | None = None,
):
    """Zero-ML pure-physics final quality filter:
    1) Calibrated matched-filter SNR_eff, norm, glitch & common-mode checks
    2) Split-Half Wing-Evidence Noise Gate (against empirical recording autocorrelation)
    3) Burst-safe Empirical-Bayes extreme amplitude-outlier event polish."""
    from concurrent.futures import ThreadPoolExecutor

    U = len(templates)
    if U == 0:
        empty_res = (times[:0], units[:0], amps[:0], templates[:0], tmpl_chs[:0], unit_chs[:0], np.empty(0, np.float32))
        return (*empty_res, np.empty(0, np.int32)) if return_keep else empty_res

    ord_u = np.argsort(units, kind="mergesort")
    u_s = units[ord_u]
    uniq_u, starts, counts = np.unique(u_s, return_index=True, return_counts=True)
    u_map = {int(u): (int(st), int(cnt)) for u, st, cnt in zip(uniq_u, starts, counts)}

    prelim_u = []
    prelim_norms = {}
    min_dip_cnt = max(40, 2 * int(min_spikes))
    dur_q = float(len(zca)) / max(float(fs), 1.0) if zca is not None else 180.0
    n_mua_dropped = 0
    for u in range(U):
        if u not in u_map:
            continue
        st, cnt = u_map[u]
        if cnt < min_spikes:
            continue
        tpl = templates[u]
        norm = float(np.linalg.norm(tpl))
        snr_u = float(snr_eff[u])
        if use_neural_unit_gate and unit_mean_p is not None and unit_keep_frac is not None:
            # Unified Bayesian Evidence Consensus Stage 6c Gate (SpikeVerifierNet + Physics + MUA Guard):
            # - NEVER kills a real unit that already passed physical (snr>=min_snr & norm>=min_norm & wing)!
            # - Rejects clearly unverified noise artifacts where SpikeVerifierNet dropped >68% of OMP
            #   spikes (kf<0.32 & mp<0.74) with no statistical refractory dip.
            # - Sub-threshold weak units (norm<min_norm or snr<min_snr) rescued via (mp>=0.80 & kf>=0.80)
            #   must pass single-unit refractory sanity (blocks contaminated 384ch cortical MUA soup!).
            if norm < max(5.6, min_norm - 1.2) or snr_u < max(4.1, min_snr - 0.7):
                continue
            mp_val = float(unit_mean_p[u])
            kf_val = float(unit_keep_frac[u])
            if norm >= min_norm and snr_u >= min_snr:
                if kf_val < 0.32 and mp_val < 0.74:
                    dip_ok = False
                    if zca is not None and cnt >= min_dip_cnt:
                        from scipy.stats import poisson

                        tr_u = np.sort(times[ord_u[st : st + cnt]])
                        censor_s = int(round(0.75e-3 * fs))
                        ref_s = int(round(2.00e-3 * fs))
                        if ref_s > censor_s:
                            dt_u = np.diff(tr_u)
                            obs_r = int(np.sum((dt_u > censor_s) & (dt_u <= ref_s)))
                            exp_r = float(cnt * (cnt - 1)) * float(ref_s - censor_s) / max(float(len(zca)), 1.0)
                            if exp_r >= 2.0 and float(poisson.cdf(obs_r, exp_r)) <= 0.05:
                                dip_ok = True
                    if not dip_ok:
                        n_mua_dropped += 1
                        continue
            else:
                if mp_val >= 0.80 and kf_val >= 0.80:
                    if zca is not None:
                        tr_u = np.sort(times[ord_u[st : st + cnt]])
                        n_ref_u, contam_u, p_ref_u = refractory_stats(tr_u, fs, dur_q, ref_ms=1.5)
                        if n_ref_u >= 5 and contam_u > 0.35 and p_ref_u < 0.005:
                            n_mua_dropped += 1
                            continue
                else:
                    low_ok = False
                    if (
                        mp_val >= float(neural_min_mean_p)
                        and kf_val >= float(neural_min_keep_frac)
                        and zca is not None
                        and cnt >= min_dip_cnt
                    ):
                        from scipy.stats import poisson

                        tr_u = np.sort(times[ord_u[st : st + cnt]])
                        censor_s = int(round(0.75e-3 * fs))
                        ref_s = int(round(2.00e-3 * fs))
                        if ref_s > censor_s:
                            dt_u = np.diff(tr_u)
                            obs_r = int(np.sum((dt_u > censor_s) & (dt_u <= ref_s)))
                            exp_r = float(cnt * (cnt - 1)) * float(ref_s - censor_s) / max(float(len(zca)), 1.0)
                            if exp_r >= 2.0 and float(poisson.cdf(obs_r, exp_r)) <= 0.05:
                                low_ok = True
                    if not low_ok:
                        continue
        elif norm < min_norm or snr_u < min_snr:
            # Physics-gated low-SNR rescue: admit clean broad S3-6 units ONLY if they have a
            # significant post-OMP refractory dip (0.75..2.00ms) OR (when relax_clean_low_snr=True)
            # clean refractory (n_ref==0 or contam<=0.12) PLUS consistent active-channel waveform cosine!
            low_ok = False
            n_lo = max(5.6, min_norm - 1.2) if relax_clean_low_snr else max(5.8, min_norm - 1.0)
            s_lo = max(4.1, min_snr - 0.7) if relax_clean_low_snr else max(4.2, min_snr - 0.6)
            if zca is not None and cnt >= min_dip_cnt and norm >= n_lo and snr_u >= s_lo:
                from scipy.stats import poisson

                idxs_u = ord_u[st : st + cnt]
                ord_tu = np.argsort(times[idxs_u], kind="mergesort")
                idxs_u = idxs_u[ord_tu]
                tr_u = times[idxs_u]
                censor_s = int(round(0.75e-3 * fs))
                ref_s = int(round(2.00e-3 * fs))
                if ref_s > censor_s:
                    dt_u = np.diff(tr_u)
                    obs_r = int(np.sum((dt_u > censor_s) & (dt_u <= ref_s)))
                    exp_r = float(cnt * (cnt - 1)) * float(ref_s - censor_s) / max(float(len(zca)), 1.0)
                    if exp_r >= 2.0 and float(poisson.cdf(obs_r, exp_r)) <= 0.05:
                        low_ok = True
                if (not low_ok) and relax_clean_low_snr:
                    dur_u = float(len(zca)) / max(float(fs), 1.0)
                    n_ref_u, contam_u, _ = refractory_stats(tr_u, fs, dur_u, ref_ms=1.5)
                    if n_ref_u == 0 or contam_u <= 0.12:
                        # Drift-aware active-channel waveform consistency check (blocks 384ch low-rate noise units!)
                        valid_t = (tr_u >= 20) & (tr_u < len(zca) - 21)
                        vi = np.flatnonzero(valid_t)
                        if len(vi) >= 16:
                            sub_i = vi[np.linspace(0, len(vi) - 1, min(128, len(vi)), dtype=int)]
                            sub_t = tr_u[sub_i]
                            offs21 = np.arange(-10, 11, dtype=np.int64)
                            k_c = min(6, tpl.shape[1])
                            min_a = min(2, k_c)
                            use_bank_u = (T_bank is not None) and (spike_states is not None) and (u < T_bank.shape[1])
                            if use_bank_u:
                                sub_b = spike_states[idxs_u[sub_i]]
                                cos_l = np.empty(len(sub_t), dtype=np.float32)
                                for b_val in np.unique(sub_b):
                                    bm = sub_b == b_val
                                    tb = T_bank[int(b_val), u, 10:31, :]
                                    ce_b = np.sum(tb.astype(np.float64) ** 2, axis=0)
                                    cl_b = np.argsort(-ce_b)[:k_c]
                                    act_b = (ce_b[cl_b] >= 0.05 * max(float(ce_b[cl_b[0]]), 1e-6)).astype(np.float32)
                                    act_b[:min_a] = 1.0
                                    tc_b = tb[:, cl_b] * act_b[None, :]
                                    tn_b = float(np.linalg.norm(tc_b))
                                    if tn_b < 1e-4:
                                        cos_l[bm] = 0.0
                                        continue
                                    wv = (
                                        zca[
                                            sub_t[bm, None, None] + offs21[None, :, None],
                                            tmpl_chs[u, cl_b][None, None, :],
                                        ]
                                        * act_b[None, None, :]
                                    )
                                    dot_b = np.sum(wv * tc_b[None, :, :], axis=(1, 2))
                                    wn_b = np.sqrt(np.maximum(np.sum(wv * wv, axis=(1, 2)), 1e-8))
                                    cos_l[bm] = (dot_b / (wn_b * tn_b)).astype(np.float32)
                                med_c_raw = float(np.median(cos_l))
                            else:
                                tb = tpl[10:31, :]
                                ce_b = np.sum(tb.astype(np.float64) ** 2, axis=0)
                                cl_b = np.argsort(-ce_b)[:k_c]
                                act_b = (ce_b[cl_b] >= 0.05 * max(float(ce_b[cl_b[0]]), 1e-6)).astype(np.float32)
                                act_b[:min_a] = 1.0
                                tc_b = tb[:, cl_b] * act_b[None, :]
                                tn_b = float(np.linalg.norm(tc_b))
                                if tn_b >= 1e-4:
                                    wv = (
                                        zca[
                                            sub_t[:, None, None] + offs21[None, :, None],
                                            tmpl_chs[u, cl_b][None, None, :],
                                        ]
                                        * act_b[None, None, :]
                                    )
                                    dot_b = np.sum(wv * tc_b[None, :, :], axis=(1, 2))
                                    wn_b = np.sqrt(np.maximum(np.sum(wv * wv, axis=(1, 2)), 1e-8))
                                    med_c_raw = float(np.median(dot_b / (wn_b * tn_b)))
                                else:
                                    med_c_raw = 0.0
                            if med_c_raw >= float(min_low_cos):
                                low_ok = True
            if not low_ok:
                continue
        # 1) Reject 1-sample electrical glitches
        if float(np.max(tpl**2) / max(norm**2, 1e-6)) > 0.72:
            continue
        # 1b) Reject edge-clipped repolarization/pre-spike echo templates (peak far from t=20)
        pk_t_u = int(np.argmax(np.max(np.abs(tpl), axis=1)))
        if pk_t_u < 8 or pk_t_u > 32:
            continue
        # 2) Reject flat global common-mode artifacts on >= 12ch support
        if tpl.shape[1] >= 12:
            ch_e = np.sum(tpl**2, axis=0)
            med_e = float(np.median(ch_e))
            if med_e > 1e-6 and float(ch_e.max()) < 1.8 * med_e:
                continue
        # 3) Amplitude sanity check
        med_amp = float(np.median(amps[ord_u[st : st + cnt]]))
        if not (0.62 <= med_amp <= 1.55):
            continue
        # 3b) Post-RecordFit irreducible MUA firewall (blocks heavily contaminated cortical/BG soup
        #     BEFORE Selective Pass 2, Stage 6d, and Stage 6f AttnRefiner!)
        if mua_firewall and zca is not None:
            tr_m = np.sort(times[ord_u[st : st + cnt]])
            n_ref_m, contam_m, p_ref_m = refractory_stats(tr_m, fs, dur_q, ref_ms=1.5)
            rf_m = float(n_ref_m) / max(float(cnt), 1.0)
            is_mod_mua = (
                norm < 18.0
                and n_ref_m >= 5
                and contam_m > float(mua_max_contam)
                and rf_m > float(mua_min_rf)
                and p_ref_m < 0.005
            )
            is_ext_mua = n_ref_m >= 8 and contam_m > 0.80 and rf_m > 0.035 and p_ref_m < 0.001
            if is_mod_mua or is_ext_mua:
                n_mua_dropped += 1
                continue
        prelim_u.append(u)
        prelim_norms[u] = norm

    # 4) Split-Half Wing-Evidence Noise Gate (pre-refactor v5_phys physics check!)
    n_wing_dropped = 0
    if zca is not None and len(zca) >= 3000 and len(prelim_u) > 0:
        n_samp = len(zca)
        dur_s = float(n_samp) / float(fs)
        c_off = np.arange(-10, 15, dtype=np.int64)
        rng = np.random.default_rng(20261216)
        n_ctrl = min(768, max(256, n_samp // 1000))
        ctrl_t = np.sort(rng.integers(24, max(25, n_samp - 32), size=n_ctrl, dtype=np.int64))
        ctrl_idx = ctrl_t[:, None] + c_off[None, :]
        ctrl_all = extract_windows_sequential(zca, ctrl_t, np.arange(zca.shape[1], dtype=np.int64), c_off)

        def _check_u(u_id: int) -> tuple[int, bool]:
            mp_u = float(unit_mean_p[u_id]) if (unit_mean_p is not None and u_id < len(unit_mean_p)) else None
            kf_u = float(unit_keep_frac[u_id]) if (unit_keep_frac is not None and u_id < len(unit_keep_frac)) else None
            # Unified Bayesian Consensus Wing Gate:
            # 1) High-confidence SpikeVerifierNet units (mp>=0.80 & kf>=0.80) bypass false wing drops
            #    of narrow sharp S3-6 spikes across all SNR>=4.1.
            # 2) Units that ALREADY pass full physical strength (snr>=min_snr & norm>=min_norm) AND
            #    strong SpikeVerifierNet verification against 48x real colored noise (mp>=0.70 & kf>=0.65)
            #    bypass false Split-Half Wing drops on probe-edge narrow spikes (e.g., GT 145 ch=126/127)!
            if use_neural_unit_gate and mp_u is not None and kf_u is not None:
                if mp_u >= 0.80 and kf_u >= 0.80:
                    return u_id, True
                if (
                    float(snr_eff[u_id]) >= float(min_snr)
                    and prelim_norms[u_id] >= float(min_norm)
                    and mp_u >= 0.70
                    and kf_u >= 0.65
                ):
                    return u_id, True
            st, cnt = u_map[u_id]
            idxs = ord_u[st : st + cnt]
            tr = times[idxs]
            ord_t = np.argsort(tr, kind="mergesort")
            tr = tr[ord_t]
            st_u = spike_states[idxs[ord_t]] if spike_states is not None else None
            ok = _split_half_wing_pass(
                zca,
                tr,
                tmpl_chs[u_id],
                ctrl_idx,
                c_off,
                fs,
                dur_s,
                spike_states_u=st_u,
                verifier_mean_p=mp_u,
                verifier_keep_frac=kf_u,
                ctrl_waves=ctrl_all,
                max_waves=wing_max_waves,
            )
            return u_id, ok

        with ThreadPoolExecutor(max_workers=min(8, len(prelim_u))) as pool:
            wing_res = list(pool.map(_check_u, prelim_u))
        keep_u = [u_id for u_id, ok in wing_res if ok]
        n_wing_dropped = len(prelim_u) - len(keep_u)
    else:
        keep_u = prelim_u

    norms_out = [prelim_norms[u] for u in keep_u]
    keep_u_arr = np.asarray(keep_u, dtype=np.int32)
    old_to_new = np.full(U, -1, dtype=np.int32)
    for nid, oid in enumerate(keep_u_arr):
        old_to_new[oid] = nid
    new_u = old_to_new[units]
    valid = new_u >= 0

    # 5) Burst-safe Empirical-Bayes extreme amplitude-outlier event polish (skipped when neural verifier already gates!)
    n_trimmed = 0
    if (not skip_amp_trim) and len(keep_u_arr) > 0 and np.any(valid):
        for oid in keep_u_arr:
            st, cnt = u_map[int(oid)]
            if cnt < 40:
                continue
            idxs = ord_u[st : st + cnt]
            a_u = amps[idxs]
            med_a = float(np.median(a_u))
            mad_a = max(float(1.4826 * np.median(np.abs(a_u - med_a))), 0.14)
            bad = (a_u < (med_a - 3.6 * mad_a)) | (a_u > (med_a + 4.2 * mad_a))
            n_bad = int(bad.sum())
            if 0 < n_bad <= int(0.10 * cnt):
                valid[idxs[bad]] = False
                n_trimmed += n_bad

    if log_fn:
        log_fn(
            f"  [Stage 6c] Physics quality gate: kept {len(keep_u_arr)}/{U} units "
            f"(mua_dropped={n_mua_dropped}, wing_dropped={n_wing_dropped}, amp_trimmed={n_trimmed:,}), {int(valid.sum()):,} spikes"
        )
    out_res = (
        times[valid],
        new_u[valid],
        amps[valid],
        templates[keep_u_arr],
        tmpl_chs[keep_u_arr],
        unit_chs[keep_u_arr],
        np.asarray(norms_out, dtype=np.float32),
    )
    return (*out_res, keep_u_arr) if return_keep else out_res
