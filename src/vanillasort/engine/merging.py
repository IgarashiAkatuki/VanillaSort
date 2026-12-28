"""Consolidate templates and check merges against spike timing."""

from __future__ import annotations

import math
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from scipy.spatial.distance import cdist
from sklearn.mixture import GaussianMixture
from threadpoolctl import threadpool_limits

from .bank import (
    _unit_local_drift,
    _warp_template_to_target_chs,
    assign_spike_drift_states,
)
from .metrics import (
    best_lag_cosine,
    best_lag_cosine_ch,
    ks4_ccg_metrics,
    refractory_stats,
)


def _align_union_templates(t_a: np.ndarray, ch_a: np.ndarray, t_b: np.ndarray, ch_b: np.ndarray):
    union = np.union1d(ch_a, ch_b)
    a = np.zeros((t_a.shape[0], len(union)), dtype=np.float32)
    b = np.zeros((t_b.shape[0], len(union)), dtype=np.float32)
    a[:, np.searchsorted(union, ch_a)] = t_a
    b[:, np.searchsorted(union, ch_b)] = t_b
    return a, b


def _ccg_dip_ratio(
    t_a: np.ndarray, t_b: np.ndarray, fs: float, ref_ms: float = 1.5, base_lo_ms: float = 10.0, base_hi_ms: float = 50.0
) -> tuple[float, float]:
    """Return (dip_ratio = ref_rate / base_rate, cnt_base) between two sorted spike trains."""
    if len(t_a) == 0 or len(t_b) == 0:
        return 1.0, 0.0
    ref_s = int(round(ref_ms * 1e-3 * fs))
    b_lo = int(round(base_lo_ms * 1e-3 * fs))
    b_hi = int(round(base_hi_ms * 1e-3 * fs))
    # Count cross pairs in [-ref_s..+ref_s] (excluding exact coincidence |dt| <= 5 samples)
    cnt_ref = int(
        np.sum(np.searchsorted(t_b, t_a + ref_s, side="right") - np.searchsorted(t_b, t_a - ref_s, side="left"))
        - np.sum(np.searchsorted(t_b, t_a + 5, side="right") - np.searchsorted(t_b, t_a - 5, side="left"))
    )
    cnt_pos = int(
        np.sum(np.searchsorted(t_b, t_a + b_hi, side="right") - np.searchsorted(t_b, t_a + b_lo, side="left"))
    )
    cnt_neg = int(
        np.sum(np.searchsorted(t_b, t_a - b_lo, side="right") - np.searchsorted(t_b, t_a - b_hi, side="left"))
    )
    cnt_base = max(0, cnt_pos + cnt_neg)
    ref_win_ms = max(2.0 * ref_ms - 10.0 * 1e3 / fs, 0.5)
    base_win_ms = 2.0 * (base_hi_ms - base_lo_ms)
    if cnt_base < 4:
        return 1.0, float(cnt_base)
    rate_ref = max(cnt_ref, 0) / ref_win_ms
    rate_base = cnt_base / base_win_ms
    return float(rate_ref / max(rate_base, 1e-9)), float(cnt_base)


def consolidate_pre_omp_unimodal_twins(
    zca: np.ndarray,
    coords: np.ndarray,
    fs: float,
    duration_s: float,
    times: np.ndarray,
    units: np.ndarray,
    templates: np.ndarray,
    tmpl_chs: np.ndarray,
    unit_chs: np.ndarray,
    *,
    pitch: float = 20.0,
    ref_ms: float = 1.5,
    nms_samples: int = 18,
    drift_t_edges: np.ndarray | None = None,
    drift_bin_states: np.ndarray | None = None,
    n_drift_states: int = 1,
    seed: int = 42,
    return_keep: bool = False,
    log_fn: Callable[[str], None] | None = None,
):
    """Pre-OMP RecordFit 1D-ICL Unimodal Dual:
    Consolidates adjacent-channel weak S3-6 twins (and same-channel over-splits) sliced in half by
    Stage-2 channel-argmax selection bias BEFORE OMP double-fires them and poisons their refractory period!
    Uses (1) core [-10..+10] active-channel cosine, (2) off-peak zero-bias separation dp_nopk,
    (3) exact 1D tied-GMM ICL unimodality on pooled spikes (dual of recordfit_one_pass_split), and
    (4) strictly post-NMS [0.67..1.80ms] biological CCG refractory dip."""
    t0 = time.perf_counter()
    U = len(templates)
    if U <= 1 or len(times) == 0:
        if return_keep:
            return times, units, templates, tmpl_chs, unit_chs, 0, np.arange(U, dtype=np.int32), np.zeros(U, dtype=bool)
        return times, units, templates, tmpl_chs, unit_chs, 0

    n_samp = len(zca)
    dmat = cdist(coords, coords)
    max_d = max(1.8 * float(pitch), 40.0)
    ord_u = np.argsort(units, kind="mergesort")
    u_s = units[ord_u]
    uniq_u, starts, counts = np.unique(u_s, return_index=True, return_counts=True)
    trains = [np.empty(0, np.int64) for _ in range(U)]
    for u, st_i, cnt_i in zip(uniq_u, starts, counts):
        trains[int(u)] = np.sort(times[ord_u[st_i : st_i + cnt_i]])

    tmpls = templates.copy()
    tchs = tmpl_chs.copy()
    pchs = unit_chs.copy()
    norms_u = np.linalg.norm(tmpls.reshape(U, -1), axis=1)
    peaks_u = np.max(np.abs(tmpls), axis=(1, 2))
    alive = np.ones(U, dtype=bool)
    parent = np.arange(U, dtype=np.int32)
    lag_to_parent = np.zeros(U, dtype=np.int64)
    merged_root = np.zeros(U, dtype=bool)

    win21 = np.arange(-10, 11, dtype=np.int64)
    nms_c = max(int(nms_samples) + 2, int(round(0.67e-3 * fs)))
    ref_s = int(round(max(float(ref_ms), 1.8) * 1e-3 * fs))
    b_lo = int(round(10.0e-3 * fs))
    b_hi = int(round(50.0e-3 * fs))
    ref_base_scale = (2.0 * max(ref_s - nms_c, 1)) / max(2.0 * (b_hi - b_lo), 1.0)

    def _core_pair_sim(i: int, j: int) -> tuple[float, int, float, np.ndarray, np.ndarray, np.ndarray]:
        a, b = _align_union_templates(tmpls[i], tchs[i], tmpls[j], tchs[j])
        a21, b21 = a[10:31], b[10:31]
        ea = np.sum(a21 * a21, axis=0)
        eb = np.sum(b21 * b21, axis=0)
        act = (ea >= 0.10 * max(float(ea.max()), 1e-6)) | (eb >= 0.10 * max(float(eb.max()), 1e-6))
        if not np.any(act):
            return 0.0, 0, 99.0, a21, b21, np.union1d(tchs[i], tchs[j])
        cc, lag, ar = best_lag_cosine(a21[:, act], b21[:, act], max_lag=2)
        return cc, lag, ar, a21, b21, np.union1d(tchs[i], tchs[j])

    def _post_nms_dip(ta: np.ndarray, tb: np.ndarray) -> tuple[int, float, float]:
        if len(ta) == 0 or len(tb) == 0 or ref_s <= nms_c:
            return 0, 0.0, 1.0
        cnt_r = max(
            0,
            int(
                np.sum(np.searchsorted(tb, ta + ref_s, side="right") - np.searchsorted(tb, ta - ref_s, side="left"))
                - np.sum(np.searchsorted(tb, ta + nms_c, side="right") - np.searchsorted(tb, ta - nms_c, side="left"))
            ),
        )
        cnt_p = int(np.sum(np.searchsorted(tb, ta + b_hi, side="right") - np.searchsorted(tb, ta + b_lo, side="left")))
        cnt_n = int(np.sum(np.searchsorted(tb, ta - b_lo, side="right") - np.searchsorted(tb, ta - b_hi, side="left")))
        exp_r = float(max(0, cnt_p + cnt_n)) * ref_base_scale
        if exp_r <= 1e-9:
            return cnt_r, 0.0, 1.0
        return cnt_r, exp_r, float(cnt_r / exp_r)

    # Physically restricted to weak selection-biased twins (norm<=13.5, peak<=6.5):
    # high-SNR S6+ units do NOT suffer channel-argmax selection bias and are never touched!
    cand_pairs = []
    for i in range(U):
        if len(trains[i]) < 15 or norms_u[i] > 13.5 or peaks_u[i] > 6.5:
            continue
        for j in range(i + 1, U):
            if len(trains[j]) < 15 or norms_u[j] > 13.5 or peaks_u[j] > 6.5 or float(dmat[pchs[i], pchs[j]]) > max_d:
                continue
            cc, lag, ar, _, _, _ = _core_pair_sim(i, j)
            if cc >= 0.72 and ar <= 1.22 and abs(lag) <= 1:
                cand_pairs.append((cc, i, j))

    if not cand_pairs:
        if return_keep:
            return times, units, templates, tmpl_chs, unit_chs, 0, np.arange(U, dtype=np.int32), np.zeros(U, dtype=bool)
        return times, units, templates, tmpl_chs, unit_chs, 0

    cand_pairs.sort(key=lambda x: -x[0])

    def _find_with_lag(x: int) -> tuple[int, int]:
        tot_lag = 0
        cur = x
        while parent[cur] != cur:
            tot_lag += int(lag_to_parent[cur])
            cur = int(parent[cur])
        return cur, tot_lag

    n_merges = 0
    with threadpool_limits(1):
        for _cc0, i0, j0 in cand_pairs:
            ri, _ = _find_with_lag(i0)
            rj, _ = _find_with_lag(j0)
            if ri == rj or not alive[ri] or not alive[rj]:
                continue
            if len(trains[rj]) > len(trains[ri]):
                ri, rj = rj, ri
            cc, lag, ar, a21, b21, union_c = _core_pair_sim(ri, rj)
            if cc < 0.72 or ar > 1.22 or abs(lag) > 1:
                continue
            if float(np.linalg.norm(tmpls[ri])) > 13.5 or float(np.linalg.norm(tmpls[rj])) > 13.5:
                continue

            ti = trains[ri]
            # Exact lag sign: best_lag_cosine aligns a[w + lag] with b[w], so b's peak sits at -lag relative to a!
            lag_shift = -int(lag)
            tj = trains[rj] + lag_shift
            ti_v = ti[(ti >= 25) & (ti < n_samp - 25)]
            tj_v = tj[(tj >= 25) & (tj < n_samp - 25)]
            if len(ti_v) < 15 or len(tj_v) < 15:
                continue

            # Fast 1D Fisher & off-peak projection on top <= 8 core channels
            ea = np.sum(a21 * a21, axis=0)
            eb = np.sum(b21 * b21, axis=0)
            top_k = np.argsort(-(ea + eb))[: min(8, len(union_c))]
            chs_u = union_c[top_k]
            diff = (a21[:, top_k] - b21[:, top_k]).reshape(-1)
            dn = float(np.linalg.norm(diff))
            if dn < 1e-6:
                continue
            diff = diff / dn

            sa_t = ti_v[np.linspace(0, len(ti_v) - 1, min(400, len(ti_v)), dtype=int)]
            sb_t = tj_v[np.linspace(0, len(tj_v) - 1, min(400, len(tj_v)), dtype=int)]
            wa = zca[sa_t[:, None, None] + win21[None, :, None], chs_u[None, None, :]].reshape(len(sa_t), -1)
            wb = zca[sb_t[:, None, None] + win21[None, :, None], chs_u[None, None, :]].reshape(len(sb_t), -1)
            za = wa @ diff
            zb = wb @ diff
            dp = abs(float(za.mean() - zb.mean())) / math.sqrt(0.5 * (float(np.var(za)) + float(np.var(zb))) + 1e-6)
            if dp > 2.30:
                continue

            diff_np = (a21[:, top_k] - b21[:, top_k]).copy()
            diff_np[8:13, :] = 0.0  # exclude peak [-2..+2] where channel-argmax selection bias lives!
            dnp_n = float(np.linalg.norm(diff_np))
            if dnp_n > 1e-4:
                dnp_v = (diff_np / dnp_n).reshape(-1)
                zan, zbn = wa @ dnp_v, wb @ dnp_v
                dp_np = abs(float(zan.mean() - zbn.mean())) / math.sqrt(
                    0.5 * (float(np.var(zan)) + float(np.var(zbn))) + 1e-6
                )
                if dp_np > 1.50:
                    continue

            # Exact RecordFit 1D tied-GMM ICL unimodality check on pooled spikes (within-state centered
            # when drifting so 600s drift never creates false bimodality on true twins!)
            z_cat = np.concatenate([za, zb]).astype(np.float64)
            if n_drift_states > 1 and drift_t_edges is not None and drift_bin_states is not None:
                st_cat = assign_spike_drift_states(np.concatenate([sa_t, sb_t]), drift_t_edges, drift_bin_states, fs)
                for b_s in range(int(n_drift_states)):
                    mb = st_cat == b_s
                    if int(mb.sum()) >= 6:
                        z_cat[mb] -= float(z_cat[mb].mean())
            z_all = z_cat[:, None]
            z_sd = float(z_all.std())
            if z_sd < 1e-6:
                icl_m = -99.0
            else:
                z_all = (z_all - z_all.mean()) / z_sd
                g = GaussianMixture(n_components=2, covariance_type="tied", random_state=seed).fit(z_all)
                p = g.predict_proba(z_all)
                gain = len(z_all) * (g.score(z_all) + 0.5 * (1.0 + np.log(2.0 * np.pi)))
                ent = -(p * np.log(p.clip(1e-300))).sum()
                icl_m = float(gain - (np.log(len(z_all)) + ent))
            if icl_m > -25.0:
                continue

            # Post-NMS biological CCG refractory verification (strictly require ZERO violations OR genuine dip<=0.42!)
            cnt_r, exp_r, dip_r = _post_nms_dip(ti, tj)
            if cnt_r > 0 and not (exp_r >= 2.0 and dip_r <= 0.42):
                continue
            joint = np.sort(np.concatenate([ti, tj]))
            if len(joint) > 1:
                joint = joint[np.concatenate([[True], np.diff(joint) > 5])]
            _, c_i, _ = refractory_stats(ti, fs, duration_s, ref_ms=ref_ms)
            _, c_j, _ = refractory_stats(tj, fs, duration_s, ref_ms=ref_ms)
            _, c_joint, _ = refractory_stats(joint, fs, duration_s, ref_ms=ref_ms)
            if c_joint > max(0.15, max(c_i, c_j) + 0.02):
                continue

            # Merge!
            ni, nj = len(ti), len(tj)
            ch_lut = {int(c): k for k, c in enumerate(tchs[rj])}
            b_in_i = np.zeros_like(tmpls[ri])
            W = tmpls.shape[1]
            for k, c in enumerate(tchs[ri]):
                if int(c) in ch_lut:
                    col = tmpls[rj, :, ch_lut[int(c)]]
                    if lag >= 0:
                        b_in_i[lag:, k] = col[: W - lag]
                    else:
                        b_in_i[: W + lag, k] = col[-lag:]
            tmpls[ri] = (tmpls[ri] * ni + b_in_i * nj) / (ni + nj)
            trains[ri] = joint
            trains[rj] = np.empty(0, np.int64)
            alive[rj] = False
            parent[rj] = ri
            lag_to_parent[rj] = int(lag_shift)
            merged_root[ri] = True
            n_merges += 1

    if n_merges == 0:
        if return_keep:
            return times, units, templates, tmpl_chs, unit_chs, 0, np.arange(U, dtype=np.int32), np.zeros(U, dtype=bool)
        return times, units, templates, tmpl_chs, unit_chs, 0

    keep_u = np.flatnonzero(alive)
    old_to_new = np.full(U, -1, dtype=np.int32)
    for new_id, old_id in enumerate(keep_u):
        old_to_new[old_id] = new_id
    roots = np.empty(U, dtype=np.int32)
    final_lags = np.zeros(U, dtype=np.int64)
    for u in range(U):
        r_u, l_u = _find_with_lag(u)
        roots[u] = r_u
        final_lags[u] = l_u
    new_units = old_to_new[roots[units]]
    valid = new_units >= 0
    new_times = times[valid] + final_lags[units[valid]]
    new_units = new_units[valid]
    ord_tu = np.lexsort((new_times, new_units))
    tu_t, tu_u = new_times[ord_tu], new_units[ord_tu]
    if len(tu_t) > 1:
        dup = (tu_u[1:] == tu_u[:-1]) & ((tu_t[1:] - tu_t[:-1]) <= 10)
        km = np.concatenate([[True], ~dup])
        tu_t, tu_u = tu_t[km], tu_u[km]
    ord_t = np.argsort(tu_t, kind="mergesort")
    tu_t, tu_u = tu_t[ord_t], tu_u[ord_t]

    if log_fn:
        log_fn(
            f"  [Stage 5b] Pre-OMP Unimodal 1D-ICL twin consolidation done in {time.perf_counter() - t0:.2f}s | "
            f"merged={n_merges} twins (U: {U}->{len(keep_u)})"
        )
    res = (tu_t, tu_u, tmpls[keep_u], tchs[keep_u], pchs[keep_u], n_merges)
    return (*res, keep_u.astype(np.int32), merged_root[keep_u]) if return_keep else res


def _final_ccg_pair_checks(ti, tj, tpl_i, ch_i, tpl_j, ch_j, distance, fs, seconds, ref_ms, mode):
    """Return the primary and extra checks for an already lag-aligned pair."""
    cos, _, ratio = best_lag_cosine_ch(tpl_i, ch_i, tpl_j, ch_j, 12)
    if mode == "light" and cos >= 0.90:
        return True, True
    minimum = max(100, 0.25 * seconds)
    if mode == "strict" and (min(len(ti), len(tj)) < minimum or ratio > 1.40 or distance > 65):
        return False, True

    both = np.sort(np.concatenate((ti, tj)))
    dedup = both[np.r_[True, np.diff(both) > 10]]
    _, contam, _ = refractory_stats(dedup, fs, seconds, ref_ms=ref_ms)
    extra_ok = cos >= 0.90 or contam <= 0.15
    if mode == "light":
        return True, extra_ok

    duplicate_fraction = (len(both) - len(dedup)) / max(1, min(len(ti), len(tj)))
    if contam > 0.20 or duplicate_fraction >= 0.05:
        return False, extra_ok
    if cos < 0.84 and _ccg_dip_ratio(ti, tj, fs, ref_ms)[0] > 0.20:
        return False, extra_ok
    mid = int(round(fs * seconds)) // 2
    ai, aj = np.searchsorted(ti, mid), np.searchsorted(tj, mid)
    for left, right in ((ti[:ai], tj[:aj]), (ti[ai:], tj[aj:])):
        dip, base_pairs = _ccg_dip_ratio(left, right, fs, ref_ms)
        if base_pairs < 8 or dip > 0.42:
            return False, extra_ok
        _, _, r12, _ = ks4_ccg_metrics(left, right, fs, censor_ms=0.75, max_ref_ms=5.0, same_train=False)
        if r12 >= 0.38:
            return False, extra_ok
    return True, extra_ok


def _amplitude_valley(amps: np.ndarray, max_ratio: float):
    """Find a clear valley between two prominent amplitude peaks."""
    bins = np.arange(0.30, 2.01, 0.02)
    density = gaussian_filter1d(np.histogram(amps, bins)[0].astype(float), 1.5)
    peaks = find_peaks(density, prominence=0.015 * density.max(), distance=7)[0]
    if len(peaks) < 2:
        return None
    lo, hi = sorted(peaks[np.argsort(-density[peaks])[:2]])
    if hi - lo < 9 or min(density[lo], density[hi]) < 0.10 * density.max():
        return None
    valley = lo + int(np.argmin(density[lo : hi + 1]))
    if density[valley] / min(density[lo], density[hi]) > max_ratio:
        return None
    return bins[lo] + 0.01, bins[hi] + 0.01, bins[valley] + 0.01


# Minimum spikes per unit, per amplitude mode and per recording half.
_STATIC_SMALL_COUNTS = (200, 50, 80)

_STATIC_LARGE_COUNTS = (400, 100, 160)


def _stable_amplitude_cut(
    times: np.ndarray,
    amps: np.ndarray,
    n_samples: int,
    *,
    min_counts: tuple[int, int, int] = _STATIC_SMALL_COUNTS,
) -> float | None:
    min_unit, min_mode, min_half = min_counts
    if len(amps) < min_unit or np.mean(amps == 1.0) > 0.30:
        return None
    fit = _amplitude_valley(amps, 0.45)
    if fit is None:
        return None
    lo, hi, cut = fit
    low_n = int(np.count_nonzero(amps < cut))
    if min(low_n, len(amps) - low_n) < max(min_mode, 0.05 * len(amps)):
        return None
    # Times are chronological within each unit. Split at the recording midpoint.
    mid = np.searchsorted(times, n_samples / 2)
    for half in (amps[:mid], amps[mid:]):
        if len(half) < min_half:
            return None
        check = _amplitude_valley(half, 0.65)
        if check is None:
            return None
        a, b, valley = check
        if abs(a - lo) > 0.08001 or abs(b - hi) > 0.08001 or abs(valley - cut) > 0.06001:
            return None
    return float(cut)


def split_static_amplitude_modes(
    times,
    units,
    amplitudes,
    n_samples,
    order,
    groups,
    keep,
    reserved,
    *,
    small_groups: bool = True,
):
    """Relabel the smaller mode, keeping every event and its fitted amplitude.

    Reuse the final quality filter's sorted rows and ignore rejected units. Parent
    and child IDs in the diagnostics include the subsequent output compaction.
    """
    parents, details = [], []
    labels = units
    fitted = amplitudes.reshape(-1)
    output_ids = np.cumsum(keep) - 1
    retained = int(keep.sum())
    min_counts = _STATIC_SMALL_COUNTS if small_groups else _STATIC_LARGE_COUNTS
    for u in np.flatnonzero(keep & ~reserved):
        start, count = groups.get(int(u), (0, 0))
        if count < min_counts[0]:
            continue
        rows = order[start : start + count]
        amps = fitted[rows]
        cut = _stable_amplitude_cut(times[rows], amps, n_samples, min_counts=min_counts)
        if cut is None:
            continue
        move = amps < cut
        if move.sum() * 2 >= count:
            move = ~move
        if not parents:
            labels = units.copy()
        labels[rows[move]] = len(keep) + len(parents)
        details.append(
            dict(
                parent=int(output_ids[u]),
                child=retained + len(parents),
                cut=cut,
                moved=int(move.sum()),
                retained=int(count - move.sum()),
            )
        )
        parents.append(int(u))
    return labels, np.asarray(parents, dtype=np.intp), details


def ccg_verified_merge_templates(
    coords: np.ndarray,
    fs: float,
    duration_s: float,
    times: np.ndarray,
    units: np.ndarray,
    templates: np.ndarray,
    tmpl_chs: np.ndarray,
    unit_chs: np.ndarray,
    *,
    cos_thresh: float = 0.84,
    max_contam: float = 0.18,
    ref_ms: float = 1.5,
    motion_active: bool = False,
    pitch: float = 20.0,
    strict_pre_merge: bool = False,
    T_bank: np.ndarray | None = None,
    drift_t_edges: np.ndarray | None = None,
    drift_bin_states: np.ndarray | None = None,
    n_drift_states: int = 1,
    state_centers: np.ndarray | None = None,
    band_centers: np.ndarray | None = None,
    ks4_arch: bool = False,
    ks4_merge_v2: bool = False,
    return_keep: bool = False,
    return_merged_mask: bool = False,
    post_6f_guard: str = "off",
    final_info: dict | None = None,
    log_fn: Callable[[str], None] | None = None,
):
    """Merge over-split templates verified by cosine similarity + joint refractory/CCG dip
    (with physical 1-contact drift-shift support when motion_active=True).
    """
    if post_6f_guard not in ("strict", "light", "off"):
        raise ValueError(f"Unknown final CCG guard: {post_6f_guard!r}")
    if final_info is not None:
        final_info.update(proposed=0, accepted=0, reserved=[])
    t0 = time.perf_counter()
    U = len(templates)
    if U <= 1:
        if return_keep and return_merged_mask:
            return times, units, templates, tmpl_chs, unit_chs, 0, np.arange(U, dtype=np.int32), np.zeros(U, dtype=bool)
        if return_keep:
            return times, units, templates, tmpl_chs, unit_chs, 0, np.arange(U, dtype=np.int32)
        return times, units, templates, tmpl_chs, unit_chs, 0
    dmat = cdist(coords, coords)
    y_coords = coords[:, 1]

    # Group spike times by unit
    ord_u = np.argsort(units, kind="mergesort")
    u_s = units[ord_u]
    uniq_u, starts, counts = np.unique(u_s, return_index=True, return_counts=True)
    trains = {u: np.empty(0, np.int64) for u in range(U)}
    for u, st, cnt in zip(uniq_u, starts, counts):
        trains[int(u)] = np.sort(times[ord_u[st : st + cnt]])

    # The greedy loop replaces train arrays. A shallow copy preserves the original
    # trains for the final group check without duplicating any spike data.
    original_trains = trains.copy() if post_6f_guard != "off" else None
    alive = np.ones(U, dtype=bool)
    tmpls = templates.copy()
    tchs = tmpl_chs.copy()
    pchs = unit_chs.copy()
    parent = np.arange(U, dtype=np.int32)
    orig_counts = np.array([len(trains[u]) for u in range(U)], dtype=np.int64)
    absorbed_counts = np.zeros(U, dtype=np.int64)
    drift_merged = np.zeros(U, dtype=bool)
    merged_root = np.zeros(U, dtype=bool)
    n_merges = 0

    has_drift_states = bool(n_drift_states > 1 and drift_t_edges is not None and drift_bin_states is not None)
    state_durs = None
    sc_arr_mg = np.asarray(state_centers, dtype=np.float64) if state_centers is not None else None
    bc_arr_mg = np.asarray(band_centers, dtype=np.float64) if band_centers is not None else None
    drift_span_um = float(np.ptp(sc_arr_mg)) if (sc_arr_mg is not None and sc_arr_mg.size >= 2) else 0.0
    unit_mean_drift = np.zeros(U, dtype=np.float64)
    has_unit_drift = False
    if has_drift_states:
        dt_bins = np.diff(drift_t_edges)
        state_durs = np.array(
            [max(float(np.sum(dt_bins[drift_bin_states == b])), 0.1) for b in range(n_drift_states)],
            dtype=np.float64,
        )
        if sc_arr_mg is not None:
            has_unit_drift = True
            for u in range(U):
                if len(trains[u]) > 0:
                    sc_u, _ = _unit_local_drift(float(y_coords[pchs[u]]), sc_arr_mg, None, bc_arr_mg, None)
                    su_b = assign_spike_drift_states(trains[u], drift_t_edges, drift_bin_states, fs)
                    unit_mean_drift[u] = float(np.mean(sc_u[su_b]))

    def _state_overlap(ta: np.ndarray, tb: np.ndarray) -> float:
        """Non-negative cosine overlap in [0, 1] of firing-rate distributions across drift states
        (and coarse time bins). 0.0 = strictly complementary drift epochs; 1.0 = co-firing uniformly.
        Well-posed for ANY B>=2 (eliminates small-B Pearson corrcoef false positives!)."""
        ov = 1.0
        if has_drift_states and len(ta) >= 12 and len(tb) >= 12:
            sa = assign_spike_drift_states(ta, drift_t_edges, drift_bin_states, fs)
            sb = assign_spike_drift_states(tb, drift_t_edges, drift_bin_states, fs)
            ra = np.bincount(sa, minlength=n_drift_states).astype(np.float64) / state_durs
            rb = np.bincount(sb, minlength=n_drift_states).astype(np.float64) / state_durs
            na, nb_v = float(np.linalg.norm(ra)), float(np.linalg.norm(rb))
            if na > 1e-6 and nb_v > 1e-6:
                ov = min(ov, float(np.dot(ra, rb) / (na * nb_v)))
        if duration_s >= 30.0 and len(ta) >= 20 and len(tb) >= 20:
            nb = min(12, max(6, int(round(duration_s / 60.0))))
            edges = np.linspace(0.0, duration_s * fs, nb + 1)
            ha, _ = np.histogram(ta, bins=edges)
            hb, _ = np.histogram(tb, bins=edges)
            na, nb_v = float(np.linalg.norm(ha)), float(np.linalg.norm(hb))
            if na > 1e-6 and nb_v > 1e-6:
                ov = min(ov, float(np.dot(ha, hb) / (na * nb_v)))
        return ov

    def _bank_shared_sim(i: int, j: int, cos_cur: float, lag_cur: int, amp_cur: float) -> tuple[float, int, float]:
        if T_bank is None or T_bank.ndim != 4 or i >= T_bank.shape[1] or j >= T_bank.shape[1]:
            return cos_cur, lag_cur, amp_cur
        cos_best, lag_best, amp_best = cos_cur, lag_cur, amp_cur
        for b in range(T_bank.shape[0]):
            ti_b, tj_b = T_bank[b, i], T_bank[b, j]
            if float(np.linalg.norm(ti_b)) < 1.0 or float(np.linalg.norm(tj_b)) < 1.0:
                continue
            cb, lb, arb = best_lag_cosine_ch(ti_b, tchs[i], tj_b, tchs[j], 12)
            if cb > cos_best and arb <= 2.2:
                cos_best, lag_best, amp_best = cb, lb, arb
        return cos_best, lag_best, amp_best

    def _kriging_drift_pair_sim(
        i: int, j: int, cos_best: float, lag_best: int, amp_best: float
    ) -> tuple[float, int, float]:
        """Physically constrained continuous Kriging cross-epoch alignment:
        ONLY warps by the actual measured drift difference `dy_dr = mean_drift(j) - mean_drift(i)`
        (never teleports two distinct vertical neighbors by an arbitrary `dy_pch` larger than drift!)."""
        dy_pch = float(y_coords[pchs[j]] - y_coords[pchs[i]])
        max_dy_k = max(2.2 * float(pitch), 48.0)
        if has_unit_drift:
            dy_dr = float(unit_mean_drift[j] - unit_mean_drift[i])
            if abs(dy_dr) < 3.0 or abs(dy_dr) > max_dy_k:
                return cos_best, lag_best, amp_best
            # Spatial consistency guard: primary channels must lie near expected drift displacement
            if abs(dy_pch - dy_dr) > max(1.0 * float(pitch), 22.0):
                return cos_best, lag_best, amp_best
            dy_try = dy_dr
        else:
            if abs(dy_pch) <= 1.0 or abs(dy_pch) > min(max_dy_k, max(drift_span_um + 4.0, 1.5 * float(pitch))):
                return cos_best, lag_best, amp_best
            dy_try = dy_pch
        n_j_raw = float(np.linalg.norm(tmpls[j]))
        tj_on_i = _warp_template_to_target_chs(tmpls[j], tchs[j], tchs[i], coords, dy_try, pitch, dc_preserve=True)
        if float(np.linalg.norm(tj_on_i)) >= max(1.0, 0.50 * n_j_raw):
            cs, ls, ars = best_lag_cosine(tmpls[i], tj_on_i, max_lag=12)
            if cs > cos_best:
                cos_best, lag_best, amp_best = cs, ls, ars
        return cos_best, lag_best, amp_best

    def _pair_sim(i: int, j: int) -> tuple[float, int, float, bool]:
        cos_v, lag, amp_r = best_lag_cosine_ch(tmpls[i], tchs[i], tmpls[j], tchs[j], 12)
        is_drift_match = False
        max_drift_d = (
            max(2.2 * pitch, 55.0, min(95.0, drift_span_um + 28.0)) if motion_active else max(2.2 * pitch, 55.0)
        )
        # When strict_pre_merge=True (before Pass 2), ONLY link high-confidence fragments or
        # genuinely disjoint complementary drift-epoch fragments (ov <= 0.35)!
        if strict_pre_merge:
            if motion_active and not (cos_v >= 0.88 and amp_r <= 1.40) and dmat[pchs[i], pchs[j]] <= max_drift_d:
                ov_ij = _state_overlap(trains[i], trains[j])
                if ov_ij <= 0.35:
                    cos_b, lag_b, amp_b = _bank_shared_sim(i, j, cos_v, lag, amp_r)
                    if ks4_merge_v2:
                        cos_b, lag_b, amp_b = _kriging_drift_pair_sim(i, j, cos_b, lag_b, amp_b)
                    if cos_b >= 0.78 and amp_b <= 1.70:
                        cos_v, lag, amp_r = cos_b, lag_b, amp_b
                        is_drift_match = True
            return cos_v, lag, amp_r, is_drift_match
        # Final merge: when motion is active on drifting probes, also check:
        # (a) mutually active same-state DriftBank templates,
        # (b) continuous Kriging-warped templates STRICTLY gated on complementary drift epochs (ov_ij <= 0.35,
        #     so co-firing vertical neighbor neurons are NEVER vertically teleported into each other!).
        if ks4_merge_v2:
            if motion_active and dmat[pchs[i], pchs[j]] <= max_drift_d:
                ov_ij = _state_overlap(trains[i], trains[j])
                cos_best, lag_best, amp_best = _bank_shared_sim(i, j, cos_v, lag, amp_r)
                if ov_ij <= 0.35:
                    cos_best, lag_best, amp_best = _kriging_drift_pair_sim(i, j, cos_best, lag_best, amp_best)
                    if (cos_best >= 0.78 and amp_best <= 1.85) or (cos_best >= 0.88 and amp_best <= 2.80):
                        return cos_best, lag_best, amp_best, True
                # Co-firing across shared drift states: upgrade similarity via same-state DriftBank
                # WITHOUT setting is_drift_match=True so full KS4 censored-CCG guard still applies!
                if cos_best > cos_v and amp_best <= 2.30:
                    cos_v, lag, amp_r = cos_best, lag_best, amp_best
            return cos_v, lag, amp_r, False
        if (
            motion_active
            and not ((cos_v >= cos_thresh and amp_r <= 1.50) or (cos_v >= 0.91 and amp_r <= 1.85))
            and dmat[pchs[i], pchs[j]] <= max_drift_d
        ):
            ov_ij = _state_overlap(trains[i], trains[j])
            cos_best, lag_best, amp_best = _bank_shared_sim(i, j, cos_v, lag, amp_r)
            if ov_ij <= 0.40:
                dy = float(y_coords[pchs[j]] - y_coords[pchs[i]])
                if abs(dy) <= max(1.8 * pitch, 42.0) and abs(dy) > 1.0:
                    shifted_pos = coords[tchs[j]].copy()
                    shifted_pos[:, 1] -= dy
                    nearest_c = np.argmin(cdist(shifted_pos, coords), axis=1).astype(np.int32)
                    cos_s, lag_s, amp_rs = best_lag_cosine_ch(tmpls[i], tchs[i], tmpls[j], nearest_c, 12)
                    if cos_s > cos_best:
                        cos_best, lag_best, amp_best = cos_s, lag_s, amp_rs
            if (
                (cos_best >= 0.87 and amp_best <= 1.55)
                or (cos_best >= 0.72 and amp_best <= 2.00 and ov_ij <= 0.35)
                or (cos_best >= 0.88 and amp_best <= 3.00 and ov_ij <= 0.40)
            ):
                cos_v, lag, amp_r = cos_best, lag_best, amp_best
                is_drift_match = True
        return cos_v, lag, amp_r, is_drift_match

    def _pair_is_cand(cos_v: float, amp_r: float, is_dm: bool) -> bool:
        if (cos_v >= cos_thresh and amp_r <= 1.50) or (cos_v >= 0.91 and amp_r <= 1.85) or is_dm:
            return True
        if ks4_merge_v2 and (not strict_pre_merge):
            if (cos_v >= 0.72 and amp_r <= 1.40) or (cos_v >= 0.92 and amp_r <= 2.30):
                return True
        return False

    # Order pairs by descending template similarity (parallel Numba pair scoring!)
    close_pair_r = max(65.0, min(105.0, drift_span_um + 38.0)) if motion_active else 65.0
    close_pairs: list[tuple[int, int]] = []
    for i in range(U):
        if len(trains[i]) == 0:
            alive[i] = False
            continue
        pi = int(pchs[i])
        for j in range(i + 1, U):
            if len(trains[j]) > 0 and dmat[pi, int(pchs[j])] <= close_pair_r:
                close_pairs.append((i, j))

    def _score_pair_batch(batch_p: list[tuple[int, int]]) -> list[tuple[float, int, int, int, float, bool]]:
        out_b = []
        for ii, jj in batch_p:
            cos_v, lag, amp_r, is_dm = _pair_sim(ii, jj)
            if _pair_is_cand(cos_v, amp_r, is_dm):
                out_b.append((cos_v, ii, jj, lag, amp_r, is_dm))
        return out_b

    cand_pairs = []
    n_w_mg = max(1, min(12, max(1, (os.cpu_count() or 4) - 2)))
    if n_w_mg > 1 and len(close_pairs) >= 1000:
        # Warm up Numba kernels single-threaded first
        best_lag_cosine_ch(
            tmpls[close_pairs[0][0]], tchs[close_pairs[0][0]], tmpls[close_pairs[0][1]], tchs[close_pairs[0][1]], 12
        )
        best_lag_cosine(tmpls[close_pairs[0][0]], tmpls[close_pairs[0][0]], 12)
        chunk_p = max(128, (len(close_pairs) + n_w_mg - 1) // n_w_mg)
        batches_p = [close_pairs[k : k + chunk_p] for k in range(0, len(close_pairs), chunk_p)]
        with ThreadPoolExecutor(max_workers=min(n_w_mg, len(batches_p))) as mg_pool:
            for sub_res in mg_pool.map(_score_pair_batch, batches_p):
                cand_pairs.extend(sub_res)
    else:
        cand_pairs = _score_pair_batch(close_pairs)

    cand_pairs.sort(key=lambda x: -x[0])

    lag_to_parent = np.zeros(U, dtype=np.int64)

    def _find_with_lag(x: int) -> tuple[int, int]:
        tot_lag = 0
        cur = x
        while parent[cur] != cur:
            tot_lag += int(lag_to_parent[cur])
            cur = int(parent[cur])
        return cur, tot_lag

    for _cos0, i0, j0, _lag0, _amp0, _dm0 in cand_pairs:
        ri, _ = _find_with_lag(i0)
        rj, _ = _find_with_lag(j0)
        if ri == rj or not alive[ri] or not alive[rj]:
            continue
        if len(trains[rj]) > len(trains[ri]):
            ri, rj = rj, ri
        cos_now, lag, amp_r, is_dm = _pair_sim(ri, rj)
        if not _pair_is_cand(cos_now, amp_r, is_dm):
            continue

        ti = trains[ri]
        # Exact lag sign: best_lag_cosine_ch aligns t_a[w + lag] with t_b[w], so t_b's peak sits at -lag relative to t_a!
        lag_shift = -int(lag) if ks4_merge_v2 else int(lag)
        tj = trains[rj] + lag_shift
        dedup_dt = 12 if is_dm else 5
        joint = np.sort(np.concatenate([ti, tj]))
        if len(joint) > 1:
            keep_j = np.concatenate([[True], np.diff(joint) > dedup_dt])
            joint = joint[keep_j]

        _, c_i, _ = refractory_stats(ti, fs, duration_s, ref_ms=ref_ms)
        _, c_j, _ = refractory_stats(tj, fs, duration_s, ref_ms=ref_ms)
        _, c_joint, _ = refractory_stats(joint, fs, duration_s, ref_ms=ref_ms)
        dip, exp_base = _ccg_dip_ratio(ti, tj, fs, ref_ms=ref_ms)

        ok_ref = c_joint <= (0.12 if strict_pre_merge else max(max_contam, max(c_i, c_j) + 0.04))
        is_std_path = (cos_now >= cos_thresh and amp_r <= 1.50) or (cos_now >= 0.91 and amp_r <= 1.85)
        if is_dm:
            ov = _state_overlap(ti, tj)
            if ks4_merge_v2:
                ok_ccg = (c_joint <= (0.12 if strict_pre_merge else 0.15)) and (ov <= 0.35)
            else:
                ok_ccg = (c_joint <= (0.12 if strict_pre_merge else 0.15)) and (
                    (ov <= 0.35) or (exp_base < 6.0) or (dip <= 0.35)
                )
        elif ks4_merge_v2 and (not strict_pre_merge) and (not is_std_path):
            # KS4 Statistically-Proven Censored-CCG Merge Path:
            # Recovers mid-cosine fragments (0.72..0.84, e.g. GT 37) and 2x amplitude doublets (cos>=0.92, ar<=2.30,
            # e.g. GT 444+u115 / GT 518+u363) STRICTLY when post-0.75ms CCG statistically proves same-neuron refractoriness!
            is_doublet = (cos_now >= 0.92) and (amp_r <= 2.30)
            ok_ccg = False
            if c_joint <= max(0.22 if is_doublet else 0.20, max(c_i, c_j) + 0.05):
                is_r_self, _, r12_s, _ = ks4_ccg_metrics(ti, ti, fs, censor_ms=0.75, max_ref_ms=5.0, same_train=True)
                if is_r_self or r12_s < 0.22 or c_i <= 0.15:
                    _, _, r12_x, q12_x = ks4_ccg_metrics(ti, tj, fs, censor_ms=0.75, max_ref_ms=5.0, same_train=False)
                    if is_doublet:
                        ok_ccg = (r12_x < 0.22) and (q12_x < 0.01) and (dip <= 0.40)
                    else:
                        ok_ccg = (r12_x < 0.20) and (q12_x < 0.005) and (dip <= 0.35)
                    ok_ref = ok_ccg
        else:
            if ks4_merge_v2 and (not strict_pre_merge):
                if exp_base < 4.0:
                    ok_ccg = (cos_now >= 0.87 and amp_r <= 1.32 and c_joint <= 0.14) or (
                        cos_now >= 0.94 and c_joint <= 0.12
                    )
                else:
                    ok_ccg = (dip <= 0.42) or (cos_now >= 0.94 and c_joint <= 0.12)
                if ok_ref and ok_ccg:
                    need_amp_proof = (amp_r > 1.24) and (min(len(ti), len(tj)) >= 0.25 * max(len(ti), len(tj)))
                    need_deadtime_chk = (exp_base >= 8.0) and not (cos_now >= 0.94 and amp_r <= 1.20)
                    if need_amp_proof or need_deadtime_chk:
                        _, _, r12_x, q12_x = ks4_ccg_metrics(
                            ti, tj, fs, censor_ms=0.75, max_ref_ms=5.0, same_train=False
                        )
                        if need_deadtime_chk and r12_x >= 0.38:
                            ok_ccg = False
                        elif need_amp_proof and not (r12_x < 0.20 and q12_x < 0.01):
                            ok_ccg = False
            else:
                ok_ccg = (exp_base < 4.0) or (dip <= 0.42) or (cos_now >= 0.94 and c_joint <= 0.12)
                # KS4-inspired censored-CCG & amplitude-mode false-merge guard (kilosort/CCG.py + template_matching.py:302):
                # 1) Old _ccg_dip_ratio includes |dt| in (0.17..0.75ms) where OMP WtW subtraction creates an artificial
                #    dead-time between same-channel neighbors! When exp_base>=20, require a real post-0.75ms trough (r12_x<0.42).
                # 2) Never merge two comparable-size clusters with large amplitude gap (amp_r>1.24, matching KS4 |dmu|<0.21)
                #    unless censored KS4 CCG statistically proves a refractory dip (r12_x<0.20 & q12_x<0.01).
                if ks4_arch and (not strict_pre_merge) and ok_ref and ok_ccg:
                    need_amp_proof = (amp_r > 1.24) and (min(len(ti), len(tj)) >= 0.30 * max(len(ti), len(tj)))
                    need_deadtime_chk = (exp_base >= 20.0) and not (cos_now >= 0.94 and amp_r <= 1.20)
                    if need_amp_proof or need_deadtime_chk:
                        _, _, r12_x, q12_x = ks4_ccg_metrics(
                            ti, tj, fs, censor_ms=0.75, max_ref_ms=5.0, same_train=False
                        )
                        if need_deadtime_chk and r12_x >= 0.42:
                            ok_ccg = False
                        elif need_amp_proof and not (r12_x < 0.20 and q12_x < 0.01):
                            ok_ccg = False
        if ok_ref and ok_ccg:
            ni, nj = len(ti), len(tj)
            if (not is_dm) and (not (ks4_merge_v2 and amp_r > 1.55)):
                ch_lut = {int(c): k for k, c in enumerate(tchs[rj])}
                b_in_i = np.zeros_like(tmpls[ri])
                W = tmpls.shape[1]
                for k, c in enumerate(tchs[ri]):
                    if int(c) in ch_lut:
                        col = tmpls[rj, :, ch_lut[int(c)]]
                        if lag >= 0:
                            b_in_i[lag:, k] = col[: W - lag]
                        else:
                            b_in_i[: W + lag, k] = col[-lag:]
                tmpls[ri] = (tmpls[ri] * ni + b_in_i * nj) / (ni + nj)
            trains[ri] = joint
            trains[rj] = np.empty(0, np.int64)
            alive[rj] = False
            parent[rj] = ri
            lag_to_parent[rj] = int(lag_shift)
            absorbed_counts[ri] += nj
            if is_dm:
                drift_merged[ri] = True
            if drift_merged[ri] or absorbed_counts[ri] >= max(10, int(0.15 * orig_counts[ri])):
                merged_root[ri] = True
            n_merges += 1

    if n_merges and (original_trains is not None or final_info is not None):
        # Check each original child against the final root with its accumulated
        # shift, before labels, spike times or duplicate events are changed.
        groups = {}
        for u in np.flatnonzero(parent != np.arange(U)):
            root, shift = _find_with_lag(int(u))
            groups.setdefault(root, []).append((int(u), shift))

        proposed = n_merges
        reserved = []
        for root, children in groups.items():
            members = [root] + [child for child, _ in children]
            basic_ok = extra_ok = True
            if original_trains is not None:
                for child, lag in children:
                    basic, extra = _final_ccg_pair_checks(
                        original_trains[root],
                        original_trains[child] + lag,
                        templates[root],
                        tmpl_chs[root],
                        templates[child],
                        tmpl_chs[child],
                        dmat[unit_chs[root], unit_chs[child]],
                        fs,
                        duration_s,
                        ref_ms,
                        post_6f_guard,
                    )
                    basic_ok &= basic
                    extra_ok &= extra
                    if not basic_ok:
                        break
            # The conservative split policy reserves groups that passed the
            # primary checks even if the extra low-cosine veto rejects the merge.
            if basic_ok:
                reserved.extend(members)
                if extra_ok:
                    continue
            parent[members] = members
            lag_to_parent[members] = 0
            tmpls[members] = templates[members]
            alive[members] = True
            merged_root[members] = False
            n_merges -= len(children)
        if final_info is not None:
            final_info.update(proposed=proposed, accepted=n_merges, reserved=reserved)

    # Remap spike labels & apply exact merge lags
    keep_u = np.flatnonzero(alive)
    old_to_new = np.full(U, -1, dtype=np.int32)
    for new_id, old_id in enumerate(keep_u):
        old_to_new[old_id] = new_id

    roots = np.empty(U, dtype=np.int32)
    final_lags = np.zeros(U, dtype=np.int64)
    for u in range(U):
        r_u, l_u = _find_with_lag(u)
        roots[u] = r_u
        final_lags[u] = l_u
    new_units = old_to_new[roots[units]]
    valid = new_units >= 0
    new_times = times[valid] + final_lags[units[valid]]
    new_units = new_units[valid]

    # Deduplicate same-unit near-simultaneous spikes (|dt| <= 10) created by merge
    ord_tu = np.lexsort((new_times, new_units))
    tu_t = new_times[ord_tu]
    tu_u = new_units[ord_tu]
    if len(tu_t) > 1:
        dup = (tu_u[1:] == tu_u[:-1]) & ((tu_t[1:] - tu_t[:-1]) <= 10)
        keep_mask = np.concatenate([[True], ~dup])
        tu_t, tu_u = tu_t[keep_mask], tu_u[keep_mask]
    ord_t = np.argsort(tu_t, kind="mergesort")
    tu_t, tu_u = tu_t[ord_t], tu_u[ord_t]

    if log_fn:
        log_fn(
            f"  [Stage 6b] CCG-verified merge done in {time.perf_counter() - t0:.2f}s | merges={n_merges} (U: {U}->{len(keep_u)})"
        )
    res = (tu_t, tu_u, tmpls[keep_u], tchs[keep_u], pchs[keep_u], n_merges)
    if return_keep and return_merged_mask:
        return (*res, keep_u.astype(np.int32), merged_root[keep_u])
    return (*res, keep_u.astype(np.int32)) if return_keep else res
