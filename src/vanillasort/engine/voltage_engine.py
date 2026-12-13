"""Stage 2: Unified Whitened Voltage Engine & Early Wingless-Noise Gate (`vanillasort_refactor`).

Consolidates:
  - Single-pass GPU spatial whitening (`gpu_whiten_array`) into read-only RAM shared across Stages 2-5.
  - Early drift-aligned wingless-noise gate (`early_noise_gate`) BEFORE Stage 2 template matching:
    drops ONLY unambiguous pure noise-peak clusters (those with no genuine AP waveform wings beyond
    the recording's own empirical noise autocorrelation) so real overlapped weak neurons on dense 10um
    probes are preserved for Stage 2 peeling while 20-50 pure noise clusters on OOD/high-noise
    recordings never waste matching passes or steal spikes.
  - Clean drift-aware, bump-bracketing whitened voltage template matching (`run_voltage_matching`).
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import psutil
from threadpoolctl import threadpool_limits
import torch


from vanillasort.engine._legacy import raw_fast
from vanillasort.engine._legacy import recall_postprocessing, vanillasort_pipeline as core
from vanillasort.engine.gpu_matching import gpu_whiten_array
from vanillasort.engine.motion_field import eval_motion_unit_trajectory
from vanillasort.engine.signal_kernels import fast_within_unit_keep
from vanillasort.engine.unified_post import _find_motion_for_channel, _post_censor_refractory_p, current_motion, fast_grid_session, fast_tc_measure_driver, make_fast_refinement_settings, motion_voltage_grid, prune_noise_units


def early_noise_gate(
    white: np.ndarray,
    recording,
    sorting,
    *,
    workers: int = 16,
    motion_estimates=None,
    prune_z: float = 2.65,
    pre_margin: float = 0.15,
    z_wing_min: float = 1.60,
    wing_margin: float = 0.08,
    min_flood_units: int = 5,
    min_flood_frac: float = 0.08,
    refrac_p_protect: float = 0.015,
):
    """Flood-triggered pre-matching noise gate: drops pure background noise clusters BEFORE Stage 2
    ONLY when a genuine noise-cluster flood is present (e.g. high-noise / OOD recordings where
    >= 5 and >= 8% of Stage-1 clusters are pure wingless noise peaks).

    On clean dense recordings (e.g. 10um probes with 0-2 weak overlapped clusters), returns
    immediately untouched so Stage 2 matching & crowded unmixing can rescue overlapped weak neurons.
    """
    t0 = perf_counter()
    unit_ids = list(sorting.unit_ids)
    n_u = len(unit_ids)
    n_samples, n_ch = white.shape
    if n_u < min_flood_units or n_samples < 3000:
        return sorting, dict(checked=n_u, dropped=0, dropped_spikes=0, flood=False, seconds=0.0)

    V = core.parallel.voltage
    FS = V.FS
    m_list = motion_estimates if motion_estimates is not None else current_motion()
    has_motion = bool(m_list) and any(item.get("active", False) for item in m_list)
    geometry = np.asarray(recording.get_channel_locations(), dtype=np.float64)
    groups = V.spatial_groups(recording)
    drift_mod = core.parallel.mixed.fast.previous
    group_pitch = {int(g): drift_mod.vertical_pitch(geometry[groups == g]) for g in np.unique(groups)}

    try:
        raw_main = sorting.get_property("main_channel_id")
        main_prop = None if raw_main is None else recording.ids_to_indices(raw_main)
    except (ValueError, TypeError, KeyError, IndexError):
        main_prop = None

    trains = [np.sort(np.asarray(sorting.get_unit_spike_train(u), np.int64)) for u in unit_ids]
    c_off = np.arange(-10, 15, dtype=np.int64)
    rng = np.random.default_rng(20261211)
    n_ctrl = min(1024, max(256, n_samples // 500))
    ctrl_t = np.sort(rng.integers(24, max(25, n_samples - 32), size=n_ctrl, dtype=np.int64))
    ctrl_idx = ctrl_t[:, None] + c_off[None, :]
    z_pre = max(1.90, float(prune_z) - float(pre_margin))
    z_pre_strong = z_pre + 0.35
    z_wing_strong = float(prune_z) + 0.20

    def _score_batch(loc_t: np.ndarray, ch_cand: np.ndarray):
        idx = loc_t[:, None] + c_off[None, :]
        sn = np.asarray(white[idx[:, :, None], ch_cand[None, None, :]], dtype=np.float32)
        sn -= sn.mean(axis=1, keepdims=True)
        he = np.median(sn[0::2], axis=0)
        ho = np.median(sn[1::2], axis=0)
        h = 0.5 * (he + ho)
        ch_e = (h * h).sum(axis=0)
        k6 = min(6, len(ch_cand))
        top = np.argsort(-ch_e)[:k6]
        he6, ho6, h6 = he[:, top], ho[:, top], h[:, top]
        nh = float(np.linalg.norm(h6))
        if nh < 1e-6:
            return 0.0, 0.0, 1.0
        u_e, s_e, vt_e = np.linalg.svd(he6, full_matrices=False)
        rk_e = min(2, len(s_e))
        he_d = (u_e[:, :rk_e] * s_e[:rk_e]) @ vt_e[:rk_e]
        ne_d = float(np.linalg.norm(he_d))
        u_o, s_o, vt_o = np.linalg.svd(ho6, full_matrices=False)
        rk_o = min(2, len(s_o))
        ho_d = (u_o[:, :rk_o] * s_o[:rk_o]) @ vt_o[:rk_o]
        no_d = float(np.linalg.norm(ho_d))
        if ne_d < 1e-6 or no_d < 1e-6:
            return 0.0, 0.0, 1.0
        d_odd = np.einsum("ntc,tc->n", sn[1::2][:, :, top], he_d / ne_d)
        d_eve = np.einsum("ntc,tc->n", sn[0::2][:, :, top], ho_d / no_d)
        z_raw = float(np.median(np.concatenate([d_odd, d_eve])))
        ch_top = ch_cand[top]
        cs = np.asarray(white[ctrl_idx[:, :, None], ch_top[None, None, :]], dtype=np.float32)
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
        return zb, wing_cross, wing_noise

    def eval_one(i: int):
        tr = trains[i]
        valid = tr[(tr >= 24) & (tr < n_samples - 32)]
        if len(valid) < 32:
            return True, True
        p_ref, exp_ref = _post_censor_refractory_p(tr)
        if exp_ref >= 2.0 and p_ref <= refrac_p_protect:
            return True, True
        region = np.arange(n_ch) if main_prop is None else np.flatnonzero(groups == groups[int(main_prop[i])])
        probe = valid[np.linspace(0, len(valid) - 1, min(64, len(valid)), dtype=int)]
        sn_p = np.asarray(white[probe[:, None] + c_off[None, :]][:, :, region], dtype=np.float32)
        sn_p -= sn_p.mean(axis=1, keepdims=True)
        med_p = np.median(sn_p, axis=0)
        main_idx = int(region[int(np.argmax((med_p * med_p).sum(axis=0)))])
        region = np.flatnonzero(groups == groups[main_idx])
        k_cand = min(16, len(region))
        ch_cand = region[
            np.argsort(((geometry[region] - geometry[main_idx]) ** 2).sum(axis=1), kind="stable")[:k_cand]
        ].astype(np.int32)

        batches = []
        m_item = _find_motion_for_channel(m_list, main_idx) if has_motion else None
        pitch_u = group_pitch.get(int(groups[main_idx]), 0.0)
        if m_item is not None and pitch_u > 0.0 and len(valid) >= 48:
            m_times = np.asarray(m_item["times"], dtype=np.float64)
            q_traj = eval_motion_unit_trajectory(m_item, float(geometry[main_idx, 1]))
            q_sp = np.interp(valid.astype(np.float64) / FS, m_times, q_traj)
            q_targets = (
                np.quantile(q_sp, [0.20, 0.50, 0.80])
                if (float(np.ptp(q_sp)) >= 0.25 * pitch_u and len(valid) >= 160)
                else [float(np.median(q_sp))]
            )
            coh_cut = 0.40 * pitch_u
            for qc in q_targets:
                dq = np.abs(q_sp - qc)
                close = np.flatnonzero(dq <= coh_cut)
                if len(close) >= 64:
                    sel = close[np.linspace(0, len(close) - 1, min(160, len(close)), dtype=int)]
                else:
                    take_n = min(96, len(valid))
                    sel = np.argpartition(dq, take_n - 1)[:take_n]
                    sel.sort()
                batches.append(valid[sel])
        else:
            if len(valid) >= 240:
                for q0, q1 in ((0.0, 0.34), (0.33, 0.67), (0.66, 1.0)):
                    part = valid[int(q0 * len(valid)) : max(int(q1 * len(valid)), int(q0 * len(valid)) + 1)]
                    if len(part) >= 64:
                        batches.append(part[np.linspace(0, len(part) - 1, min(160, len(part)), dtype=int)])
            if not batches:
                batches.append(valid[np.linspace(0, len(valid) - 1, min(160, len(valid)), dtype=int)])

        keep_wing = False
        keep_pre = False
        for b in batches:
            zb, w_cross, w_noise = _score_batch(b, ch_cand)
            if zb >= z_wing_strong or (zb >= z_wing_min and w_cross >= w_noise + wing_margin):
                keep_wing = True
            if zb >= z_pre_strong or (zb >= z_pre and w_cross >= w_noise + 0.10):
                keep_pre = True
            if keep_wing and keep_pre:
                break
        return keep_wing, keep_pre

    with threadpool_limits(1):
        if n_u <= 1 or workers <= 1:
            results = [eval_one(i) for i in range(n_u)]
        else:
            with ThreadPoolExecutor(min(workers, n_u)) as pool:
                results = list(pool.map(eval_one, range(n_u)))

    wingless_cnt = sum(1 for kw, _ in results if not kw)
    is_flood = (wingless_cnt >= int(min_flood_units)) and (wingless_cnt / max(1, n_u) >= float(min_flood_frac))
    if not is_flood:
        return sorting, dict(
            checked=n_u,
            wingless=int(wingless_cnt),
            flood=False,
            dropped=0,
            dropped_spikes=0,
            seconds=perf_counter() - t0,
        )

    kept_ids = [uid for uid, (_, kp) in zip(unit_ids, results) if kp]
    dropped_spikes = sum(len(trains[i]) for i, (_, kp) in enumerate(results) if not kp)
    n_drop = n_u - len(kept_ids)
    out = sorting.select_units(kept_ids) if n_drop > 0 else sorting
    audit = dict(
        checked=n_u,
        wingless=int(wingless_cnt),
        flood=True,
        dropped=n_drop,
        dropped_spikes=int(dropped_spikes),
        z_pre=round(float(z_pre), 3),
        seconds=perf_counter() - t0,
    )
    return out, audit


def _eval_whitened_unit_stats(
    white: np.ndarray,
    recording,
    sorting,
    target_unit_ids,
    *,
    workers: int = 16,
    motion_estimates=None,
    refrac_p_protect: float = 0.015,
):
    """Evaluate drift-aligned cross-fold whitened template Z, empirical AP wing excess,
    and post-censor refractory p-value for a target subset of units (0 extra disk reads).
    """
    n_u = len(target_unit_ids)
    n_samples, n_ch = white.shape
    if n_u == 0 or n_samples < 3000:
        return {}

    V = core.parallel.voltage
    FS = V.FS
    m_list = motion_estimates if motion_estimates is not None else current_motion()
    has_motion = bool(m_list) and any(item.get("active", False) for item in m_list)
    geometry = np.asarray(recording.get_channel_locations(), dtype=np.float64)
    groups = V.spatial_groups(recording)
    drift_mod = core.parallel.mixed.fast.previous
    group_pitch = {int(g): drift_mod.vertical_pitch(geometry[groups == g]) for g in np.unique(groups)}

    try:
        raw_main = sorting.get_property("main_channel_id")
        all_ids = list(sorting.unit_ids)
        main_map = (
            {u: int(idx) for u, idx in zip(all_ids, recording.ids_to_indices(raw_main))}
            if raw_main is not None
            else {}
        )
    except (ValueError, TypeError, KeyError, IndexError):
        main_map = {}

    trains = [np.sort(np.asarray(sorting.get_unit_spike_train(u), np.int64)) for u in target_unit_ids]
    c_off = np.arange(-10, 15, dtype=np.int64)
    rng = np.random.default_rng(20261211)
    n_ctrl = min(1024, max(256, n_samples // 500))
    ctrl_t = np.sort(rng.integers(24, max(25, n_samples - 32), size=n_ctrl, dtype=np.int64))
    ctrl_idx = ctrl_t[:, None] + c_off[None, :]

    def _score_batch(loc_t: np.ndarray, ch_cand: np.ndarray):
        idx = loc_t[:, None] + c_off[None, :]
        sn = np.asarray(white[idx[:, :, None], ch_cand[None, None, :]], dtype=np.float32)
        sn -= sn.mean(axis=1, keepdims=True)
        he = np.median(sn[0::2], axis=0)
        ho = np.median(sn[1::2], axis=0)
        h = 0.5 * (he + ho)
        ch_e = (h * h).sum(axis=0)
        k6 = min(6, len(ch_cand))
        top = np.argsort(-ch_e)[:k6]
        he6, ho6, h6 = he[:, top], ho[:, top], h[:, top]
        nh = float(np.linalg.norm(h6))
        if nh < 1e-6:
            return 0.0, -1.0
        u_e, s_e, vt_e = np.linalg.svd(he6, full_matrices=False)
        rk_e = min(2, len(s_e))
        he_d = (u_e[:, :rk_e] * s_e[:rk_e]) @ vt_e[:rk_e]
        ne_d = float(np.linalg.norm(he_d))
        u_o, s_o, vt_o = np.linalg.svd(ho6, full_matrices=False)
        rk_o = min(2, len(s_o))
        ho_d = (u_o[:, :rk_o] * s_o[:rk_o]) @ vt_o[:rk_o]
        no_d = float(np.linalg.norm(ho_d))
        if ne_d < 1e-6 or no_d < 1e-6:
            return 0.0, -1.0
        d_odd = np.einsum("ntc,tc->n", sn[1::2][:, :, top], he_d / ne_d)
        d_eve = np.einsum("ntc,tc->n", sn[0::2][:, :, top], ho_d / no_d)
        z_raw = float(np.median(np.concatenate([d_odd, d_eve])))
        ch_top = ch_cand[top]
        cs = np.asarray(white[ctrl_idx[:, :, None], ch_top[None, None, :]], dtype=np.float32)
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
        return zb, wing_cross - wing_noise

    def eval_one(i: int):
        uid = target_unit_ids[i]
        tr = trains[i]
        valid = tr[(tr >= 24) & (tr < n_samples - 32)]
        p_ref, exp_ref = _post_censor_refractory_p(tr)
        if len(valid) < 32:
            return (99.0, 1.0, p_ref, exp_ref, len(tr), True, [])
        if exp_ref >= 2.0 and p_ref <= refrac_p_protect:
            return (99.0, 1.0, p_ref, exp_ref, len(tr), True, [])
        m_ch = main_map.get(uid)
        region = np.arange(n_ch) if m_ch is None else np.flatnonzero(groups == groups[m_ch])
        probe = valid[np.linspace(0, len(valid) - 1, min(64, len(valid)), dtype=int)]
        sn_p = np.asarray(white[probe[:, None] + c_off[None, :]][:, :, region], dtype=np.float32)
        sn_p -= sn_p.mean(axis=1, keepdims=True)
        med_p = np.median(sn_p, axis=0)
        main_idx = int(region[int(np.argmax((med_p * med_p).sum(axis=0)))])
        region = np.flatnonzero(groups == groups[main_idx])
        k_cand = min(16, len(region))
        ch_cand = region[
            np.argsort(((geometry[region] - geometry[main_idx]) ** 2).sum(axis=1), kind="stable")[:k_cand]
        ].astype(np.int32)

        batches = []
        m_item = _find_motion_for_channel(m_list, main_idx) if has_motion else None
        pitch_u = group_pitch.get(int(groups[main_idx]), 0.0)
        if m_item is not None and pitch_u > 0.0 and len(valid) >= 48:
            m_times = np.asarray(m_item["times"], dtype=np.float64)
            q_traj = eval_motion_unit_trajectory(m_item, float(geometry[main_idx, 1]))
            q_sp = np.interp(valid.astype(np.float64) / FS, m_times, q_traj)
            q_targets = (
                np.quantile(q_sp, [0.20, 0.50, 0.80])
                if (float(np.ptp(q_sp)) >= 0.25 * pitch_u and len(valid) >= 160)
                else [float(np.median(q_sp))]
            )
            coh_cut = 0.40 * pitch_u
            for qc in q_targets:
                dq = np.abs(q_sp - qc)
                close = np.flatnonzero(dq <= coh_cut)
                if len(close) >= 64:
                    sel = close[np.linspace(0, len(close) - 1, min(160, len(close)), dtype=int)]
                else:
                    take_n = min(96, len(valid))
                    sel = np.argpartition(dq, take_n - 1)[:take_n]
                    sel.sort()
                batches.append(valid[sel])
        else:
            if len(valid) >= 240:
                for q0, q1 in ((0.0, 0.34), (0.33, 0.67), (0.66, 1.0)):
                    part = valid[int(q0 * len(valid)) : max(int(q1 * len(valid)), int(q0 * len(valid)) + 1)]
                    if len(part) >= 64:
                        batches.append(part[np.linspace(0, len(part) - 1, min(160, len(part)), dtype=int)])
            if not batches:
                batches.append(valid[np.linspace(0, len(valid) - 1, min(160, len(valid)), dtype=int)])

        pairs = [_score_batch(b, ch_cand) for b in batches]
        best_z = max(z for z, _ in pairs)
        best_w = max(w for _, w in pairs)
        return (best_z, best_w, p_ref, exp_ref, len(tr), False, pairs)

    with threadpool_limits(1):
        if n_u <= 1 or workers <= 1:
            res = [eval_one(i) for i in range(n_u)]
        else:
            with ThreadPoolExecutor(min(workers, n_u)) as pool:
                res = list(pool.map(eval_one, range(n_u)))
    return dict(zip(target_unit_ids, res))


def whitened_pre_curation(
    white: np.ndarray,
    recording,
    sorting,
    *,
    workers: int = 16,
    motion_estimates=None,
    prune_z: float = 2.65,
    pre_margin: float = 0.15,
    wing_margin: float = 0.05,
    refrac_p_protect: float = 0.015,
):
    """Tier-1 Whitened Pre-Stage-2 Curation (replaces legacy un-whitened `curation`!).

    Checks ONLY `drift_active_unit & (drift_fit_fraction == 0)` seeds directly on `white`
    (0 extra HDD reads, 0 RAM copies, <0.5s) and drops ONLY unambiguous wingless pure noise
    (`best_z < prune_z - 0.15` AND `best_wing_diff < 0.05`, never dropping winged weak/overlapped
    neurons or refractory-protected units). Returns `(pruned_sorting, audit, surviving_unfit_ids)`.
    """
    t0 = perf_counter()
    uids = list(sorting.unit_ids)
    try:
        ff = np.asarray(sorting.get_property("drift_fit_fraction"), dtype=np.float32)
        act = np.asarray(sorting.get_property("drift_active_unit"), dtype=bool)
    except Exception:
        return sorting, dict(checked_unfitted=0, dropped=0, dropped_spikes=0, seconds=0.0), set()
    unfit_ids = [u for u, f, a in zip(uids, ff, act) if a and f == 0.0]
    if not unfit_ids:
        return sorting, dict(checked_unfitted=0, dropped=0, dropped_spikes=0, seconds=0.0), set()

    z_pre = float(prune_z) - float(pre_margin)
    stats = _eval_whitened_unit_stats(
        white, recording, sorting, unfit_ids,
        workers=workers, motion_estimates=motion_estimates, refrac_p_protect=refrac_p_protect,
    )
    drop_ids = set()
    dropped_spikes = 0
    for u, (bz, bw, _pr, _er, nsp, protected, _pairs) in stats.items():
        if not protected and bz < z_pre and bw < float(wing_margin):
            drop_ids.add(u)
            dropped_spikes += nsp

    out = sorting.select_units([u for u in uids if u not in drop_ids]) if drop_ids else sorting
    surviving_unfit = set(unfit_ids) - drop_ids
    audit = dict(
        checked_unfitted=len(unfit_ids),
        dropped=len(drop_ids),
        dropped_spikes=int(dropped_spikes),
        surviving_unfitted=len(surviving_unfit),
        z_pre=round(z_pre, 3),
        seconds=perf_counter() - t0,
    )
    return out, audit, surviving_unfit


def prune_unfitted_wingless(
    white: np.ndarray,
    recording,
    sorting,
    unfit_ids,
    *,
    workers: int = 16,
    motion_estimates=None,
    prune_z: float = 2.65,
    wingless_delta: float = 0.70,
    wing_margin: float = 0.10,
    refrac_p_protect: float = 0.002,
):
    """Stage-3 post-matching sweep for surviving pure `fit_fraction == 0` drift seeds.

    Preserves 100% of winged real weak SNR 2-6 neurons (`zb >= prune_z and wdiff >= 0.10`)
    and clear refractory dips (`p_ref <= 0.002`), while sweeping wingless noise shards that
    crossed `z = 3.00` during Stage 2 (`zb < prune_z + 0.70` and `wdiff < 0.10`).
    """
    t0 = perf_counter()
    uids = list(sorting.unit_ids)
    targets = [u for u in uids if u in unfit_ids]
    if not targets:
        return sorting, dict(checked=0, dropped=0, dropped_spikes=0, seconds=0.0)

    z_wingless = float(prune_z) + float(wingless_delta)
    stats = _eval_whitened_unit_stats(
        white, recording, sorting, targets,
        workers=workers, motion_estimates=motion_estimates, refrac_p_protect=refrac_p_protect,
    )
    drop_ids = set()
    dropped_spikes = 0
    for u, (_bz, _bw, _pr, _er, nsp, protected, pairs) in stats.items():
        if protected:
            continue
        keep = any(zb >= z_wingless or (zb >= float(prune_z) and wd >= float(wing_margin)) for zb, wd in pairs)
        if not keep:
            drop_ids.add(u)
            dropped_spikes += nsp

    out = sorting.select_units([u for u in uids if u not in drop_ids]) if drop_ids else sorting
    audit = dict(
        checked=len(targets),
        dropped=len(drop_ids),
        dropped_spikes=int(dropped_spikes),
        z_wingless=round(z_wingless, 3),
        seconds=perf_counter() - t0,
    )
    return out, audit


def run_voltage_matching(
    white: np.ndarray,
    recording,
    sorting,
    *,
    passes: int = 2,
    template_recall_z: float = core.DEFAULT_TEMPLATE_RECALL_Z,
    additional_spikes: bool = True,
    workers: int = 16,
    device: str = "cuda",
    gpu_post: bool = True,
    motion_estimates=None,
    on_stage=None,
):
    """Run clean multi-pass drift-aware whitened voltage template matching directly on `white`,
    with calibrated `template_recall_z` materialization and final-pass template competition
    reassignment (`fast_tc_measure_driver` -> `reassign("small_margin")` -> `_add_supported`).
    """
    t0 = perf_counter()
    if not len(sorting.unit_ids) or passes <= 0:
        return sorting, dict(seconds=0.0, passes=0, pass_history=[])

    # Build settings with exact `template_recall_z` materialize policy (`passes=None` so we drive the loop cleanly)
    local = make_fast_refinement_settings(
        template_recall_z, passes=None, device=device, gpu_post=gpu_post
    )
    current = sorting
    history = []

    with threadpool_limits(1), ThreadPoolExecutor(workers) as pool:
        for p_idx in range(int(passes)):
            tp = perf_counter()
            if on_stage is not None:
                on_stage("Voltage matching", f"pass {p_idx + 1}/{passes}", (p_idx + 0.2) / passes)
            grid = motion_voltage_grid(
                white, recording, current, pool, workers, motion_estimates=motion_estimates
            )
            block_report = {"voltage_block_workers": []}
            events = local._voltage_catalog(
                white, recording, current, grid, workers, pool, block_report
            )
            # CRITICAL: use `local.voltage.materialize` (carries calibrated `template_recall_z=5.2`), NOT raw core!
            current, changes = local.voltage.materialize(current, events, "calibrated", clean=True)

            recall_details = None
            if p_idx == int(passes) - 1 and len(current.unit_ids):
                # Final-pass template competition reassignment + supported residual spike recovery
                t_rel = perf_counter()
                observations = fast_tc_measure_driver(white, grid[1:], current, workers=workers)
                current, moves = recall_postprocessing.reassign(current, observations, "small_margin")
                rel_s = perf_counter() - t_rel
                added_sup = 0
                t_sup = perf_counter()
                if additional_spikes and len(current.unit_ids):
                    trains_cur = [current.get_unit_spike_train(uid) for uid in current.unit_ids]
                    model_cur = (trains_cur, *grid[1:])
                    ev_sup = local._voltage_catalog(
                        white, recording, current, model_cur, workers, pool, block_report
                    )
                    current, added_sup = recall_postprocessing._add_supported(
                        current, ev_sup, fast_within_unit_keep
                    )
                recall_details = dict(
                    reassigned=len(moves),
                    added=int(added_sup),
                    relabel_seconds=rel_s,
                    additional_scan_seconds=perf_counter() - t_sup,
                )

            history.append(
                dict(
                    pass_index=p_idx + 1,
                    seconds=perf_counter() - tp,
                    units=int(len(current.unit_ids)),
                    changes=changes,
                    recall_postprocessing=recall_details,
                )
            )
            if not len(current.unit_ids):
                break

    for key in sorting.get_annotation_keys():
        if key not in current.get_annotation_keys():
            current.annotate(**{key: sorting.get_annotation(key)})

    audit = dict(
        seconds=perf_counter() - t0,
        passes=len(history),
        pass_history=history,
    )
    return current, audit


def gpu_whiten_array_stream(
    signal: np.ndarray,
    recording,
    groups: np.ndarray,
    folder: Path,
    *,
    device: str = "cuda",
    rho_mult: float = 0.0,
    inplace_if_low_ram: bool = False,
):
    """Bit-exact dedicated-CUDA-stream version of `gpu_whiten_array` safe to overlap
    with CPU Tracking (`bank/link/discover/split`) without `empty_cache()` stalls.
    """
    n, c = signal.shape
    ii = np.linspace(1, n - 1, min(85000, n - 1), dtype=np.int64)
    a = np.asarray(signal[ii], np.float64)
    if rho_mult > 0.0:
        b = np.asarray(signal[ii - 1], np.float64)
        a_clip, b_clip = np.clip(a, -2.5, 2.5), np.clip(b, -2.5, 2.5)
        rho = float(
            np.clip(
                rho_mult
                * np.median(
                    np.sum(a_clip * b_clip, axis=0)
                    / np.maximum(1e-10, (b_clip * b_clip).sum(axis=0))
                ),
                0,
                0.90,
            )
        )
        innovation = a - rho * b
    else:
        rho = 0.0
        innovation = a
    mad = lambda arr: 1.4826 * np.median(
        np.abs(arr - np.median(np.array(arr.T, order="C", copy=True), axis=1, overwrite_input=True)[None, :]).T.copy(),
        axis=1,
        overwrite_input=True,
    )
    scale = np.maximum(mad(innovation), 1e-4)
    z = np.clip(innovation / scale, -2.5, 2.5)
    W = np.zeros((c, c), np.float64)
    for g in np.unique(groups):
        ids = np.flatnonzero(groups == g)
        cov = np.atleast_2d(np.cov(z[:, ids], rowvar=False))
        cov = 0.85 * cov + 0.15 * np.diag(np.maximum(np.diag(cov), 1e-4))
        d, u = np.linalg.eigh(cov)
        W[np.ix_(ids, ids)] = (u / np.sqrt(np.maximum(d, 0.025))) @ u.T
    W /= scale[:, None]
    W /= np.maximum(mad(innovation @ W), 1e-4)[None, :]
    W32 = np.ascontiguousarray(W, dtype=np.float32)

    out = None
    out_path = None
    in_place = False
    avail = psutil.virtual_memory().available
    need = n * c * 4
    if avail >= need + 3 * 1024**3:
        try:
            out = np.empty((n, c), dtype=np.float32)
        except MemoryError:
            out = None
    if out is None and inplace_if_low_ram:
        base_arr = (
            signal.base
            if (
                isinstance(signal, np.ndarray)
                and not isinstance(signal, np.memmap)
                and isinstance(signal.base, np.ndarray)
                and not isinstance(signal.base, np.memmap)
                and signal.base.shape == signal.shape
                and signal.base.dtype == np.float32
            )
            else signal
        )
        if (
            isinstance(base_arr, np.ndarray)
            and not isinstance(base_arr, np.memmap)
            and base_arr.dtype == np.float32
            and base_arr.flags.c_contiguous
        ):
            base_arr.flags.writeable = True
            out = base_arr
            in_place = True
    if out is None:
        folder.mkdir(parents=True, exist_ok=True)
        out_path = folder / "whitened_shared.npy"
        out = np.lib.format.open_memmap(out_path, mode="w+", dtype=np.float32, shape=(n, c))

    use_gpu = torch.device(device).type == "cuda" and torch.cuda.is_available()
    step = 240_000
    prev_tail = None
    if use_gpu:
        dev = torch.device(device)
        stream = torch.cuda.Stream(device=dev)
        with torch.cuda.stream(stream):
            Wg = torch.from_numpy(W32).to(dev)
            rho_f = float(np.float32(rho))
            for first in range(0, n, step):
                stop = min(first + step, n)
                raw_cur = np.array(signal[first:stop], dtype=np.float32, order="C", copy=True)
                cur_g = torch.from_numpy(raw_cur).to(dev)
                if rho_f == 0.0:
                    res_g = cur_g @ Wg
                else:
                    next_tail = raw_cur[-1].copy()
                    prev_g = torch.empty_like(cur_g)
                    if first == 0:
                        prev_g[0] = cur_g[0]
                    else:
                        prev_g[0] = torch.from_numpy(prev_tail).to(dev)
                    if len(raw_cur) > 1:
                        prev_g[1:] = cur_g[:-1]
                    res_g = (cur_g - rho_f * prev_g) @ Wg
                    prev_tail = next_tail
                out[first:stop] = res_g.cpu().numpy()
            del Wg
        stream.synchronize()
    else:
        for first in range(0, n, 90000):
            stop = min(first + 90000, n)
            raw = np.array(signal[first:stop], dtype=np.float32, order="C", copy=True)
            if rho == 0.0:
                out[first:stop] = raw @ W32
            else:
                next_tail = raw[-1].copy()
                prev = np.empty_like(raw)
                prev[0] = raw[0] if first == 0 else prev_tail
                if len(raw) > 1:
                    prev[1:] = raw[:-1]
                out[first:stop] = (raw - rho * prev) @ W32
                prev_tail = next_tail

    if isinstance(out, np.memmap):
        out.flush()
        out._mmap.close()
        del out
        out = np.load(out_path, mmap_mode="r")
    else:
        out.flags.writeable = False
    meta = dict(samples=n, channels=c, ar1=rho, shrinkage=0.15, ground_truth_used=False, inplace=in_place)
    return out, meta, out_path


__all__ = [
    "early_noise_gate",
    "fast_grid_session",
    "gpu_whiten_array",
    "gpu_whiten_array_stream",
    "motion_voltage_grid",
    "prune_noise_units",
    "prune_unfitted_wingless",
    "run_voltage_matching",
    "whitened_pre_curation",
]
