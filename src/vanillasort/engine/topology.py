"""Stage 3: Single-Pass Unified Topological Cleanup (`vanillasort_refactor`).

Eliminates the fragmented 3x-Split + 3x-Join ping-pong across legacy Stages 6, 7a, and 7b
while preserving exact causal ordering and building drift-warped unit profiles ONLY ONCE:

  1. Grid Residual Split (`_grid_split_stage`):
       Single-pass `streaming_grid_splits` on normal recordings; full multi-way crowded unmixing
       (`corrections(2)` -> `grid_splits` -> `families(2)` -> `grid_splits`) ONLY when heavily
       crowded (`>= 3` credible splits and `>= 4.5%` spike mass, e.g. 64ch 10um dense probes).
  2. Coincidence Reconcile (`released.reconcile(white, ..., "assign")`):
       Resolves exact spike collisions right after grid splits.
  3. Single-Profile-Build Fragment Linking Pass A (`noise_open`):
       Builds drift-warped unit profiles ONCE per unit and merges clear fragments, updating
       profiles incrementally only for the few units that actually merged.
  4. Post-Merge Noise-Unit Gate (`prune_noise_units`):
       Sweeps any remaining noise shards in O(1) from the cached profile table.
  5. Drift-Aligned Refractory + Spatial-Modes Split (`fast_refractory_find(spatial=True)`):
       Runs on clean, merged, noise-pruned units; incrementally rebuilds profiles ONLY for
       the 0-2 split parent/child pairs.
  6. Fragment Linking Pass B (`adaptive` trough merge):
       Reuses the EXACT cached profiles from Step 3 (zero redundant profile computation!)
       to resolve any remaining refractory-trough fragment pairs.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

import numpy as np
from scipy.spatial.distance import cdist
import spikeinterface as si
from threadpoolctl import threadpool_limits


from vanillasort.engine._legacy import raw_fast
from vanillasort.engine._legacy import fast_fragments
from vanillasort.engine._legacy import fragment_pairs
from vanillasort.engine._legacy import legacy_links
from vanillasort.engine._legacy import refractory_split
from vanillasort.engine._legacy import fragment_link as old_link, macro_precision_sort as released, polish, split_sort
from vanillasort.engine._legacy import vanillasort_pipeline as core
from vanillasort.engine.unified_post import _FAST_FRAG_EPOCH, _FAST_FRAG_PROFILE, _build_motion_frag_fns, current_motion, fast_refractory_find, fast_tc_measure_driver, make_fast_refinement_settings, prune_noise_units, streaming_grid_splits


from vanillasort.engine.voltage_engine import prune_unfitted_wingless


def _grid_split_stage(
    white: np.ndarray,
    recording,
    sorting,
    folder: Path,
    *,
    workers: int = 16,
    device: str = "cuda",
    gpu_post: bool = True,
    allow_crowded_polish: bool = True,
    split_report=None,
):
    """Run residual waveform grid splits with exact crowded multi-way unmixing when needed."""
    t0 = perf_counter()
    if not len(sorting.unit_ids):
        return sorting, dict(grid_splits=0, crowded=False, mode="empty", seconds=0.0)

    split_grid, _, decisions = streaming_grid_splits(
        white, recording, sorting, folder, "moderate", workers, split_report=split_report
    )
    count = len(sorting.to_spike_vector())
    counts = sorting.count_num_spikes_per_unit(outputs="array")
    median = float(np.median(counts)) if len(counts) else 0.0
    credible_fn = released.refine.__globals__["_credible"]
    subset_fn = released.refine.__globals__["_subset"]
    eligible = lambda d: credible_fn(d, median)
    solid = [d for d in decisions if eligible(d)]
    out = subset_fn(sorting, split_grid, decisions, eligible)
    mass = sum(d["count"] for d in solid) / max(1, count)
    crowded = bool(allow_crowded_polish and len(solid) >= 3 and mass >= 0.045)

    mode = "labels"
    global_rounds = 0
    family_rounds = 0
    second_splits = 0

    if crowded:
        fast_local_settings = partial(make_fast_refinement_settings, device=device, gpu_post=gpu_post)
        fast_core_ns = SimpleNamespace(**{**vars(core), "_refinement_settings": fast_local_settings})
        fast_corrections = core.parallel.clone(
            polish.corrections,
            {**polish.corrections.__globals__, "core": fast_core_ns, "measure": fast_tc_measure_driver},
        )
        fast_families = core.parallel.clone(
            split_sort.families,
            {**split_sort.families.__globals__, "core": fast_core_ns, "measure": fast_tc_measure_driver},
        )
        steps = fast_corrections(white, recording, sorting, 2, workers=workers)
        polished = None
        try:
            first, stats = next(steps)
            if stats["reassigned"] / max(1, count) >= 0.012:
                polished, _ = next(steps)
        finally:
            steps.close()

        if polished is not None:
            out, active, ds1 = streaming_grid_splits(
                white, recording, polished, folder, "moderate", workers, split_report=split_report
            )
            mode = "refine_and_split"
            global_rounds = 2
            decisions = ds1
            if active:
                for out, _ in fast_families(white, recording, out, active, 2, workers=workers):
                    pass
                family_rounds = 2
            out, _, ds2 = streaming_grid_splits(
                white, recording, out, folder, "moderate", workers, split_report=split_report
            )
            second_splits = len(ds2)

    return out, dict(
        grid_splits=len(solid) if mode == "labels" else len(decisions) + second_splits,
        crowded=crowded,
        mode=mode,
        global_rounds=global_rounds,
        family_rounds=family_rounds,
        second_splits=second_splits,
        seconds=perf_counter() - t0,
    )


def _decorate_profile(p):
    if p is None:
        return None
    p["seen"] = set()
    p["coarse"] = {**p, "epochs": {}, "quality": {}}
    p["detail"] = {
        **p["coarse"],
        "epochs": dict.fromkeys(p["epochs"]),
        "quality": dict.fromkeys(p["epochs"]),
    }
    return p


def run_unified_topology(
    white: np.ndarray,
    recording,
    sorting,
    folder: Path,
    *,
    workers: int = 16,
    device: str = "cuda",
    gpu_post: bool = True,
    prune_noise: bool = True,
    prune_z: float = 2.65,
    unfitted_drift_ids=None,
    allow_crowded_polish: bool = True,
    motion_estimates=None,
    split_report=None,
    on_stage=None,
):
    """Execute the single consolidated topological cleanup stage with ONE shared profile build:
      1. Grid Split (with exact crowded recovery only when crowded)
      2. Coincidence Reconcile
      3. Single Profile Build + Fragment Link Pass A (`noise_open`)
      4. Post-Merge Noise-Unit Gate (`prune_noise_units`)
      5. Drift-Aligned Refractory + Spatial-Modes Split (incremental profile update only for split units)
      6. Fragment Link Pass B (`adaptive` trough merge reusing the exact cached profiles)
    """
    t0 = perf_counter()
    secs = {}
    if not len(sorting.unit_ids):
        return sorting, dict(wall_seconds=0.0, seconds=secs, seed_units=0, units=0)

    # 1. Grid Residual Splits
    if on_stage is not None:
        on_stage("Unified topology", "grid waveform splits", 0.10)
    t = perf_counter()
    grid_out, grid_audit = _grid_split_stage(
        white, recording, sorting, folder,
        workers=workers, device=device, gpu_post=gpu_post,
        allow_crowded_polish=allow_crowded_polish, split_report=split_report,
    )
    secs["grid_split"] = perf_counter() - t

    # 2. Coincidence Reconcile
    if on_stage is not None:
        on_stage("Unified topology", "coincidence reconciliation", 0.35)
    t = perf_counter()
    curated, coinc_audit = released.reconcile(white, grid_out, "assign")
    secs["coincidences"] = perf_counter() - t

    # Prepare shared drift-warped profile functions ONCE for both Pass A and Pass B
    m_list = motion_estimates if motion_estimates is not None else current_motion()
    has_motion = bool(m_list) and any(item.get("active", False) for item in m_list)
    if has_motion:
        prof_fn, epoch_fn = _build_motion_frag_fns(recording, m_list)
    else:
        prof_fn, epoch_fn = _FAST_FRAG_PROFILE, _FAST_FRAG_EPOCH

    coords = np.asarray(recording.get_channel_locations(), dtype=np.float64)
    dist = cdist(coords, coords)
    np.fill_diagonal(dist, np.inf)
    pitch = float(np.median(dist.min(axis=1)))
    groups = core.parallel.voltage.spatial_groups(recording)

    def _make_one(tr):
        return _decorate_profile(prof_fn(white, coords, tr))

    # 3. Single Profile Build + Fragment Link Pass A (`noise_open`)
    if on_stage is not None:
        on_stage("Unified topology", "fragment link (pass A)", 0.50)
    t = perf_counter()
    ids_cur = list(curated.unit_ids)
    trains_a = {k: curated.get_unit_spike_train(uid) for k, uid in enumerate(ids_cur)}
    lineage = {k: [k] for k in trains_a}
    known = {}
    noise_open_decisions = []

    with threadpool_limits(1), ThreadPoolExecutor(workers) as pool:
        profiles_a = dict(zip(trains_a, pool.map(_make_one, trains_a.values()))) if len(trains_a) >= 2 else {}

        if len(trains_a) >= 2:
            for _turn in range(4):
                keys = list(trains_a)
                rows = list(
                    pool.map(
                        partial(
                            legacy_links._coarse_row,
                            profiles_a, trains_a, pitch, groups, known, keys, "noise_open",
                        ),
                        range(len(keys)),
                    )
                )
                pending = []
                for checked, possible in rows:
                    known.update(dict.fromkeys(checked))
                    pending.extend(possible)
                needed = set()
                for i, j in pending:
                    for a, b in legacy_links._selected_epochs(profiles_a[i]["epochs"], profiles_a[j]["epochs"]):
                        if a not in profiles_a[i]["seen"]:
                            needed.add((i, a))
                        if b not in profiles_a[j]["seen"]:
                            needed.add((j, b))
                if needed:
                    needed_sorted = sorted(needed)
                    for (i, k_ep), (h_ep, q_ep) in zip(
                        needed_sorted, pool.map(partial(epoch_fn, white, profiles_a), needed_sorted)
                    ):
                        p = profiles_a[i]
                        p["detail"]["epochs"][k_ep] = h_ep
                        p["detail"]["quality"][k_ep] = q_ep
                        p["seen"].add(k_ep)
                if pending:
                    known.update(
                        zip(
                            pending,
                            pool.map(
                                partial(legacy_links._detail, profiles_a, trains_a, pitch, "noise_open"),
                                pending,
                            ),
                        )
                    )
                edges = []
                for (i, j), d in known.items():
                    if d is None:
                        continue
                    quality = min(d["local"], d["cos"]) + 0.07 * (
                        1 - min(1.0, d["near"] / max(1.0, d["expected"]))
                    )
                    edges.append((quality, i, j, d))
                if not edges:
                    break
                touched = set()
                changed = []
                for _, i, j, d in sorted(edges, key=lambda r: (-r[0], r[1], r[2])):
                    if i in touched or j in touched or i not in trains_a or j not in trains_a:
                        continue
                    lag = d["lag"]
                    if len(trains_a[i]) < len(trains_a[j]):
                        i, j, lag = j, i, -lag
                    t_m = trains_a[j] - lag
                    t_m = t_m[(t_m >= 0) & (t_m < len(white))]
                    a_m = trains_a[i]
                    q_m = np.searchsorted(a_m, t_m)
                    delta = np.minimum(
                        np.abs(a_m[np.maximum(0, q_m - 1)] - t_m),
                        np.abs(a_m[np.minimum(len(a_m) - 1, q_m)] - t_m),
                    )
                    trains_a[i] = np.sort(np.r_[a_m, t_m[delta > 12]])
                    del trains_a[j]
                    profiles_a.pop(j, None)
                    noise_open_decisions.append(
                        dict(round=_turn, primary=lineage[i].copy(), donor=lineage[j].copy(), **d)
                    )
                    lineage[i] += lineage.pop(j)
                    touched.update((i, j))
                    changed.append(i)
                known = {p: d for p, d in known.items() if not (p[0] in touched or p[1] in touched)}
                if changed:
                    profiles_a.update(zip(changed, pool.map(_make_one, (trains_a[k] for k in changed))))

    secs["joins_a"] = perf_counter() - t

    # Materialize Pass A sorting & map cached profiles by unit_id for zero-rebuild downstream reuse!
    ordered_keys = sorted(trains_a)
    pass_a_dict = {ids_cur[k]: trains_a[k] for k in ordered_keys if len(trains_a[k])}
    profile_by_uid = {ids_cur[k]: profiles_a.get(k) for k in ordered_keys if len(trains_a[k])}
    still_unfit_ids = (
        {
            ids_cur[k]
            for k in ordered_keys
            if len(trains_a[k]) and all(ids_cur[anc] in unfitted_drift_ids for anc in lineage[k])
        }
        if unfitted_drift_ids
        else set()
    )
    if not pass_a_dict:
        return curated, dict(wall_seconds=perf_counter() - t0, seconds=secs, seed_units=len(sorting.unit_ids), units=0)
    after_a = si.NumpySorting.from_unit_dict(pass_a_dict, curated.get_sampling_frequency())
    for key in sorting.get_annotation_keys():
        after_a.annotate(**{key: sorting.get_annotation(key)})

    # 4. Post-Merge Noise-Unit Gate (drops noise shards in O(1) from profile_by_uid)
    prune_audit = dict(checked=len(after_a.unit_ids), dropped=0, dropped_spikes=0, seconds=0.0)
    pruned = after_a
    if prune_noise and len(after_a.unit_ids):
        if on_stage is not None:
            on_stage("Unified topology", "noise-unit gate", 0.65)
        t = perf_counter()
        pruned, prune_audit = prune_noise_units(
            white, recording, after_a, workers=workers, motion_estimates=m_list, z_min=prune_z
        )
        if still_unfit_ids and len(pruned.unit_ids):
            pruned, unfit_audit = prune_unfitted_wingless(
                white, recording, pruned, still_unfit_ids,
                workers=workers, motion_estimates=m_list, prune_z=prune_z,
            )
            prune_audit["unfitted_wingless"] = unfit_audit
            prune_audit["dropped"] = int(prune_audit["dropped"]) + int(unfit_audit["dropped"])
            prune_audit["dropped_spikes"] = int(prune_audit["dropped_spikes"]) + int(unfit_audit["dropped_spikes"])
        secs["prune"] = perf_counter() - t
        kept_set = set(pruned.unit_ids)
        profile_by_uid = {u: p for u, p in profile_by_uid.items() if u in kept_set}

    # 5. Drift-Aligned Refractory + Spatial-Modes Split (runs on clean, merged, noise-pruned units!)
    if on_stage is not None:
        on_stage("Unified topology", "refractory & spatial splits", 0.78)
    t = perf_counter()
    offers, refrac_window = fast_refractory_find(white, recording, pruned, workers=workers, spatial=True)
    after_refrac, refrac_decisions = refractory_split.apply(pruned, offers, "balanced")
    secs["refrac_split"] = perf_counter() - t

    # Incrementally rebuild profiles ONLY for the 0-2 parent/child units actually touched by Step 5!
    t_b = perf_counter()
    if on_stage is not None:
        on_stage("Unified topology", "fragment link (pass B)", 0.90)
    final_ids = list(after_refrac.unit_ids)
    adaptive_joins = 0
    result = after_refrac
    if len(final_ids) >= 2:
        touched_uids = {pruned.unit_ids[d["unit"]] for d in refrac_decisions}
        to_build = [u for u in final_ids if (u in touched_uids or u not in profile_by_uid)]
        train_list = [after_refrac.get_unit_spike_train(u) for u in final_ids]

        with threadpool_limits(1), ThreadPoolExecutor(workers) as pool:
            if to_build:
                built = list(pool.map(_make_one, (after_refrac.get_unit_spike_train(u) for u in to_build)))
                for u, p in zip(to_build, built):
                    profile_by_uid[u] = p
            prof_list = [profile_by_uid[u] for u in final_ids]
            window = fragment_pairs.refractory_window(train_list)
            scan_groups = list(
                pool.map(
                    partial(fast_fragments._scan_row, prof_list, groups, pitch, window),
                    range(len(train_list)),
                )
            )
            cand_edges = [e for grp in scan_groups for e in grp]
            ep_keys = sorted(
                {
                    key
                    for e in cand_edges
                    for r, s in e["epoch_pairs"]
                    for key in ((e["i"], r), (e["j"], s))
                }
            )
            ep_cache = {}
            missing_ep = []
            for idx_u, ep_k in ep_keys:
                p_u = prof_list[idx_u]
                if p_u is not None and ep_k in p_u["seen"]:
                    ep_cache[(idx_u, ep_k)] = (p_u["detail"]["epochs"][ep_k], p_u["detail"]["quality"][ep_k])
                else:
                    missing_ep.append((idx_u, ep_k))
            if missing_ep:
                computed_ep = list(pool.map(partial(epoch_fn, white, prof_list), missing_ep))
                for k_ep, v_ep in zip(missing_ep, computed_ep):
                    ep_cache[k_ep] = v_ep

        for e in cand_edges:
            samples = []
            for r, s in e.pop("epoch_pairs"):
                a_ep, qa = ep_cache[(e["i"], r)]
                b_ep, qb = ep_cache[(e["j"], s)]
                if a_ep is None or b_ep is None:
                    continue
                c_loc = old_link._similar(a_ep, b_ep, e["channels"], range(e["lag"] - 2, e["lag"] + 3))[0]
                samples.append(c_loc / max(0.32, np.sqrt(qa * qb)))
            e["local"] = float(np.median(samples)) if samples else e["norm"]
            e.pop("channels")
        result, applied_edges = fragment_pairs.join(after_refrac, cand_edges, "adaptive", len(white))
        adaptive_joins = len(applied_edges)
    secs["joins_b"] = perf_counter() - t_b
    secs["split"] = secs["grid_split"] + secs["refrac_split"]
    secs["joins"] = secs["joins_a"] + secs["joins_b"]

    for key in sorting.get_annotation_keys():
        if key not in result.get_annotation_keys():
            result.annotate(**{key: sorting.get_annotation(key)})

    audit = dict(
        wall_seconds=perf_counter() - t0,
        seconds=secs,
        split=dict(
            **grid_audit,
            refrac_splits=len(refrac_decisions),
            refractory_samples=int(refrac_window),
            refrac_seconds=secs["refrac_split"],
        ),
        coincidences=coinc_audit,
        joins=dict(
            noise_open_joins=len(noise_open_decisions),
            adaptive_joins=adaptive_joins,
            seconds=secs["joins"],
        ),
        prune=prune_audit,
        seed_units=len(sorting.unit_ids),
        units=len(result.unit_ids),
    )
    return result, audit


def link_new_residual_units(
    white: np.ndarray,
    recording,
    sorting,
    new_unit_ids,
    *,
    workers: int = 16,
    motion_estimates=None,
):
    """Targeted O(K_new) adaptive fragment check ONLY involving newly discovered residual units.

    Builds drift-warped profiles ONLY for the 1-5 new residual units and their nearby spatial
    neighbors (typically 5-15 units total, <0.05s), never re-scanning existing x existing pairs.
    """
    t0 = perf_counter()
    new_set = set(new_unit_ids)
    ids = list(sorting.unit_ids)
    if not new_set or len(ids) < 2:
        return sorting, dict(adaptive_joins=0, checked_units=0, seconds=0.0)

    new_idx = {i for i, u in enumerate(ids) if u in new_set}
    if not new_idx:
        return sorting, dict(adaptive_joins=0, checked_units=0, seconds=0.0)

    coords = np.asarray(recording.get_channel_locations(), dtype=np.float64)
    dist = cdist(coords, coords)
    np.fill_diagonal(dist, np.inf)
    pitch = float(np.median(dist.min(axis=1)))
    groups = core.parallel.voltage.spatial_groups(recording)
    trains = [sorting.get_unit_spike_train(u) for u in ids]
    n_samples = len(white)

    # Fast peak-channel lookup (<5 ms) to restrict profile builds strictly to spatial neighbors of new units
    c_off = np.arange(-8, 13, dtype=np.int64)
    peak_ch = np.full(len(ids), -1, dtype=np.int32)
    for i, tr in enumerate(trains):
        v = tr[(tr >= 16) & (tr < n_samples - 20)]
        if len(v) < 10:
            continue
        samp = v[np.linspace(0, len(v) - 1, min(32, len(v)), dtype=int)]
        sn = np.asarray(white[samp[:, None] + c_off[None, :]], dtype=np.float32)
        med = np.median(sn, axis=0)
        peak_ch[i] = int(np.argmax((med * med).sum(axis=0)))

    rad = max(90.0, 4.5 * pitch)
    new_peaks = [peak_ch[i] for i in new_idx if peak_ch[i] >= 0]
    if not new_peaks:
        return sorting, dict(adaptive_joins=0, checked_units=0, seconds=perf_counter() - t0)
    subset = sorted(
        i for i in range(len(ids))
        if i in new_idx or (
            peak_ch[i] >= 0
            and any(groups[peak_ch[i]] == groups[p] and (peak_ch[i] == p or dist[peak_ch[i], p] <= rad) for p in new_peaks)
        )
    )
    if len(subset) < 2:
        return sorting, dict(adaptive_joins=0, checked_units=len(subset), seconds=perf_counter() - t0)

    m_list = motion_estimates if motion_estimates is not None else current_motion()
    has_motion = bool(m_list) and any(item.get("active", False) for item in m_list)
    prof_fn, epoch_fn = _build_motion_frag_fns(recording, m_list) if has_motion else (_FAST_FRAG_PROFILE, _FAST_FRAG_EPOCH)

    prof_list = [None] * len(ids)
    with threadpool_limits(1), ThreadPoolExecutor(min(workers, len(subset))) as pool:
        built = list(pool.map(lambda tr: prof_fn(white, coords, tr), (trains[i] for i in subset)))
        for i, p in zip(subset, built):
            prof_list[i] = p
        window = fragment_pairs.refractory_window(trains)
        scan_groups = list(
            pool.map(partial(fast_fragments._scan_row, prof_list, groups, pitch, window), subset)
        )
        cand_edges = [e for grp in scan_groups for e in grp if (e["i"] in new_idx or e["j"] in new_idx)]
        if not cand_edges:
            return sorting, dict(adaptive_joins=0, checked_units=len(subset), seconds=perf_counter() - t0)
        ep_keys = sorted(
            {
                key
                for e in cand_edges
                for r, s in e["epoch_pairs"]
                for key in ((e["i"], r), (e["j"], s))
            }
        )
        ep_cache = dict(zip(ep_keys, pool.map(partial(epoch_fn, white, prof_list), ep_keys))) if ep_keys else {}

    for e in cand_edges:
        samples = []
        for r, s in e.pop("epoch_pairs"):
            a_ep, qa = ep_cache[(e["i"], r)]
            b_ep, qb = ep_cache[(e["j"], s)]
            if a_ep is None or b_ep is None:
                continue
            c_loc = old_link._similar(a_ep, b_ep, e["channels"], range(e["lag"] - 2, e["lag"] + 3))[0]
            samples.append(c_loc / max(0.32, np.sqrt(qa * qb)))
        e["local"] = float(np.median(samples)) if samples else e["norm"]
        e.pop("channels")
    out, applied_edges = fragment_pairs.join(sorting, cand_edges, "adaptive", len(white))
    for key in sorting.get_annotation_keys():
        if key not in out.get_annotation_keys():
            out.annotate(**{key: sorting.get_annotation(key)})
    return out, dict(adaptive_joins=len(applied_edges), checked_units=len(subset), seconds=perf_counter() - t0)
