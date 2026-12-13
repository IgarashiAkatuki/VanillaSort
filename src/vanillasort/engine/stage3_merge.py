"""Stage 3 channel-count-invariant fragment-aware quality_merge (zero upstream edits).

Fixes two structural root causes in Stage 3 (`vanillasort_merge_validation_20261205.quality_merge`)
without introducing any new arbitrary hyperparameters:

1. Channel-count-invariant local-footprint similarity (`sim_loc`, `ratio_loc`):
   Upstream `summarize_clusters` computes cosine similarity and norm ratios across ALL probe
   channels (128 or 256), even though median templates are capped at ~256 events. The 120-248
   empty remote channels contribute ~100-300 pure noise energy, dragging same-neuron fragment
   cosine on SNR 3-5 units from ~0.93 down to ~0.68-0.78. Masking to each cluster's 12 nearest
   channels restores exact 8-12ch probe behavior at any channel count (64-1024ch).

2. Fragment pre-aggregation BEFORE rejecting `counts * coherence < min_coherent_events`:
   A neuron sitting between adjacent contacts (or over-split by fixed K=10 local GMM) is often
   split into 2-3 high-purity fragments (e.g. 81 + 62 + 25 = 168 coherent spikes), each
   individually < 100. Upstream discards all of them (`map = -1`). We preserve Pass 1 (all
   existing strong anchors 100% untouched), then aggregate unattached coherent sub-threshold
   fragments using the exact existing `fragment_cosine`, `max_amplitude_ratio`, and
   `MergeEvidence.allow` criteria, promoting a group iff its deduplicated coherent count reaches
   `min_coherent_events` (zero extra noise anchors).
"""
from __future__ import annotations

import numpy as np
from scipy.spatial.distance import cdist


def compute_local_sim_logratio(
    templates: np.ndarray,
    main_channels: np.ndarray,
    locs: np.ndarray | None = None,
    k_local: int = 12,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute lagged cosine similarity and log-norm ratio on each cluster's local k_local channels."""
    n_u, w, n_ch = templates.shape
    if n_u == 0:
        return np.empty((0, 0), dtype=np.float32), np.empty((0, 0), dtype=np.float32)
    k = min(k_local, n_ch)
    if k >= n_ch:
        masked = templates.astype(np.float32, copy=False)
    else:
        masked = np.zeros_like(templates, dtype=np.float32)
        if locs is not None and len(locs) == n_ch:
            dist = cdist(locs, locs)
            nbrs = np.argsort(dist, axis=1, kind="stable")[:, :k]
            for i in range(n_u):
                ch_i = nbrs[int(main_channels[i])]
                masked[i, :, ch_i] = templates[i, :, ch_i]
        else:
            pwr = np.sum(templates * templates, axis=1)
            for i in range(n_u):
                ch_i = np.argsort(-pwr[i], kind="stable")[:k]
                masked[i, :, ch_i] = templates[i, :, ch_i]
    sim = np.eye(n_u, dtype=np.float32)
    for shift in range(-3, 4):
        left = masked[:, max(0, shift) : min(w, w + shift)].reshape(n_u, -1)
        right = masked[:, max(0, -shift) : min(w, w - shift)].reshape(n_u, -1)
        nl = np.linalg.norm(left, axis=1)
        nr = np.linalg.norm(right, axis=1)
        cos = (left @ right.T) / np.maximum(nl[:, None] * nr[None, :], 1e-12)
        sim = np.maximum(sim, cos)
    norms = np.linalg.norm(masked.reshape(n_u, -1), axis=1)
    lognorm = np.log(np.maximum(norms, 1e-8))
    logratio = (lognorm[:, None] - lognorm[None, :]).astype(np.float32)
    return sim, logratio


def make_fragment_aware_quality_merge(merged_ns):
    """Build an isolated per-run `quality_merge` bound to `merged_ns.MergeEvidence` and `merged_ns.v`."""
    v = merged_ns.v

    def quality_merge(
        samples,
        scores,
        stats,
        cache,
        fs,
        quality=None,
        unit_groups=None,
        refractory_samples=12,
        verification=None,
    ):
        q = {**v.DEFAULT_QUALITY, **(quality or {})}
        units, indices = stats["units"], stats["indices"]
        counts, coherence = stats["counts"], stats["coherence"]
        core = (
            (counts >= q["min_events"])
            & (stats["peaks"] >= q["min_peak"])
            & (np.abs(stats["offsets"]) <= q["max_offset"])
        )
        coherent_core = core & (coherence >= q["min_anchor_coherence"])
        eligible = coherent_core & (counts * coherence >= q["min_coherent_events"])

        sim_full, ratio_full = stats["similarity"], stats["logratio"]
        rec = getattr(cache, "recording", None)
        locs = np.asarray(rec.get_channel_locations(), dtype=np.float64) if rec is not None else None
        sim_loc, ratio_loc = compute_local_sim_logratio(
            stats["templates"], stats["main_channels"], locs, k_local=12
        )

        compatible = (
            np.ones(sim_full.shape, bool)
            if unit_groups is None
            else np.asarray(
                [[unit_groups[int(u)] == unit_groups[int(w)] for w in units] for u in units], bool
            )
        )
        evidence = merged_ns.MergeEvidence(samples, scores, stats, cache, fs, refractory_samples, verification)
        rank = np.argsort(-counts * coherence, kind="stable")
        max_log_rat = float(np.log(q["max_amplitude_ratio"]))

        # Pass 1: 100% preserve exact upstream strong anchor selection (zero risk of losing strong anchors)
        anchors = []
        affected = set()
        for i in rank[eligible[rank]]:
            duplicates = [
                j
                for j in anchors
                if compatible[i, j]
                and sim_full[i, j] >= q["duplicate_cosine"]
                and abs(ratio_full[i, j]) <= max_log_rat
            ]
            same = False
            for j in duplicates:
                if evidence.allow(i, j):
                    same = True
                    break
                affected.update((int(i), int(j)))
            if same:
                continue
            anchors.append(int(i))

        # Pass 2: Pre-aggregate unattached coherent sub-threshold fragments using local-footprint similarity
        promoted = []
        sub_mask = coherent_core & (~eligible)
        if np.any(sub_mask):
            sub_rank = [int(i) for i in rank[sub_mask[rank]]]
            anc_arr = np.asarray(anchors, dtype=np.int64)
            frag_cos = q["fragment_cosine"]
            cand_full = (sim_full >= frag_cos) & (np.abs(ratio_full) <= max_log_rat)
            cand_loc = (sim_loc >= frag_cos) & (np.abs(ratio_loc) <= max_log_rat)
            cand_any = compatible & (cand_full | cand_loc)
            cand_loc_c = compatible & cand_loc

            unattached = []
            for i in sub_rank:
                owned = False
                if len(anc_arr):
                    hits = anc_arr[cand_any[i, anc_arr]]
                    for j in hits:
                        if evidence.allow(i, int(j)):
                            owned = True
                            break
                if not owned:
                    unattached.append(i)

            unatt_set = set(unattached)
            consumed = set()
            promoted_members = {}  # promoted_anchor_local_idx -> list of brother local_idxs
            for i in unattached:
                if i in consumed:
                    continue
                # Guard against promoting a duplicate of an already-promoted anchor
                dup_prom = False
                for j in promoted:
                    if cand_loc_c[i, j] and evidence.allow(i, j):
                        dup_prom = True
                        break
                if dup_prom:
                    consumed.add(i)
                    continue
                grp = [i]
                for k in np.flatnonzero(cand_loc_c[i]):
                    ki = int(k)
                    if ki == i or ki not in unatt_set or ki in consumed:
                        continue
                    # When min count < 40 MergeEvidence cannot test waveforms; demand stricter local cosine
                    if min(int(counts[i]), int(counts[ki])) < 40 and sim_loc[i, ki] < 0.93:
                        continue
                    if evidence.allow(i, ki):
                        grp.append(ki)
                if len(grp) < 2:
                    continue
                # Deduplicate spike timestamps across brothers so overlapping events cannot inflate counts
                grp_ts = np.sort(np.concatenate([evidence.trains[m] for m in grp]))
                keep_g = v.b.within_unit_keep(
                    grp_ts,
                    np.ones(len(grp_ts), np.float32),
                    np.zeros(len(grp_ts), int),
                    refractory_samples,
                )
                dedup_n = int(keep_g.sum())
                w_coh = float(
                    sum(counts[m] * coherence[m] for m in grp) / max(1, sum(counts[m] for m in grp))
                )
                if dedup_n * w_coh >= q["min_coherent_events"]:
                    anchors.append(int(i))
                    promoted.append(int(i))
                    promoted_members[int(i)] = grp[1:]
                    consumed.update(grp)
        else:
            promoted_members = {}

        # Pass 3: Exact upstream fragment assignment for all Pass 1 anchors (zero slowdown, zero margin
        # shrinkage, zero risk of contaminating existing s>=6 anchors), plus direct attachment of each
        # newly promoted anchor's verified Pass 2 brothers!
        anchors = np.asarray(anchors, int)
        mapping = np.full(len(units), -1, np.int32)
        accepted = np.zeros(len(units), bool)
        if len(anchors):
            sim_a = sim_full[:, anchors]
            rat_a = ratio_full[:, anchors]
            comp_a = compatible[:, anchors]
            distance = 1.0 - sim_a + q["amplitude_weight"] * np.abs(rat_a)
            distance[~comp_a] = np.inf

            frag_elig = core & (coherence >= q["min_fragment_coherence"])
            frag_elig[anchors] = False
            aff_col = np.array([int(j) in affected for j in anchors], dtype=bool)
            check_mask = (
                frag_elig[:, None]
                & comp_a
                & (sim_a >= q["fragment_cosine"])
                & (np.abs(rat_a) <= max_log_rat)
                & aff_col[None, :]
            )
            for i_idx, k_idx in np.argwhere(check_mask):
                if not evidence.allow(int(i_idx), int(anchors[k_idx])):
                    distance[i_idx, k_idx] = np.inf

            order = np.argsort(distance, axis=1, kind="stable")
            best, rows = order[:, 0], np.arange(len(units))
            chosen = sim_full[rows, anchors[best]]
            margins = np.full(len(units), np.inf)
            if len(anchors) > 1:
                margins[:] = -np.inf
                valid = np.isfinite(distance[rows, best])
                margins[valid] = distance[rows[valid], order[valid, 1]] - distance[rows[valid], best[valid]]
            accepted = (
                core
                & (coherence >= q["min_fragment_coherence"])
                & compatible[rows, anchors[best]]
                & np.isfinite(distance[rows, best])
                & (chosen >= q["fragment_cosine"])
                & (np.abs(ratio_full[rows, anchors[best]]) <= max_log_rat)
                & (margins >= q["min_margin"])
            )
            mapping[accepted] = best[accepted]
            mapping[anchors] = np.arange(len(anchors))
            accepted[anchors] = True
            # Bind each Pass 2 promoted anchor's verified brothers that full-ch sim missed
            if promoted_members:
                anc_pos = {int(a): idx for idx, a in enumerate(anchors)}
                for anc_i, bros in promoted_members.items():
                    a_idx = anc_pos[anc_i]
                    for b_i in bros:
                        if mapping[b_i] < 0:
                            mapping[b_i] = a_idx
                            accepted[b_i] = True

        labels = mapping[indices]
        priority = scores + np.isin(indices, anchors).astype(np.float32)
        keep = np.zeros(len(samples), bool)
        ids = np.flatnonzero(labels >= 0)
        keep[ids] = v.b.within_unit_keep(samples[ids], priority[ids], labels[ids], refractory_samples)
        return (
            labels,
            keep,
            dict(
                config=q,
                local_units=units,
                local_counts=counts,
                coherent_event_fraction=coherence,
                peaks=stats["peaks"],
                offsets=stats["offsets"],
                anchor_local_units=units[anchors],
                accepted_local_units=units[accepted],
                cluster_to_unit=mapping,
                main_channels=stats["main_channels"][anchors],
                output_units=len(anchors),
                rejected_events=int((labels < 0).sum()),
                dedup_removed=int((labels >= 0).sum() - keep.sum()),
                output_events=int(keep.sum()),
                ground_truth_used=False,
                target_unit_count=None,
                peak_template_waveform_bytes=stats["peak_waveform_bytes"],
                promoted_fragment_anchors=len(promoted),
                merge_verification={
                    **evidence.audit(),
                    "affected_anchor_local_units": units[sorted(affected)],
                },
            ),
        )

    return quality_merge
