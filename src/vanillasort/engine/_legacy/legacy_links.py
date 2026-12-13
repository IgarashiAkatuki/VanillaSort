"""Recording-scoped acceleration of the primary sorter's existing noise_open fragment joins."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
import numpy as np
import spikeinterface as si
from scipy.spatial.distance import cdist
from vanillasort.engine._legacy import fragment_link as old
from vanillasort.engine._legacy.voltage_post import V
from vanillasort.engine._legacy.fast_fragments import _profile, _epoch


def _make(white, coords, t):
    p = _profile(white, coords, t)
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


def _selected_epochs(left, right):
    both = sorted(left.keys() & right.keys())
    if both:
        ix = np.linspace(0, len(both) - 1, min(len(both), 7), dtype=int)
        return [(both[k], both[k]) for k in ix]
    return [(i, j) for _, i, j in sorted((abs(i - j), i, j) for i in left for j in right)[:3]]


def _coarse_row(profiles, trains, pitch, groups, known, keys, policy, index):
    i = keys[index]
    a = profiles[i]
    possible = []
    checked = []
    if a is None:
        return checked, possible
    for j in keys[index + 1 :]:
        if (i, j) in known:
            continue
        b = profiles[j]
        if b is None or groups[a["main"]] != groups[b["main"]]:
            continue
        if np.linalg.norm(a["loc"] - b["loc"]) > max(45, 2.4 * pitch):
            continue
        d = old.stats(trains[i], trains[j], a["coarse"], b["coarse"], pitch)
        checked.append((i, j))
        if d is None:
            continue
        # All other gates are computed exactly. Both local comparisons in
        # noise_open are lower bounds, so this rules out only impossible edges.
        upper = {**d, "local": float("inf"), "local_corrected": float("inf")}
        if old._pass(upper, policy):
            possible.append((i, j))
    return checked, possible


def _detail(profiles, trains, pitch, policy, pair):
    i, j = pair
    d = old.stats(trains[i], trains[j], profiles[i]["detail"], profiles[j]["detail"], pitch)
    return d if old._pass(d, policy) else None


def link(white, rec, base, policy="noise_open", *, workers=4):
    if policy != "noise_open":
        return old.link(white, rec, base, policy)
    ids = base.unit_ids
    if len(ids) < 2:
        return base, []
    coords = rec.get_channel_locations()
    dist = cdist(coords, coords)
    np.fill_diagonal(dist, np.inf)
    pitch = float(np.median(dist.min(axis=1)))
    groups = V.spatial_groups(rec)
    trains = {k: base.get_unit_spike_train(uid) for k, uid in enumerate(ids)}
    lineage = {k: [k] for k in trains}
    decisions = []
    known = {}
    with ThreadPoolExecutor(workers) as pool:
        make = partial(_make, white, coords)
        profiles = dict(zip(trains, pool.map(make, trains.values())))
        for turn in range(4):
            keys = list(trains)
            rows = pool.map(
                partial(_coarse_row, profiles, trains, pitch, groups, known, keys, policy),
                range(len(keys)),
            )
            pending = []
            # Finish parallel readers before updating their shared lookup.
            rows = list(rows)
            for checked, possible in rows:
                known.update(dict.fromkeys(checked))
                pending.extend(possible)
            needed = set()
            for i, j in pending:
                for a, b in _selected_epochs(profiles[i]["epochs"], profiles[j]["epochs"]):
                    if a not in profiles[i]["seen"]:
                        needed.add((i, a))
                    if b not in profiles[j]["seen"]:
                        needed.add((j, b))
            needed = sorted(needed)
            for (i, k), (h, quality) in zip(
                needed, pool.map(partial(_epoch, white, profiles), needed)
            ):
                p = profiles[i]
                p["detail"]["epochs"][k] = h
                p["detail"]["quality"][k] = quality
                p["seen"].add(k)
            known.update(
                zip(pending, pool.map(partial(_detail, profiles, trains, pitch, policy), pending))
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
                if i in touched or j in touched:
                    continue
                lag = d["lag"]
                if len(trains[i]) < len(trains[j]):
                    i, j, lag = j, i, -lag
                t = trains[j] - lag
                t = t[(t >= 0) & (t < len(white))]
                a = trains[i]
                q = np.searchsorted(a, t)
                delta = np.minimum(
                    abs(a[np.maximum(0, q - 1)] - t), abs(a[np.minimum(len(a) - 1, q)] - t)
                )
                trains[i] = np.sort(np.r_[a, t[delta > 12]])
                del trains[j]
                decisions.append(
                    dict(round=turn, primary=lineage[i].copy(), donor=lineage[j].copy(), **d)
                )
                lineage[i] += lineage.pop(j)
                touched.update((i, j))
                changed.append(i)
            known = {p: d for p, d in known.items() if not (p[0] in touched or p[1] in touched)}
            if turn < 3:
                profiles.update(zip(changed, pool.map(make, (trains[i] for i in changed))))
    if not decisions:
        return base, decisions
    keep = np.fromiter(trains, dtype=int)
    out = si.NumpySorting.from_unit_dict(
        {ids[i]: t for i, t in trains.items()}, base.sampling_frequency
    )
    base.select_units(ids[keep]).copy_metadata(out)
    return out, decisions
