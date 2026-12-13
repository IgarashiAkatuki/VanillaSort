"""Reconcile subtrains with reproducible, narrow spike-time coincidence."""

import numpy as np
import spikeinterface as si
from spikeinterface.comparison.comparisontools import make_match_count_matrix


def _distance(times, reference):
    p = np.searchsorted(reference, times)
    left = reference[np.maximum(0, p - 1)] - times
    right = reference[np.minimum(len(reference) - 1, p)] - times
    return np.where(abs(left) <= abs(right), left, right)


def _template(white, times):
    t = times[(times >= 22) & (times < len(white) - 32)]
    if len(t) < 24:
        return None
    t = t[np.linspace(0, len(t) - 1, min(len(t), 160), dtype=int)]
    waves = white[t[:, None] + np.arange(-16, 25)[None, :]]
    return np.median(waves, axis=0)


def _cos(a, b):
    if a is None or b is None:
        return None
    energy = (a * a).sum(axis=0) + (b * b).sum(axis=0)
    ch = np.argsort(-energy)[: min(16, a.shape[1])]
    a, b = a[:, ch], b[:, ch]
    return max(
        float(
            np.sum(
                a[max(0, lag) : min(len(a), len(a) + lag)]
                * b[max(0, -lag) : min(len(b), len(b) - lag)]
            )
        )
        / max(1e-8, float(np.linalg.norm(a) * np.linalg.norm(b)))
        for lag in (-4, -3, -2, -1, 0, 1, 2, 3, 4)
    )


def reconcile(white, sorting, policy="assign"):
    ids = sorting.unit_ids
    if len(ids) < 2:
        return sorting, []
    trains = [sorting.get_unit_spike_train(u) for u in ids]
    hits = make_match_count_matrix(sorting, sorting, 12).to_numpy()
    sizes = np.array(list(map(len, trains)))
    fraction = hits / np.maximum(np.minimum(sizes[:, None], sizes[None, :]), 1)
    ii, jj = np.nonzero(np.triu((fraction >= 0.45) & (hits >= 37), k=1))
    pairs = sorted(zip(ii, jj), key=lambda p: (-fraction[p], -hits[p], *p))
    decisions = []
    for i, j in pairs:
        if len(trains[i]) < len(trains[j]):
            i, j = j, i
        big, small = trains[i], trains[j]
        if min(len(big), len(small)) < 45:
            continue
        ds = _distance(small, big)
        loose = abs(ds) <= 12
        if loose.sum() < 36:
            continue
        lag = int(np.rint(np.median(ds[loose])))
        narrow = abs(ds - lag) <= 5
        folds = (small // 30000) % 2
        if min((folds == 0).sum(), (folds == 1).sum()) < 15:
            continue
        frac = min(narrow[folds == f].mean() for f in (0, 1))
        jitter = float(np.median(abs(ds[loose] - lag)))
        if frac < 0.50 or jitter > 3:
            continue
        small_shift = small + lag
        repeated = abs(_distance(small_shift, big)) <= 8
        shared = abs(_distance(big, small_shift)) <= 8
        same = _template(white, small_shift[repeated])
        a = _template(white, big[~shared])
        b = _template(white, small_shift[~repeated])
        sa = _cos(same, a)
        sb = _cos(same, b)
        before = len(big) + len(small)
        action = "trim_small"
        if (
            policy == "assign"
            and sa is not None
            and sa < 0.88
            and (sb is None or sb > sa + 0.035)
        ):
            # The shared waveform belongs to a distinct mode inside the larger train.
            trains[i] = big[~shared]
            action = "give_shared_to_small"
        elif (
            policy != "trim"
            and ((sa is None and frac > 0.80) or (sa is not None and sa > 0.88))
            and (sb is None or sb > 0.80)
        ):
            addition = small_shift[abs(_distance(small_shift, big)) > 24]
            addition = addition[(addition >= 0) & (addition < len(white))]
            trains[i] = np.sort(np.r_[big, addition])
            trains[j] = np.empty(0, np.int64)
            action = "unite"
        else:
            if sa is not None and sa < 0.73 and frac < 0.70:
                continue
            trains[j] = small[~repeated]
        decisions.append(
            dict(
                primary=int(i),
                secondary=int(j),
                fraction=float(frac),
                lag=lag,
                jitter=jitter,
                shared_to_primary_cos=sa,
                shared_to_secondary_cos=sb,
                action=action,
                removed=before - len(trains[i]) - len(trains[j]),
            )
        )
    if not decisions:
        return sorting, decisions
    keep = np.array([i for i, t in enumerate(trains) if len(t)], np.int64)
    result = si.NumpySorting.from_unit_dict(
        {ids[i]: trains[i] for i in keep}, sorting.sampling_frequency
    )
    sorting.select_units(ids[keep]).copy_metadata(result)
    return result, decisions
