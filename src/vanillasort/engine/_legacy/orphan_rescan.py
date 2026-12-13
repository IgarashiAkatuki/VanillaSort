"""Extend isolated donor seeds with templates fitted on alternate seconds of residual signal."""

from contextlib import nullcontext

import numpy as np
import spikeinterface as si
from vanillasort.engine._legacy.dense_votes import _offset, _spaced, _evidence, V
from vanillasort.engine._legacy.orphan_views import _narrow_fields, residual_voltage
from vanillasort.engine._legacy.residual import scan


def _seeds(rows, view):
    eligible = []
    for t, d in rows:
        if view != "both" and d["view"] != view:
            continue
        if (
            d["fdr"] > 0.08
            or d["isi"] > 0.65
            or not -8 <= d["trough"] <= 3
            or d["span"] < 0.48
            or d["secondary"] < 0.22
        ):
            continue
        stable = (
            d["repeat"] >= 0.86
            and d["free"] >= 0.48
            and d["rate"] >= 0.38
            and d["z"] >= 4
            and d["seen"] < 0.44
        )
        isolated = (
            d["repeat"] >= 0.84
            and d["free"] >= 0.78
            and d["rate"] >= 0.24
            and d["z"] >= 3.3
            and d["seen"] < 0.19
        )
        if stable or isolated:
            eligible.append((t, d))
    result = []
    for t, d in sorted(
        eligible, key=lambda a: -(a[1]["repeat"] * a[1]["rate"] * min(a[1]["z"], 9))
    ):
        if any(
            (abs(_offset(t, a)) <= 12).sum() > 0.33 * min(len(t), len(a))
            for a, _ in result
        ):
            continue
        result.append((t, d))
    return result


def rescan(white, rec, base, rows, folder, view="lower", workers=4, *, residual=None):
    seeds = _seeds(rows, view)
    if not seeds:
        return {}, []
    old = [base.get_unit_spike_train(u) for u in base.unit_ids]
    result = []
    meta = []
    context = (
        nullcontext(residual)
        if residual is not None
        else residual_voltage(white, rec, base, folder, workers)
    )
    with context as r:
        profiles = []
        coords = rec.get_channel_locations()
        groups = V.spatial_groups(rec)
        for t, d in seeds:
            main = d["main"]
            local = np.flatnonzero(groups == groups[main])
            ch = local[
                np.argsort(((coords[local] - coords[main]) ** 2).sum(axis=1))[:16]
            ]
            bank = []
            for fold in (0, 1):
                ticks = t[(t // 30000) % 2 == fold]
                if len(ticks) < 16:
                    break
                ticks = ticks[
                    np.linspace(0, len(ticks) - 1, min(175, len(ticks)), dtype=int)
                ]
                bank.append(V.local_template(r, ticks, ch)[0])
            if len(bank) == 2 and V.cosine(*bank) >= 0.77:
                profiles.append(dict(ch=ch, halves=bank, seed=t, meta=d))
        for profile, (ticks, peak, neg) in zip(
            profiles, scan(r, profiles, workers=min(3, workers))
        ):
            seed = profile["seed"]
            d = profile["meta"]
            ch = profile["ch"]
            reliable, lock = _narrow_fields(ticks, old, len(r))
            z = np.zeros(len(ticks))
            a = z.copy()
            s = z.copy()
            for fold in (0, 1):
                part = (ticks // 30000) % 2 == fold
                if part.any():
                    z[part], a[part], s[part] = _evidence(
                        r, ticks[part], profile["halves"][1 - fold], ch
                    )
            confirmed = abs(_offset(ticks, seed)) <= 10
            arms = {}
            for name, floor, shape in (
                ("wide", 4.45, 0.54),
                ("balanced", 4.85, 0.59),
                ("strict", 5.35, 0.64),
            ):
                supported = (a >= 0.46) & (a <= 1.75) & (s >= shape)
                new = (
                    (peak >= floor)
                    & supported
                    & (reliable | ((peak >= floor + 1.6) & (s >= 0.77)))
                )
                # Preserve well-supported donor times and suppress duplicate local maxima.
                new &= ~confirmed
                extra = _spaced(ticks[new], peak[new])
                extra = extra[abs(_offset(extra, seed)) > 24]
                if (1 + (neg >= floor).sum()) / max(
                    1, new.sum() + confirmed.sum()
                ) > 0.20:
                    extra = np.empty(0, np.int64)
                arms[name] = np.sort(np.r_[seed, extra])
            result.append(arms)
            meta.append(
                dict(
                    d,
                    scan_peaks=len(ticks),
                    scan_lock=lock,
                    seed_count=len(seed),
                    scan_count={k: len(v) for k, v in arms.items()},
                )
            )
    return {
        name: [a[name] for a in result] for name in ("wide", "balanced", "strict")
    }, meta


def materialize(base, trains):
    if not trains:
        return base
    result = {u: base.get_unit_spike_train(u) for u in base.unit_ids}
    for i, t in enumerate(trains):
        if np.issubdtype(base.unit_ids.dtype, np.integer):
            key = max(result) + 1
        else:
            key = f"residual_{i}"
            while key in result:
                key += "_"
        result[key] = t
    out = si.NumpySorting.from_unit_dict(result, base.sampling_frequency)
    for key in base.get_annotation_keys():
        out.annotate(**{key: base.get_annotation(key)})
    return out
