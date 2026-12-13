"""Verify additional events proposed by two detector thresholds on unused residual voltage."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import spikeinterface as si
from scipy.spatial.distance import cdist
from spikeinterface.comparison.comparisontools import make_match_count_matrix
from vanillasort.engine._legacy import vanillasort_pipeline as core

V = core.parallel.voltage


def _offset(t, ref):
    p = np.searchsorted(ref, t)
    if not len(ref):
        return np.full(len(t), 2**30, dtype=np.int64)
    left = ref[np.maximum(p - 1, 0)] - t
    right = ref[np.minimum(p, len(ref) - 1)] - t
    return np.where(abs(left) <= abs(right), left, right)


def _lag(t, ref):
    d = _offset(t, ref)
    use = d[abs(d) <= 12]
    return int(np.rint(np.median(use))) if len(use) else 0


def _association(a, b):
    hits = make_match_count_matrix(a, b, 12).to_numpy()
    na = a.count_num_spikes_per_unit(outputs="array")
    nb = b.count_num_spikes_per_unit(outputs="array")
    return hits, 2 * hits / np.maximum(1, na[:, None] + nb)


def _spaced(t, score):
    if not len(t):
        return t
    keep = core.parallel.mixed.fast.b.within_unit_keep(
        t, score, np.zeros(len(t), np.int32), 24
    )
    return np.sort(t[keep])


def _evidence(residual, t, h, ch):
    power = float((h * h).sum())
    if not len(t) or power < 1e-4:
        return tuple(np.zeros(len(t), dtype=float) for _ in range(3))
    times = np.linspace(65, len(residual) - 65, 1250, dtype=int)
    offsets = np.arange(-V.LEFT, V.RIGHT)
    null = residual[times[:, None, None] + offsets[None, :, None], ch]
    sigma = max(float(V.mad(np.einsum("ntc,tc->n", null, h))), 0.01)
    dots = []
    morph = []
    keep = np.argsort(-(h * h).sum(axis=0))[:6]
    h6 = h[:, keep]
    p6 = max(float((h6 * h6).sum()), 1e-6)
    for lo in range(0, len(t), 384):
        x = residual[t[lo : lo + 384, None, None] + offsets[None, :, None], ch]
        dot = np.einsum("ntc,tc->n", x, h)
        sub = x[:, :, keep]
        denom = np.sqrt(
            p6 * np.maximum((sub * sub).sum(axis=(1, 2)) - 0.85 * h6.size, 0.2 * p6)
        )
        dots.append(dot)
        morph.append(np.einsum("ntc,tc->n", sub, h6) / np.maximum(0.001, denom))
    dot = np.concatenate(dots)
    return dot / sigma, dot / power, np.concatenate(morph)


def _crossfit(residual, t, anchors, coords, groups, existing=None):
    if existing is None:
        sample = anchors[
            np.linspace(0, len(anchors) - 1, min(100, len(anchors)), dtype=int)
        ]
        wave = np.median(
            residual[sample[:, None] + np.arange(-12, 23)[None, :]], axis=0
        )
        main = (wave * wave).sum(axis=0).argmax()
        group = np.flatnonzero(groups == groups[main])
        ch = group[np.argsort(((coords[group] - coords[main]) ** 2).sum(axis=1))[:16]]
        bank = []
        for fold in (0, 1):
            part = anchors[(anchors // 30000) % 2 == fold]
            if len(part) < 20:
                return None
            part = part[np.linspace(0, len(part) - 1, min(160, len(part)), dtype=int)]
            h, _ = V.local_template(residual, part, ch)
            bank.append(h)
        repeat = V.cosine(*bank)
    else:
        ch, h, repeat = existing
        bank = [h, h]
    if repeat < 0.72:
        return None
    z = np.zeros(len(t))
    amp = z.copy()
    shape = z.copy()
    for fold in (0, 1):
        select = (t // 30000) % 2 == fold
        if select.any():
            z[select], amp[select], shape[select] = _evidence(
                residual, t[select], bank[1 - fold], ch
            )
    return z, amp, shape, float(repeat)


def augment(white, rec, base, first, second, folder, policy="balanced", workers=4):
    if min(len(s.unit_ids) for s in (base, first, second)) == 0:
        return base, []
    quiet = policy == "precision"
    hits, ab = _association(first, second)
    _, ap = _association(first, base)
    _, bp = _association(second, base)
    coords = rec.get_channel_locations()
    groups = V.spatial_groups(rec)
    trains = {u: base.get_unit_spike_train(u) for u in base.unit_ids}
    old = list(trains.values())
    logs = []
    with ThreadPoolExecutor(workers) as pool:
        grid = core.parallel._voltage_grid(white, rec, base, pool, workers)
    with TemporaryDirectory(dir=folder) as temp:
        path = Path(temp) / "residual.npy"
        V.catalog(white, rec, base, model=grid, residual_path=path, only_subtract=True)
        residual = np.load(path, mmap_mode="r")
        try:
            for i, j in enumerate(ab.argmax(axis=1)):
                if (
                    ab[:, j].argmax() != i
                    or ab[i, j] < (0.48 if quiet else 0.39)
                    or hits[i, j] < 44
                ):
                    continue
                x = first.get_unit_spike_train(first.unit_ids[i])
                y = second.get_unit_spike_train(second.unit_ids[j])
                y = y + _lag(y, x)
                x = x[(x >= 48) & (x < len(white) - 48)]
                y = y[(y >= 48) & (y < len(white) - 48)]
                if min(len(x), len(y)) < 36:
                    continue
                dx = _offset(x, y)
                matched = x[abs(dx) <= 10] + np.rint(dx[abs(dx) <= 10] * 0.5).astype(
                    int
                )
                matched = _spaced(matched, np.ones(len(matched), np.float32))
                if len(matched) < 40:
                    continue
                p = int(ap[i].argmax())
                q = int(bp[j].argmax())
                existing = (
                    p == q
                    and min(ap[i, p], bp[j, q]) >= 0.45
                    and ap[:, p].argmax() == i
                    and bp[:, p].argmax() == j
                )
                if existing:
                    ref = old[p]
                    t = matched + _lag(matched, ref)
                    t = t[abs(_offset(t, ref)) > 24]
                    t = t[(t >= 48) & (t < len(white) - 48)]
                    if not len(t):
                        continue
                    model = (
                        grid[2][p],
                        np.median(grid[3][:, p], axis=0),
                        float(np.median(grid[4][:, p])),
                    )
                    evidence = _crossfit(residual, t, matched, coords, groups, model)
                    if evidence is None:
                        continue
                    z, a, s, repeat = evidence
                    good = (
                        (z >= (6.8 if quiet else 5.7))
                        & (a >= 0.62)
                        & (a <= 1.65)
                        & (s >= 0.62)
                        & (repeat >= 0.78)
                    )
                    new = _spaced(t[good], z[good])
                    if len(new):
                        uid = base.unit_ids[p]
                        trains[uid] = np.sort(np.r_[trains[uid], new])
                        logs.append(dict(action="support", count=len(new), unit=p))
                    continue
                overlap = max(ap[i, p], bp[j, q])
                if overlap > (0.43 if quiet else 0.53) or ab[i, j] < overlap + 0.075:
                    continue
                lock = max(
                    (abs(_offset(matched, tr)) <= 12).mean() for tr in old if len(tr)
                )
                if lock > (0.26 if quiet else 0.35):
                    continue
                extras = np.r_[
                    x[abs(_offset(x, matched)) > 18], y[abs(_offset(y, matched)) > 18]
                ]
                t = np.sort(np.unique(np.r_[matched, extras]))
                evidence = _crossfit(residual, t, matched, coords, groups)
                if evidence is None:
                    continue
                z, a, s, repeat = evidence
                common = abs(_offset(t, matched)) <= 9
                keep = (
                    (a <= 1.85)
                    & (a >= 0.40)
                    & (s >= 0.43)
                    & (
                        (common & (z >= (3.9 if quiet else 3.3)))
                        | (
                            ~common
                            & (z >= (5.9 if quiet else 5.0))
                            & (a >= 0.55)
                            & (s >= 0.57)
                        )
                    )
                )
                if repeat < (0.83 if quiet else 0.77) or np.median(z[common]) < 4.2:
                    continue
                new = _spaced(t[keep], z[keep] + 1.5 * common[keep])
                if len(new) < 48 or (common & keep).sum() < 0.40 * len(matched):
                    continue
                if any(
                    (abs(_offset(new, tr)) <= 12).mean() > 0.40
                    for tr in trains.values()
                    if len(tr)
                ):
                    continue
                if np.issubdtype(base.unit_ids.dtype, np.integer):
                    uid = max(trains) + 1
                else:
                    uid = f"residual_{i}_{j}"
                    while uid in trains:
                        uid += "_"
                trains[uid] = new
                logs.append(
                    dict(
                        action="new_unit",
                        count=len(new),
                        agreement=float(ab[i, j]),
                        repeat=repeat,
                    )
                )
        finally:
            residual._mmap.close()
    if not logs:
        return base, logs
    out = si.NumpySorting.from_unit_dict(trains, base.sampling_frequency)
    for key in base.get_annotation_keys():
        out.annotate(**{key: base.get_annotation(key)})
    if len(trains) == len(base.unit_ids):
        base.copy_metadata(out)
    return out, logs
