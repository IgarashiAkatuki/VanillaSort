"""Verify underrepresented units against the residual voltage and offset coincidences."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import spikeinterface as si
from vanillasort.engine._legacy import vanillasort_pipeline as core
from vanillasort.engine._legacy.dense_votes import _association, _offset, _evidence, _spaced

V = core.parallel.voltage


def _narrow_fields(train, old, size):
    coupled = []
    for ref in old:
        if not len(ref):
            continue
        d = _offset(train, ref)
        cells = np.histogram(d, np.arange(-66, 70, 3))[0]
        roll = np.convolve(cells, np.ones(7), mode="valid")
        center = int(roll.argmax()) * 3 - 66 + 10
        fraction = float(roll.max()) / len(train)
        if fraction > max(0.070, 2.8 * 21 * len(ref) / size):
            coupled.append((fraction, d, center))
    clean = np.ones(len(train), bool)
    for _, d, center in sorted(coupled, key=lambda x: -x[0])[:8]:
        clean &= abs(d - center) > 18
    return clean, max((e[0] for e in coupled), default=0.0)


def _offer(residual, times, old, coords, groups, cross, seen, size):
    t = times[(times >= 55) & (times < size - 55)]
    if len(t) < 65:
        return
    free, lock = _narrow_fields(t, old, size)
    seed = t[free]
    if len(seed) < 55 or len(seed) / len(t) < 0.28:
        return
    sample = seed[np.linspace(0, len(seed) - 1, min(175, len(seed)), dtype=int)]
    coarse = np.median(residual[sample[:, None] + np.arange(-12, 19)], axis=0)
    main = (coarse * coarse).sum(axis=0).argmax()
    shank = np.flatnonzero(groups == groups[main])
    ch = shank[np.argsort(((coords[shank] - coords[main]) ** 2).sum(axis=1))[:16]]
    bank = []
    for fold in (0, 1):
        x = seed[(seed // 30000) % 2 == fold]
        if len(x) < 20:
            return
        x = x[np.linspace(0, len(x) - 1, min(190, len(x)), dtype=int)]
        h, _ = V.local_template(residual, x, ch)
        bank.append(h)
    rep = V.cosine(*bank)
    if rep < 0.67:
        return
    full = (bank[0] + bank[1]) * 0.5
    local = np.argsort(-(full * full).sum(axis=0))[:3]
    axis = full[:, local[0]]
    trough = axis.argmin() - V.LEFT
    if not -12 <= trough <= 7 or -axis.min() < 0.65:
        return
    z = np.zeros(len(t))
    a = z.copy()
    s = z.copy()
    for fold in (0, 1):
        take = (t // 30000) % 2 == fold
        if take.any():
            z[take], a[take], s[take] = _evidence(residual, t[take], bank[1 - fold], ch)
    # Evaluate conditional negative-voltage / time-shifted controls at the same sites.
    shifted = np.clip(t + 193, 55, size - 55)
    zn, an, sn = _evidence(residual, shifted, full, ch)
    valid = (z >= 4.0) & (a >= 0.46) & (a <= 1.85) & (s >= 0.55)
    null = (zn >= 4.0) & (an >= 0.46) & (an <= 1.85) & (sn >= 0.55)
    good = valid & (free | ((z >= 6.4) & (s >= 0.73) & (a >= 0.70)))
    count = int(good.sum())
    if count < 44:
        return
    ticks = _spaced(t[good], z[good])
    bin_counts = np.bincount(ticks // 120000, minlength=(size + 119999) // 120000)
    data = dict(
        repeat=float(rep),
        cross=float(cross),
        seen=float(seen),
        lock=lock,
        fdr=(1 + int(null.sum())) / count,
        rate=count / len(t),
        free=len(seed) / len(t),
        z=float(np.median(z[free])),
        zkeep=float(np.median(z[good])),
        trough=int(trough),
        amplitude=-float(axis.min()),
        secondary=float(
            np.linalg.norm(full[:, local[min(1, len(local) - 1)]])
            / max(1e-8, np.linalg.norm(axis))
        ),
        count=len(ticks),
        span=float((bin_counts > 0).mean()),
        isi=float(np.sum(np.diff(ticks) < 35) / max(0.2, 35 * len(ticks) ** 2 / size)),
        main=int(ch[local[0]]),
    )
    return ticks, data


@contextmanager
def residual_voltage(white, rec, base, folder, workers=4):
    with ThreadPoolExecutor(workers) as pool:
        grid = core.parallel._voltage_grid(white, rec, base, pool, workers)
    with TemporaryDirectory(dir=folder) as temp:
        path = Path(temp) / "residual.npy"
        V.catalog(white, rec, base, model=grid, residual_path=path, only_subtract=True)
        residual = np.load(path, mmap_mode="r")
        try:
            yield residual
        finally:
            residual._mmap.close()


def catalog(white, rec, base, first, second, folder, workers=4, *, residual=None):
    if not len(base.unit_ids) or not len(first.unit_ids):
        return []
    if second is None or not len(second.unit_ids):
        views = [("lower", first, np.zeros(len(first.unit_ids)))]
    else:
        _, ab = _association(first, second)
        views = [("lower", first, ab.max(axis=1)), ("higher", second, ab.max(axis=0))]
    old = [base.get_unit_spike_train(u) for u in base.unit_ids]
    coords = rec.get_channel_locations()
    groups = V.spatial_groups(rec)
    result = []
    context = (
        nullcontext(residual)
        if residual is not None
        else residual_voltage(white, rec, base, folder, workers)
    )
    with context as voltage:
        for label, donor, cross in views:
            _, ap = _association(donor, base)
            for i, uid in enumerate(donor.unit_ids):
                seen = ap[i].max()
                if seen > 0.55:
                    continue
                row = _offer(
                    voltage,
                    donor.get_unit_spike_train(uid),
                    old,
                    coords,
                    groups,
                    cross[i],
                    seen,
                    len(white),
                )
                if row is not None:
                    t, d = row
                    result.append((t, dict(d, view=label, index=i)))
    return result


def add(base, rows, policy="balanced"):
    accepted = []
    report = []
    for t, d in sorted(
        rows, key=lambda r: -(r[1]["repeat"] * r[1]["rate"] * min(10, r[1]["z"]))
    ):
        if (
            d["repeat"] < 0.80
            or d["free"] < 0.37
            or d["fdr"] > 0.07
            or d["isi"] > 0.62
            or d["span"] < 0.45
            or d["trough"] < -8
            or d["trough"] > 3
        ):
            continue
        if (
            d["z"] < 3.6
            or d["rate"] < 0.32
            or d["secondary"] < 0.22
            or d["cross"] < 0.12
        ):
            continue
        if policy == "strict" and (
            d["free"] < 0.51
            or d["cross"] < 0.30
            or d["rate"] < 0.44
            or d["repeat"] < 0.87
        ):
            continue
        if any(
            (abs(_offset(t, a)) <= 12).sum() > 0.33 * min(len(t), len(a))
            for a in accepted
        ):
            continue
        accepted.append(t)
        report.append(d)
    if not accepted:
        return base, []
    trains = {u: base.get_unit_spike_train(u) for u in base.unit_ids}
    integer = np.issubdtype(base.unit_ids.dtype, np.integer)
    for i, t in enumerate(accepted):
        key = max(trains) + 1 if integer else f"orphan_{i}"
        while key in trains:
            key += "_"
        trains[key] = t
    out = si.NumpySorting.from_unit_dict(trains, base.sampling_frequency)
    for k in base.get_annotation_keys():
        out.annotate(**{k: base.get_annotation(k)})
    return out, report
