"""Compute the frozen join rule's local waveforms only for edges it can accept."""

from concurrent.futures import ThreadPoolExecutor
from functools import partial
import numpy as np
from scipy.stats import poisson
from scipy.spatial.distance import cdist
from vanillasort.engine._legacy.fragment_pairs import _ccg, refractory_window, join
from vanillasort.engine._legacy import fragment_link as link
from vanillasort.engine._legacy.voltage_post import V


def _profile(white, coords, train):
    h = link._template(white, train, 180)
    if h is None:
        return None
    counts = np.bincount(train // link.BIN, minlength=(len(white) + link.BIN - 1) // link.BIN)
    energy = (h * h).sum(axis=0)
    active = np.argsort(-energy)[: min(14, len(energy))]
    magnitude = np.where(energy[active] >= 0.035 * max(energy.max(), 1e-8), energy[active], 0)
    loc = (
        np.average(coords[active], axis=0, weights=magnitude)
        if magnitude.sum()
        else coords[active[0]]
    )
    epochs = {}
    for k in np.flatnonzero(counts >= 6):
        middle = (k + 0.5) * link.BIN
        lo, hi = np.searchsorted(train, [middle - 1.5 * link.BIN, middle + 1.5 * link.BIN])
        if hi - lo >= 17:
            epochs[int(k)] = (lo, hi)
    return dict(
        h=h,
        hist=counts,
        energy=energy,
        active=active,
        main=int(active[0]),
        loc=loc,
        norm=float(np.linalg.norm(h)),
        reliability=link._reliability(white, train, 180, active),
        train=train,
        count=len(train),
        epochs=epochs,
    )


def _epoch_pairs(a, b):
    common = [(k, k) for k in a.keys() & b.keys()]
    if not common:
        common = sorted(((r, s) for r in a for s in b), key=lambda p: abs(p[0] - p[1]))[:4]
    common = sorted(common)
    if len(common) > 9:
        return [common[k] for k in np.linspace(0, len(common) - 1, 9, dtype=int)]
    return common


def _scan_row(profiles, group, pitch, window, i):
    a = profiles[i]
    edges = []
    if a is None or a["count"] < 28:
        return edges
    for j in range(i):
        b = profiles[j]
        if b is None or b["count"] < 28 or group[a["main"]] != group[b["main"]]:
            continue
        distance = float(np.linalg.norm(a["loc"] - b["loc"]))
        ratio = min(a["norm"], b["norm"]) / max(a["norm"], b["norm"], 1e-8)
        if distance > max(65, 3 * pitch) or ratio < 0.63:
            continue
        ch = np.argsort(
            -(
                a["energy"] / max(1e-8, a["energy"].max())
                + b["energy"] / max(1e-8, b["energy"].max())
            )
        )[:18]
        cos, lag = link._similar(a["h"], b["h"], ch, range(-10, 11))
        norm = cos / max(0.32, np.sqrt(a["reliability"] * b["reliability"]))
        if cos < 0.82 or norm < 0.90:
            continue
        h = _ccg(a["train"], b["train"], lag, 360)
        d = np.abs(np.arange(-360, 361))
        if h[d <= 8].sum() / min(a["count"], b["count"]) >= 0.11:
            continue
        ah, bh = a["hist"], b["hist"]
        high = max(40, int(0.87 * window))
        n = int(h[(d > 24) & (d <= high)].sum())
        expected = (
            0.75 * h[(d > 175) & (d <= 350)].sum() * (high - 24) / 175
            + 0.25 * 2 * (high - 24) * (ah @ bh) / link.BIN
        )
        count_ratio = min(a["count"], b["count"]) / max(a["count"], b["count"])
        nearly = (
            cos >= 0.944
            and norm >= 0.963
            and ratio >= 0.77
            and distance <= 12
            and count_ratio <= 0.56
            and n <= max(1, 0.62 * expected)
        )
        trough = expected >= 3 and n < 0.50 * expected and poisson.cdf(n, expected) < 0.095
        if not (nearly or trough):
            continue
        annulus = h[(d > 28) & (d <= 70)].sum()
        flank = h[(d > 100) & (d <= 340)].sum() * 42 / 240
        e = 0.65 * flank + 0.35 * (2 * 42 * (ah @ bh) / link.BIN)
        anti = max(0.0, -np.corrcoef(ah, bh)[0, 1]) if min(ah.std(), bh.std()) > 0 else 0.0
        edges.append(
            dict(
                i=i,
                j=j,
                lag=lag,
                cos=float(cos),
                norm=float(norm),
                ratio=ratio,
                dist=distance,
                zero=float(h[d <= 8].sum() / min(a["count"], b["count"])),
                adaptive_n=n,
                adaptive_exp=float(expected),
                count_ratio=count_ratio,
                p=float(poisson.cdf(annulus, e)),
                anticorr=float(anti),
                exp=float(e),
                n=int(annulus),
                near=int(h[(d > 8) & (d <= 65)].sum()),
                overlap=float(np.minimum(ah / a["count"], bh / b["count"]).sum()),
                channels=ch,
                epoch_pairs=_epoch_pairs(a["epochs"], b["epochs"]),
            )
        )
    return edges


def _epoch(white, profiles, key):
    unit, epoch = key
    p = profiles[unit]
    lo, hi = p["epochs"][epoch]
    t = p["train"][lo:hi]
    return link._template(white, t, 45), link._reliability(white, t, 45, p["active"])


def refine(white, rec, base, workers):
    """Keep global tests, tie ordering and the one-pass join identical to the frozen adaptive policy."""
    coords = rec.get_channel_locations()
    dist = cdist(coords, coords)
    np.fill_diagonal(dist, np.inf)
    pitch = float(np.median(dist.min(axis=1)))
    trains = [base.get_unit_spike_train(i) for i in base.unit_ids]
    window = refractory_window(trains)
    with ThreadPoolExecutor(workers) as pool:
        profiles = list(pool.map(partial(_profile, white, coords), trains))
        groups = list(
            pool.map(
                partial(_scan_row, profiles, V.spatial_groups(rec), pitch, window),
                range(len(trains)),
            )
        )
        edges = [e for group in groups for e in group]
        keys = sorted(
            {key for e in edges for r, s in e["epoch_pairs"] for key in ((e["i"], r), (e["j"], s))}
        )
        cache = dict(zip(keys, pool.map(partial(_epoch, white, profiles), keys)))
    for e in edges:
        samples = []
        for r, s in e.pop("epoch_pairs"):
            a, qa = cache[e["i"], r]
            b, qb = cache[e["j"], s]
            cos = link._similar(a, b, e["channels"], range(e["lag"] - 2, e["lag"] + 3))[0]
            samples.append(cos / np.sqrt(qa * qb))
        e["local"] = float(np.median(samples)) if samples else e["norm"]
        e.pop("channels")
    result, choices = join(base, edges, "adaptive", len(white))
    epochs = sum(len(p["epochs"]) for p in profiles if p)
    return (
        result,
        choices,
        dict(possible_epochs=epochs, evaluated_epochs=len(keys), candidate_pairs=len(edges)),
    )
