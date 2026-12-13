"""Link complementary spike trains using time-resolved waveforms and refractory evidence."""

import numpy as np
import spikeinterface as si
from scipy.stats import poisson

FS = 30000
BIN = 2 * FS
WINDOW = np.arange(-16, 25)


def _template(signal, times, limit):
    t = times[(times >= 20) & (times < len(signal) - 30)]
    if len(t) < 10:
        return None
    t = t[np.linspace(0, len(t) - 1, min(len(t), limit), dtype=int)]
    x = np.median(signal[t[:, None] + WINDOW], axis=0)
    return x - 0.5 * (x[:3].mean(axis=0) + x[-3:].mean(axis=0))


def _reliability(signal, times, limit, ch):
    a = _template(signal, times[::2], limit // 2)
    b = _template(signal, times[1::2], limit // 2)
    if a is None or b is None:
        return 0.32
    a, b = a[:, ch], b[:, ch]
    r = float((a * b).sum() / max(1e-8, np.linalg.norm(a) * np.linalg.norm(b)))
    return float(np.clip(2 * max(0.0, r) / (1 + max(0.0, r)), 0.32, 1.0))


def unit_profile(signal, train, coords, noise=False):
    h = _template(signal, train, 180)
    if h is None:
        return None
    hist = np.bincount(train // BIN, minlength=(len(signal) + BIN - 1) // BIN)
    # Each active epoch has its own waveform, estimated on nearby spikes
    # from that train only. A silent interval contributes no template.
    epochs = {}
    quality = {}
    energy = (h * h).sum(axis=0)
    active = np.argsort(-energy)[: min(14, len(energy))]
    for k in np.flatnonzero(hist >= 6):
        middle = (k + 0.5) * BIN
        lo, hi = np.searchsorted(train, [middle - 1.5 * BIN, middle + 1.5 * BIN])
        available = train[lo:hi]
        if len(available) >= 17:
            epochs[int(k)] = _template(signal, available, 45)
            if noise:
                quality[int(k)] = _reliability(signal, available, 45, active)
    magnitude = np.where(
        energy[active] >= 0.035 * max(energy.max(), 1e-8), energy[active], 0
    )
    loc = (
        np.average(coords[active], axis=0, weights=magnitude)
        if magnitude.sum()
        else coords[active[0]]
    )
    return dict(
        h=h,
        hist=hist,
        epochs=epochs,
        loc=loc,
        main=int(active[0]),
        energy=energy,
        norm=float(np.linalg.norm(h)),
        count=len(train),
        quality=quality,
        reliability=_reliability(signal, train, 180, active) if noise else 1.0,
    )


def _similar(x, y, ch, shifts):
    a, b = x[:, ch], y[:, ch]
    norm = max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-8)
    scores = [
        float(
            (
                a[max(0, s) : min(len(a), len(a) + s)]
                * b[max(0, -s) : min(len(a), len(a) - s)]
            ).sum()
        )
        / norm
        for s in shifts
    ]
    k = int(np.argmax(scores))
    return scores[k], int(shifts[k])


def stats(train, other, a, b, spatial_scale):
    distance = float(np.linalg.norm(a["loc"] - b["loc"]))
    if distance > max(45, 2.4 * spatial_scale):
        return None
    if min(len(train), len(other)) < 45:
        return None
    ratio = a["norm"] / max(b["norm"], 1e-8)
    if not 0.40 <= ratio <= 2.5:
        return None
    ch = np.argsort(
        -(
            a["energy"] / max(a["energy"].max(), 1e-8)
            + b["energy"] / max(b["energy"].max(), 1e-8)
        )
    )[:16]
    cos, lag = _similar(a["h"], b["h"], ch, range(-5, 6))
    if cos < 0.76:
        return None
    # B's timestamps move earlier by this lag to align the waveforms.
    shifted = other - lag
    expected = 2 * 60 * float(a["hist"] @ b["hist"]) / BIN

    def close(radius):
        return int(
            (
                np.searchsorted(shifted, train + radius, side="right")
                - np.searchsorted(shifted, train - radius)
            ).sum()
        )

    equal = close(8)
    near = close(60) - equal
    chance = max(0.0, expected * (60 - 8) / 60)
    overlap = float(np.minimum(a["hist"] / len(train), b["hist"] / len(other)).sum())
    both = np.intersect1d(list(a["epochs"]), list(b["epochs"])).astype(int)
    normalized_local = cos
    if len(both):
        selected = both[np.linspace(0, len(both) - 1, min(len(both), 7), dtype=int)]
        samples = [
            _similar(
                a["epochs"][int(k)],
                b["epochs"][int(k)],
                ch,
                range(max(-5, lag - 2), min(5, lag + 2) + 1),
            )[0]
            for k in selected
        ]
        local = float(np.median(samples))
        if a["quality"] and b["quality"]:
            normalized_local = float(
                np.median(
                    [
                        s / np.sqrt(a["quality"][int(k)] * b["quality"][int(k)])
                        for s, k in zip(samples, selected)
                    ]
                )
            )
    elif a["epochs"] and b["epochs"]:
        pairs = sorted((abs(i - j), i, j) for i in a["epochs"] for j in b["epochs"])
        samples = [
            _similar(a["epochs"][i], b["epochs"][j], ch, range(-5, 6))[0]
            for _, i, j in pairs[:3]
        ]
        local = float(np.median(samples))
        if a["quality"] and b["quality"]:
            normalized_local = float(
                np.median(
                    [
                        s / np.sqrt(a["quality"][i] * b["quality"][j])
                        for s, (_, i, j) in zip(samples, pairs[:3])
                    ]
                )
            )
    else:
        local = cos
    return dict(
        cos=cos,
        local=local,
        lag=lag,
        ratio=min(ratio, 1 / ratio),
        near=near,
        expected=chance,
        p=float(poisson.cdf(near, chance)),
        overlap=overlap,
        coincident=equal / min(len(train), len(other)),
        distance=distance,
        pitch=spatial_scale,
        corrected=cos / np.sqrt(a["reliability"] * b["reliability"]),
        local_corrected=normalized_local,
        reliability=min(a["reliability"], b["reliability"]),
        annulus=close(70) - close(28),
        annulus_expected=expected * (70 - 28) / 60,
    )


def _pass(d, policy):
    if policy.startswith("noise_"):
        level = policy.removeprefix("noise_")
        raw, global_cos, local_cos, min_amp = {
            "strict": (0.86, 0.975, 0.945, 0.67),
            "balanced": (0.82, 0.955, 0.916, 0.58),
            "open": (0.79, 0.936, 0.895, 0.52),
        }[level]
        if (
            d["cos"] < raw
            or d["corrected"] < global_cos
            or d["local_corrected"] < local_cos
            or d["local"] < 0.60
            or d["reliability"] < 0.46
            or d["ratio"] < min_amp
        ):
            return False
        chance = d["annulus_expected"]
        n = d["annulus"]
        dip = (
            chance >= 2.0
            and n <= 0.48 * chance
            and poisson.cdf(n, chance) < (0.13 if level == "strict" else 0.23)
        )
        quiet = (
            d["overlap"] < 0.38
            and n <= max(1, 0.32 * chance)
            and d["near"] <= max(2, 0.48 * d["expected"])
        )
        identical = (
            d["corrected"] >= 0.986
            and d["local_corrected"] >= 0.955
            and d["ratio"] >= 0.78
            and d["distance"] <= max(7.0, 0.70 * d["pitch"])
            and n <= max(1, 0.32 * chance)
        )
        return dip or quiet or identical
    if policy == "strict":
        cos, local, ratio = 0.952, 0.927, 0.65
    elif policy == "balanced":
        cos, local, ratio = 0.919, 0.895, 0.55
    else:
        cos, local, ratio = 0.887, 0.87, 0.49
    if d["cos"] < cos or d["local"] < local or d["ratio"] < ratio:
        return False
    # Evidence may come from overlapping epochs with a refractory trough,
    # or from adjacent near-disjoint epochs for which that test has little power.
    trough = (
        d["expected"] >= 2.3
        and d["p"] < (0.045 if policy == "strict" else 0.13)
        and d["near"] <= 0.42 * d["expected"]
    )
    transition = (
        d["overlap"] < (0.24 if policy == "strict" else 0.40)
        and d["cos"] >= cos + 0.006
        and d["near"] <= max(1, 0.32 * d["expected"])
    )
    almost_identical = (
        d["cos"] >= 0.979
        and d["local"] >= 0.956
        and d["near"] <= max(1, 0.45 * d["expected"])
    )
    return trough or transition or almost_identical


def link(signal, recording, sorting, policy="balanced"):
    ids = sorting.unit_ids
    if len(ids) < 2:
        return sorting, []
    trains = {i: sorting.get_unit_spike_train(u) for i, u in enumerate(ids)}
    coords = recording.get_channel_locations()
    from scipy.spatial.distance import cdist
    from vanillasort.engine._legacy import vanillasort_pipeline as core

    groups = core.parallel.voltage.spatial_groups(recording)
    distances = cdist(coords, coords)
    np.fill_diagonal(distances, np.inf)
    pitch = float(np.median(distances.min(axis=1)))
    profiles = {
        i: unit_profile(signal, t, coords, policy.startswith("noise_"))
        for i, t in trains.items()
    }
    decisions = []
    lineage = {i: [i] for i in trains}
    for turn in range(4):
        edges = []
        keys = list(trains)
        for ix, i in enumerate(keys):
            a = profiles[i]
            if a is None:
                continue
            for j in keys[ix + 1 :]:
                b = profiles[j]
                if b is None or groups[a["main"]] != groups[b["main"]]:
                    continue
                d = stats(trains[i], trains[j], a, b, pitch)
                if d is None or not _pass(d, policy):
                    continue
                quality = min(d["local"], d["cos"]) + 0.07 * (
                    1 - min(1.0, d["near"] / max(1.0, d["expected"]))
                )
                edges.append((quality, i, j, d))
        if not edges:
            break
        touched = set()
        for _, i, j, d in sorted(edges, key=lambda r: -r[0]):
            if i in touched or j in touched:
                continue
            lag = d["lag"]
            if len(trains[i]) < len(trains[j]):
                i, j = j, i
                lag = -lag
            t = trains[j] - lag
            t = t[(t >= 0) & (t < len(signal))]
            a = trains[i]
            p = np.searchsorted(a, t)
            delta = np.minimum(
                abs(a[np.maximum(0, p - 1)] - t), abs(a[np.minimum(len(a) - 1, p)] - t)
            )
            trains[i] = np.sort(np.r_[a, t[delta > 12]])
            del trains[j]
            profiles[i] = unit_profile(
                signal, trains[i], coords, policy.startswith("noise_")
            )
            decisions.append(
                dict(
                    round=turn, primary=lineage[i].copy(), donor=lineage[j].copy(), **d
                )
            )
            lineage[i] += lineage.pop(j)
            touched.update((i, j))
    if not decisions:
        return sorting, decisions
    kept = np.array(list(trains), int)
    out = si.NumpySorting.from_unit_dict(
        {ids[i]: trains[i] for i in kept}, sorting.sampling_frequency
    )
    sorting.select_units(ids[kept]).copy_metadata(out)
    return out, decisions
