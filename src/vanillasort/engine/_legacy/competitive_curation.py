"""Cross-fitted competition for fallback units in archived drift-aware VanillaSort runs.

The public entry point is curate(recording, sorting, events, tracking, motion, censor_ms).
The CLI consumes a SpikeInterface recording and the original VanillaSort output archive.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
from vanillasort.engine._legacy import voltage_validation as previous


def json_value(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def split_times(times, fs):
    return (times // round(2 * fs)) % 3


def near(times, train, radius):
    i = np.searchsorted(train, times - radius)
    valid = i < len(train)
    result = np.zeros(len(times), dtype=bool)
    result[valid] = train[i[valid]] <= times[valid] + radius
    return result


def sample_spikes(times, length, fs, uid):
    margin = round(0.04 * fs) + round(0.001 * fs) + 1
    times = times[(times >= margin) & (times < length - margin)]
    rng = np.random.default_rng([20261206, uid])
    if len(times) > 240:
        edges = np.linspace(0, len(times), 241).astype(int)
        times = times[edges[:-1] + (rng.random(240) * np.diff(edges)).astype(int)]
    shift = rng.integers(round(0.012 * fs), round(0.036 * fs) + 1, len(times))
    return times, times + shift * rng.choice([-1, 1], size=len(times))


def waveform_blocks(recording, trains, channels, fs):
    """Scan all requested times together. Each read spans at most four seconds plus the halo."""
    owners = list(trains)
    if not owners:
        return
    times = np.concatenate([trains[u] for u in owners])
    unit = np.repeat(np.arange(len(owners)), [len(trains[u]) for u in owners])
    index = np.concatenate([np.arange(len(trains[u])) for u in owners])
    width = round(0.001 * fs)
    offsets = np.arange(-width, width + 1)
    valid = np.flatnonzero((times >= width) & (times < recording.get_num_samples() - width))
    order = valid[np.argsort(times[valid], kind="stable")]
    blocks = times[order] // round(4 * fs)
    for batch in np.split(order, np.flatnonzero(np.diff(blocks)) + 1):
        if not len(batch):
            continue
        first = int(times[batch[0]]) - width
        last = int(times[batch[-1]]) + width + 1
        traces = recording.get_traces(start_frame=first, end_frame=last)
        for i in np.unique(unit[batch]):
            rows = batch[unit[batch] == i]
            u = owners[i]
            t = times[rows, None] - first + offsets
            x = np.asarray(traces[t[:, :, None], channels[u]], dtype=np.float32)
            x = gaussian_filter1d(x, fs * 0.000045, axis=1)
            x -= x.mean(axis=1, keepdims=True)
            yield u, index[rows], x


def training_examples(recording, trains, channels, fs):
    examples = {}
    requests = {}
    width = 2 * round(0.001 * fs) + 1
    for u, train in trains.items():
        event, control = sample_spikes(train, recording.get_num_samples(), fs, u)
        requests[u] = np.r_[event, control]
        x = np.empty((2 * len(event), width, len(channels[u])), np.float32)
        examples[u] = dict(
            t=event,
            x=x[: len(event)],
            ctrl=x[len(event) :],
            storage=x,
            fold=split_times(event, fs),
            channels=channels[u],
        )
    for u, index, waves in waveform_blocks(recording, requests, channels, fs):
        examples[u]["storage"][index] = waves
    return examples


def displacement(times, motion, fs):
    if not motion or not motion.get("active"):
        return np.zeros(len(times))
    return np.interp(times / fs, motion["times"], motion["motion_um"])


def motion_centers(motion):
    if not motion or not motion.get("active"):
        return np.array([0.0])
    return np.unique(np.quantile(motion["motion_um"], [0.25, 0.75]))


def nearest_examples(ex, fold, center, limit=None):
    sel = np.flatnonzero(ex["fold"] == fold)
    if not len(sel):
        return sel
    ranked = sel[np.argsort(np.abs(ex["displacement"][sel] - center), kind="stable")]
    n = min(len(sel), max(16, (len(sel) + 1) // 2))
    if limit is not None:
        n = min(n, limit)
    return np.sort(ranked[:n])


class TemplateBank:
    """Fit amplitude and latency on the four core electrodes, then score on the other electrodes."""

    def __init__(self, templates, ids, scale, fs):
        self.ids = np.asarray(ids, dtype=np.int64)
        self.scale = scale
        self.shifts = np.unique(np.rint(np.linspace(-0.00015 * fs, 0.00015 * fs, 5)).astype(int))
        self.pad = max(1, int(np.max(np.abs(self.shifts))))
        width = templates.shape[1]
        self.weight = np.sqrt(np.hanning(width)[self.pad : width - self.pad]).astype(np.float32)
        pieces = np.stack([templates[:, self.pad - s : width - self.pad - s] for s in self.shifts], axis=1)
        pieces = pieces / scale * self.weight[None, None, :, None]
        nc = len(ids) * len(self.shifts)
        self.core = np.ascontiguousarray(pieces[:, :, :, :4].reshape(nc, -1))
        self.outer = np.ascontiguousarray(pieces[:, :, :, 4:].reshape(nc, -1))
        self.core_energy = np.maximum(1e-8, (self.core**2).sum(axis=1))
        self.outer_energy = (self.outer**2).sum(axis=1)

    def compare(self, waves):
        x = waves[:, self.pad : -self.pad] / self.scale * self.weight[None, :, None]
        n = len(x)
        dot = x[:, :, :4].reshape(n, -1) @ self.core.T
        a = np.clip(dot / self.core_energy, 0.0, 1.8)
        core = a * (2 * dot - a * self.core_energy)
        outer_dot = x[:, :, 4:].reshape(n, -1) @ self.outer.T
        outer = a * (2 * outer_dot - a * self.outer_energy)
        offsets = core.reshape(n, len(self.ids), -1).argmax(axis=2)
        variants = np.arange(len(self.ids)) * len(self.shifts) + offsets
        row = np.arange(n)[:, None]
        core, outer, a = core[row, variants], outer[row, variants], a[row, variants]
        best = 1 + core[:, 1:].argmax(axis=1)
        i = np.arange(n)
        neighbour_gain = outer[i, best].copy()
        own_margin = outer[:, 0] - np.maximum(0.0, outer[:, 1:].max(axis=1))
        outer[i, best] = -np.inf
        neighbour_margin = neighbour_gain - np.maximum(0.0, outer.max(axis=1))
        return dict(
            own=own_margin,
            own_amp=a[:, 0],
            target=self.ids[best],
            gain=neighbour_gain,
            margin=neighbour_margin,
            amp=a[i, best],
            shift=self.shifts[offsets[i, best]],
        )


def make_model(u, others, patch, examples, anchors, fs, fold, center):
    train_fold, calibration_fold = (fold + 1) % 3, (fold + 2) % 3
    ids, templates, positions = [], [], {}
    for j in [u, *others]:
        ex = examples[j]
        t = nearest_examples(ex, train_fold, center)
        if len(t) < 12:
            if j == u:
                return None
            continue
        col = np.searchsorted(ex["channels"], patch)
        np.testing.assert_array_equal(ex["channels"][col], patch)
        positions[j] = col
        x = ex["x"][t][:, :, col]
        ctrl = ex["ctrl"][t][:, :, col]
        templates.append(np.median(x, axis=0) - np.median(ctrl, axis=0))
        if j == u:
            center_noise = np.median(ctrl, axis=(0, 1))
            scale = np.maximum(1e-6, 1.4826 * np.median(np.abs(ctrl - center_noise), axis=(0, 1)))
        ids.append(j)
    if len(ids) < 2:
        return None
    bank = TemplateBank(np.array(templates), ids, scale, fs)
    ex = examples[u]
    c = nearest_examples(ex, calibration_fold, center)
    if len(c) < 12:
        return None
    null = bank.compare(ex["ctrl"][c][:, :, positions[u]])
    own_cut = max(0.0, float(np.quantile(null["own"], 0.975)))
    gain_cut = max(0.0, float(np.quantile(null["gain"], 0.99)))
    margin_cut = max(0.0, float(np.quantile(null["margin"], 0.975)))
    hard_null, wrong_margin, floors = [], [], {}
    for j in ids[1:]:
        ex = examples[j]
        indices = nearest_examples(ex, calibration_fold, center)
        isolated = np.ones(len(indices), bool)
        for k in ids[1:]:
            if k != j:
                isolated &= ~near(ex["t"][indices], anchors[k], round(0.001 * fs))
        indices = indices[isolated]
        if len(indices) < 6:
            continue
        scores = bank.compare(ex["x"][indices][:, :, positions[j]])
        correct = (scores["target"] == j) & (scores["gain"] > gain_cut)
        if correct.any():
            hard_null.extend(scores["own"][correct])
        if (~correct).any():
            wrong_margin.extend(scores["margin"][scores["target"] != j])
        if correct.sum() >= 6:
            floors[j] = max(gain_cut, float(np.quantile(scores["gain"][correct], 0.10)))
    if len(hard_null) < 12:
        return None
    own_cut = max(own_cut, float(np.quantile(hard_null, 0.975)))
    if len(wrong_margin) >= 6:
        margin_cut = max(margin_cut, float(np.quantile(wrong_margin, 0.975)))
    return bank, own_cut, margin_cut, floors


def combine_additions(base, additions, tol):
    """Prefer original reference spikes, then the best-supported new event within each conflict."""
    if not additions:
        return base, []
    records = sorted(additions, key=lambda a: a[0])
    t = np.array([r[0] for r in records], np.int64)
    blocked = near(t, base, tol)
    picked = []
    for i in np.argsort([-r[1] for r in records], kind="stable"):
        if blocked[i]:
            continue
        picked.append(i)
        lo, hi = np.searchsorted(t, [t[i] - tol, t[i] + tol + 1])
        blocked[lo:hi] = True
    return np.sort(np.r_[base, t[picked]]), [records[i] for i in picked]


def compete(recording, sorting, events, tracking, motion, censor_ms):
    """Return a sorting, a decision audit and a ledger for every reviewed original event."""
    fs = recording.get_sampling_frequency()
    if recording.get_num_segments() != 1 or sorting.get_num_segments() != 1:
        raise ValueError("the archived sorter supports one segment")
    rows, pairs = previous.unit_evidence(recording, sorting, events, tracking, censor_ms)
    base = previous.curated_sorting(sorting, rows, pairs)
    merged = previous.selected_merges(rows, pairs)
    merge_ids = {u for pair in merged for u in pair}
    row_by_id = {r["unit_id"]: r for r in rows}
    candidates = {
        r["unit_id"]
        for r in rows
        if r["unit_id"] not in merge_ids
        and r["fit_fraction"] == 0
        and r.get("expected_pairs", 0) >= 1
        and r.get("refractory_p", 0) > 0.025
        and r.get("voltage_fraction", 0) >= 0.20
    }
    audit = dict(eligible=sorted(candidates), old_merges=merged, units={}, added_by_target={})
    ledger = {}
    if not candidates:
        return base, audit, ledger
    locations = recording.get_channel_locations()
    main = dict(
        zip(map(int, sorting.unit_ids), recording.ids_to_indices(sorting.get_property("main_channel_id")))
    )
    stable = {
        int(u)
        for u in base.unit_ids
        if int(u) in row_by_id
        and int(u) not in candidates
        and (row_by_id[int(u)]["fit_fraction"] > 0 or row_by_id[int(u)].get("refractory_p", 1) <= 0.025)
        and len(base.get_unit_spike_train(u)) >= 48
    }
    patches, neighbours, anchors, trains, support = {}, {}, {}, {}, {}
    for u in sorted(candidates):
        group = row_by_id[u]["group"]
        chan = np.asarray(tracking[group]["channels"], int)
        distance = np.linalg.norm(locations[chan] - locations[main[u]], axis=1)
        patch = chan[np.argsort(distance, kind="stable")[:12]]
        radius = max(40.0, float(np.max(np.linalg.norm(locations[patch] - locations[main[u]], axis=1))))
        others = sorted(
            (j for j in stable if row_by_id[j]["group"] == group),
            key=lambda j: (
                np.linalg.norm(locations[main[j]] - locations[main[u]]),
                -row_by_id[j]["fit_fraction"],
                j,
            ),
        )
        refs = [j for j in others if np.linalg.norm(locations[main[j]] - locations[main[u]]) <= radius][:6]
        audit["units"][u] = dict(reference_candidates=refs, status="insufficient_reference")
        if not refs or len(patch) <= 4:
            continue
        patches[u], neighbours[u] = patch, refs
        trains[u] = base.get_unit_spike_train(u)
        for j in [u, *refs]:
            support.setdefault(j, set()).update(patch)
        for j in refs:
            if j not in anchors:
                anchors[j] = base.get_unit_spike_train(j)
    if not trains:
        return base, audit, ledger
    support = {j: np.array(sorted(cols), int) for j, cols in support.items()}
    take = np.asarray(events["keep"], bool)
    t, y, s = (np.asarray(events[k])[take] for k in ("samples", "labels", "scores"))
    fit_idx = s > 1
    support_trains = dict(trains)
    for j, train in anchors.items():
        fit = np.sort(t[fit_idx & (y == j)])
        support_trains[j] = fit if len(fit) >= 48 else train
    examples = training_examples(recording, support_trains, support, fs)
    motions = {j: (motion[row_by_id[j]["group"]] if motion else None) for j in examples}
    for j, ex in examples.items():
        ex["displacement"] = displacement(ex["t"], motions[j], fs)
    models, states = {}, {}
    for u, train in trains.items():
        centers = motion_centers(motions[u])
        group_state = np.abs(displacement(train, motions[u], fs)[:, None] - centers).argmin(axis=1)
        states[u] = split_times(train, fs) * len(centers) + group_state
        models[u] = {
            fold * len(centers) + i: make_model(
                u, neighbours[u], patches[u], examples, anchors, fs, fold, center
            )
            for fold in range(3)
            for i, center in enumerate(centers)
        }
        ledger[u] = dict(
            sample=train.copy(),
            target=np.full(len(train), -1, np.int64),
            proposed_time=train.copy(),
            weight=np.zeros(len(train), np.float32),
            scored=np.zeros(len(train), bool),
            emitted=np.zeros(len(train), bool),
        )
    del examples
    for u, index, x in waveform_blocks(recording, trains, patches, fs):
        log = ledger[u]
        for state in np.unique(states[u][index]):
            model = models[u][state]
            if model is None:
                continue
            sub = states[u][index] == state
            ix = index[sub]
            bank, own_cut, margin_cut, floors = model
            sc = bank.compare(x[sub])
            own = (sc["own"] > own_cut) & (sc["own_amp"] >= 0.4)
            floor = np.array([floors.get(int(j), np.inf) for j in sc["target"]])
            ref = (sc["margin"] > margin_cut) & (sc["gain"] > floor) & (sc["amp"] >= 0.5) & ~own
            log["scored"][ix] = True
            log["target"][ix[own]] = u
            log["target"][ix[ref]] = sc["target"][ref]
            log["proposed_time"][ix[ref]] += sc["shift"][ref]
            log["weight"][ix[ref]] = sc["margin"][ref]
    additions, overrides, removed = {}, {}, set()
    for u, train in trains.items():
        log = ledger[u]
        scored = log["scored"]
        own = log["target"] == u
        folds = split_times(train, fs)
        fractions = [
            float(own[scored & (folds == fold)].mean())
            for fold in range(3)
            if (scored & (folds == fold)).sum() >= 8
        ]
        info = audit["units"][u]
        info.update(scored=int(scored.sum()), own_supported=int(own.sum()), fold_fractions=fractions)
        if scored.sum() < max(32, 0.8 * len(train)) or len(fractions) < 2:
            info["status"] = "insufficient_calibration"
            log["emitted"][:] = True
            log["target"][:] = u
            log["proposed_time"][:] = train
            continue
        supported = own.sum() >= 0.20 * scored.sum() and sum(f >= 0.20 for f in fractions) >= 2
        info["status"] = "independent" if supported else "no_independent_cluster"
        if supported:
            overrides[u] = train[own]
            log["emitted"][own] = True
        else:
            removed.add(u)
        ref = (log["target"] >= 0) & ~own
        for k in np.flatnonzero(ref):
            j = int(log["target"][k])
            additions.setdefault(j, []).append((int(log["proposed_time"][k]), float(log["weight"][k]), u, k))
        info["proposed_to_neighbours"] = int(ref.sum())
    tol = round(0.0004 * fs)
    for j, proposals in additions.items():
        overrides[j], accepted = combine_additions(anchors[j], proposals, tol)
        for _, _, u, k in accepted:
            ledger[u]["emitted"][k] = True
        audit["added_by_target"][j] = dict(proposed=len(proposals), accepted=len(accepted))
    if not overrides and not removed:
        return base, audit, ledger
    from spikeinterface.core import NumpySorting

    ids = [u for u in base.unit_ids if int(u) not in removed]
    result = (
        NumpySorting.from_unit_dict(
            {u: overrides[int(u)] if int(u) in overrides else base.get_unit_spike_train(u) for u in ids}, fs
        )
        if ids
        else base.select_units([])
    )
    for key in base.get_property_keys():
        result.set_property(key, base.get_property(key, ids=ids))
    for key in base.get_annotation_keys():
        result.set_annotation(key, base.get_annotation(key), overwrite=True)
    return result, audit, ledger


POLICIES = ("inclusive", "assessed", "confirmed")


def publish(inclusive, decisions, ledger, policy):
    """Choose a standalone-unit set from frozen predictions and keep all review events traceable."""
    if policy not in POLICIES:
        raise ValueError(f"unknown publication policy {policy}")
    withheld = {}
    for key, row in decisions["units"].items():
        u = int(key)
        if policy != "inclusive" and row["status"].startswith("insufficient_"):
            withheld[u] = row["status"]
        elif policy == "confirmed" and row["status"] == "independent":
            majority = 2 * row["own_supported"] >= row["scored"]
            repeats = sum(fraction >= 0.5 for fraction in row["fold_fractions"])
            if not majority or repeats < 2:
                withheld[u] = "minority_or_inconsistent_support"
    audit = {**decisions, "policy": policy, "withheld_standalone_units": withheld}
    if not withheld:
        return inclusive, audit, ledger
    kept = [u for u in inclusive.unit_ids if int(u) not in withheld]
    masked = dict(ledger)
    for u in withheld:
        if u not in ledger:
            times = inclusive.get_unit_spike_train(u)
            masked[u] = dict(
                sample=times,
                target=np.full(len(times), u, np.int64),
                proposed_time=times,
                weight=np.zeros(len(times), np.float32),
                scored=np.zeros(len(times), bool),
                emitted=np.zeros(len(times), bool),
            )
        else:
            row = ledger[u]
            # A confident reassignment survives even when its source becomes a review-only cluster.
            masked[u] = {**row, "emitted": row["emitted"] & (row["target"] != u)}
    return inclusive.select_units(kept), audit, masked


def curate(recording, sorting, events, tracking, motion, censor_ms, *, policy="confirmed"):
    """Curate using only the recording and archived sorter outputs. Ambiguous source events remain in the ledger."""
    result, audit, ledger = compete(recording, sorting, events, tracking, motion, censor_ms)
    return publish(result, audit, ledger, policy)


def save_ledger(path, ledger):
    if not ledger:
        np.savez_compressed(path, source=np.empty(0, np.int64))
        return
    units = list(ledger)
    fields = {k: np.concatenate([ledger[u][k] for u in units]) for k in ledger[units[0]]}
    fields["source"] = np.repeat(units, [len(ledger[u]["sample"]) for u in units])
    np.savez_compressed(path, **fields)


if __name__ == "__main__":
    import spikeinterface as si
    from tempfile import TemporaryDirectory

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recording", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--policy",
        choices=POLICIES,
        default="confirmed",
        help="confirmed requires repeatable majority support; assessed also includes minority units;"
        " inclusive additionally retains units with insufficient calibration",
    )
    args = parser.parse_args()
    if args.output.exists():
        parser.error("--output must be a new directory")
    rec = si.load(args.recording)
    original = si.load(args.archive / "sorting")
    audit = json.loads((args.archive / "audit.json").read_text(encoding="utf-8"))
    censor = original.get_annotation("detector_nms_radius_ms")
    if censor is None:
        censor = 1000 * audit["nms_policy"]["neural_detection_samples"] / rec.get_sampling_frequency()
    with np.load(args.archive / "events.npz") as events, threadpool_limits(limits=1):
        result, details, ledger = curate(
            rec, original, events, audit["tracking"], audit.get("motion"), censor, policy=args.policy
        )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        path = Path(temp) / "result"
        path.mkdir()
        result.save(folder=path / "sorting")
        (path / "decisions.json").write_text(
            json.dumps(details, indent=2, default=json_value, allow_nan=False), encoding="utf-8"
        )
        save_ledger(path / "event_decisions.npz", ledger)
        path.rename(args.output)
