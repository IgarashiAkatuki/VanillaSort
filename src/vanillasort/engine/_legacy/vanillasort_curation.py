"""Recheck withdrawn drift-tracking clusters on voltage left by the published spikes.

The inputs are a recording and the sorter's own outputs. All waveform decisions use
held-out time blocks. Ground truth, SNR labels and expected neuron count are not inputs.
"""

import argparse
import inspect
import json
import sys
import types
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numba import njit
from scipy.signal.windows import tukey
from scipy.stats import binom, fisher_exact
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parent.parent
from vanillasort.engine._legacy import vanillasort_nms as preset

legacy = preset.curation
motion_backend = preset.fast.previous
OFFSETS = np.arange(-20, 33)
TAPER = tukey(len(OFFSETS), 0.25).astype(np.float32)


def spread_sample(t, n):
    if len(t) <= n:
        return t
    return t[np.linspace(0, len(t) - 1, n).round().astype(int)]


def waves(signal, t, channels):
    return signal[(t[:, None] + OFFSETS)[..., None], channels].astype(np.float32, copy=False)


def template(x):
    h = np.median(x, axis=0)
    h -= h.mean(axis=0)
    h *= TAPER[:, None]
    return motion_backend.sparse_template(h, dense=True)


def cosine(a, b):
    return float(np.sum(a * b) / max(1e-8, np.linalg.norm(a) * np.linalg.norm(b)))


def overlap_cosine(a, a_channels, b, b_channels):
    _, i, j = np.intersect1d(a_channels, b_channels, return_indices=True)
    if not len(i):
        return 0.0
    # Normalize over both entire templates, including non-overlapping electrodes.
    na = max(1e-8, float(np.linalg.norm(a) * np.linalg.norm(b)))
    aa, bb = a[:, i], b[:, j]
    return max(
        float(np.sum(aa[max(0, k) : len(aa) + min(0, k)] * bb[max(0, -k) : len(bb) - max(0, k)])) / na
        for k in range(-5, 6)
    )


@njit(cache=True)
def subtract_spikes(signal, times, states, channels, bank):
    energy = np.array([np.sum(bank[k] ** 2) for k in range(len(bank))])
    for i, t in enumerate(times):
        state = states[i]
        h = bank[state]
        power = energy[state]
        if power < 1e-6:
            continue
        top, lag = 0.0, 0
        for shift in range(-3, 4):
            s = 0.0
            for w in range(h.shape[0]):
                for j, ch in enumerate(channels):
                    s += h[w, j] * signal[t - 20 + shift + w, ch]
            if s > top:
                top, lag = s, shift
        amplitude = min(1.8, top / power)
        if amplitude < 0.25:
            continue
        for w in range(h.shape[0]):
            for j, ch in enumerate(channels):
                signal[t - 20 + lag + w, ch] -= amplitude * h[w, j]


def region(uid, main, channels, locations):
    dist = np.sum((locations[channels] - locations[main[uid]]) ** 2, axis=1)
    return channels[np.argsort(dist, kind="stable")[:24]]


def anchor_models(signal, refs, main, channels, locations, motion, fs):
    models = {}
    for uid, train in refs.items():
        t = train[(train >= 30) & (train < len(signal) - 40)]
        if len(t) < 24:
            continue
        patch = region(uid, main, channels, locations)
        y = legacy.displacement(t, motion, fs)
        pitch = motion_backend.vertical_pitch(locations[channels])
        states = max(1, min(5, int(np.ceil(np.ptp(y) / max(0.5 * pitch, 1.0))), len(t) // 48))
        cuts = np.unique(np.quantile(y, np.arange(1, states) / states))
        index = np.searchsorted(cuts, y).clip(0, states - 1)
        bank = []
        for k in range(len(cuts) + 1):
            times = t[index == k]
            bank.append(template(waves(signal, spread_sample(times if len(times) >= 24 else t, 160), patch)))
        bank = np.stack(bank)
        power = np.max(np.sum(bank**2, axis=1), axis=0)
        use = power >= max(1e-8, 0.015 * power.max())
        if not np.any(use):
            continue
        models[uid] = (t, index, patch[use], np.ascontiguousarray(bank[:, :, use]))
    return models


def response(signal, times, channels, h):
    amplitude = np.empty(len(times), np.float32)
    shape = np.empty_like(amplitude)
    power = max(1e-8, np.sum(h * h))
    for lo in range(0, len(times), 256):
        t = times[lo : lo + 256]
        best = np.full(len(t), -np.inf)
        for lag in (-3, 0, 3):
            x = waves(signal, t + lag, channels)
            dot = np.einsum("ntc,tc->n", x, h)
            hit = dot > best
            best[hit] = dot[hit]
            energy = np.einsum("ntc,ntc->n", x, x)
            shape[lo : lo + len(t)][hit] = dot[hit] / np.sqrt(np.maximum(1e-6, power * energy[hit]))
        amplitude[lo : lo + len(t)] = best / power
    return amplitude, shape


def unexplained_times(train, refs, uid, main, locations, fs):
    """Censor coincidences only for reference trains with a narrow excess peak."""
    tol = round(0.0004 * fs)
    nearby = [j for j in refs if np.linalg.norm(locations[main[uid]] - locations[main[j]]) <= 80.0]
    rejected = np.zeros(len(train), bool)
    locked = {}
    for j in nearby:
        target = refs[j]
        same = legacy.near(train, target, tol)
        obs = int(same.sum())
        if obs < 5:
            continue
        bg = np.mean(
            [
                legacy.near(train + round(s * fs), target, tol).mean()
                for s in (-0.033, -0.023, -0.013, 0.013, 0.023, 0.033)
            ]
        )
        p = binom.sf(obs - 1, len(train), max(1 / (6 * len(train) + 1), bg))
        if p < 0.01 / max(1, len(nearby)):
            locked[j] = dict(observed=obs, expected=bg * len(train))
            rejected |= same
    return train[~rejected], locked


def noise_cutoff(scores, floor):
    center = np.median(scores)
    dispersion = 1.4826 * np.median(np.abs(scores - center))
    return max(floor, min(np.quantile(scores, 0.975), center + 3 * dispersion))


def recover_train(signal, uid, train, patch, anchors, fs):
    # Alternate two-second blocks across folds. Each test event and control is
    # scored with a shape learned from different events, using all local contacts.
    valid = train[(train >= round(0.04 * fs) + 32) & (train < len(signal) - round(0.04 * fs) - 40)]
    if len(valid) < 72:
        return np.empty(0, np.int64), dict(reason="insufficient_events"), None
    group = legacy.split_times(valid, fs)
    models, fold_fracs, accepted, null_rates, enrichment = [], [], [], [], []
    rng = np.random.default_rng([41397, uid])
    for k in range(3):
        learn, test = valid[group != (k)], valid[group == k]
        if min(len(learn), len(test)) < 16:
            continue
        sample = spread_sample(learn, 192)
        training = waves(signal, sample, patch)
        h = template(training)
        # Refine the median on events with a repeatable spatial waveform.
        _, shape = response(signal, sample, patch, h)
        h = template(training[shape >= np.median(shape)])
        # Independently estimated folds are used for repeatability. They share no events.
        models.append(template(waves(signal, spread_sample(test, 128), patch)))
        power = np.sum(h * h, axis=0)
        use = power >= max(1e-8, 0.025 * power.max())
        if not use.any():
            return np.empty(0, np.int64), dict(reason="zero_template"), None
        amp, corr = response(signal, test, patch[use], h[:, use])
        controls = np.tile(spread_sample(test, 160), 6)
        controls = controls + rng.choice([-1, 1], len(controls)) * rng.integers(
            round(0.012 * fs), round(0.036 * fs) + 1, len(controls)
        )
        null_amp, null_corr = response(signal, controls, patch[use], h[:, use])
        # Half of the random-time controls calibrate the central noise distribution.
        # The independent half counts chance waveform matches at the resulting cutoffs.
        middle = len(controls) // 2
        amplitude_cut = noise_cutoff(null_amp[:middle], 0.4)
        cosine_cut = noise_cutoff(null_corr[:middle], 0.15)
        keep = (amp >= amplitude_cut) & (amp <= 2.2) & (corr >= cosine_cut)
        null_keep = (
            (null_amp[middle:] >= amplitude_cut)
            & (null_amp[middle:] <= 2.2)
            & (null_corr[middle:] >= cosine_cut)
        )
        n_e, n_c = int(keep.sum()), int(null_keep.sum())
        p = float(
            fisher_exact([[n_e, len(keep) - n_e], [n_c, len(null_keep) - n_c]], alternative="greater").pvalue
        )
        accepted.extend(test[keep])
        fold_fracs.append(float(keep.mean()))
        null_rates.append(float(null_keep.mean()))
        enrichment.append(p)
    if len(models) < 3:
        return np.empty(0, np.int64), dict(reason="insufficient_time_folds"), None
    h = np.mean(models, axis=0)
    repeat = min(cosine(a, b) for i, a in enumerate(models) for b in models[:i])
    best_sim, best_uid = max(
        (
            (max(overlap_cosine(h, patch, b, chan) for b in bank), j)
            for j, (_, _, chan, bank) in anchors.items()
        ),
        default=(0.0, -1),
    )
    clean = np.sort(np.asarray(accepted, np.int64))
    reliable = sum(p < 0.01 / 3 and f > 2 * n for p, f, n in zip(enrichment, fold_fracs, null_rates))
    independent = repeat >= 0.80 and reliable >= 2 and len(clean) >= 32
    reason = "restored" if independent else "weak_residual"
    stats = dict(
        reason=reason,
        fold_fractions=fold_fracs,
        fold_control_fractions=null_rates,
        fold_enrichment_p=enrichment,
        repeatability=repeat,
        near_reference=best_uid,
        maximum_reference_cosine=best_sim,
        valid=len(valid),
        supported=len(clean),
    )
    return (clean if reason == "restored" else np.empty(0, np.int64)), stats, h


def combine_fragments(trains, contributed, prototypes, audit, fs, censor_ms):
    """Pool only disjoint pairs of supported fragments with independent timing evidence."""
    tol = round(0.0004 * fs)
    censor = round(censor_ms * fs / 1000)
    end = round(0.004 * fs)
    if end <= censor:
        return
    proposals = []
    ids = list(prototypes)
    for i, a in enumerate(ids):
        x = trains[a]
        for b in ids[:i]:
            y = trains[b]
            ha, ca = prototypes[a]
            hb, cb = prototypes[b]
            if min(np.linalg.norm(ha), np.linalg.norm(hb)) < 0.65 * max(
                np.linalg.norm(ha), np.linalg.norm(hb)
            ):
                continue
            sim = overlap_cosine(ha, ca, hb, cb)
            if sim < max(0.95, min(audit[a]["repeatability"], audit[b]["repeatability"]) - 0.025):
                continue

            def lag_pairs(lo, hi):
                return int(
                    sum(
                        (np.searchsorted(v, u + hi, "right") - np.searchsorted(v, u + lo, "right")).sum()
                        for u, v in ((x, y), (y, x))
                    )
                )

            low, high = round(0.012 * fs), round(0.032 * fs)
            close, wide = lag_pairs(censor, end), lag_pairs(low, high)
            expected = wide * (end - censor) / (high - low)
            p = binom.cdf(close, close + wide, (end - censor) / (end - censor + high - low))
            if expected >= 5 and close <= 0.20 * expected:
                proposals.append((p, -sim, a, b))
    used = set()
    for p, neg_sim, a, b in sorted(proposals):
        if p > 0.01 / max(1, len(proposals)) or a in used or b in used:
            continue
        target, source = sorted((a, b), key=lambda u: (-len(trains[u]), u))
        take = ~legacy.near(trains[source], trains[target], tol)
        contributed[source] = trains[source][take]
        trains[target] = np.sort(np.r_[trains[target], contributed[source]])
        trains.pop(source)
        audit[source].update(
            reason="joined_residual_fragment",
            target=target,
            cosine=-neg_sim,
            timing_p=p,
            contributed=int(take.sum()),
        )
        used.update((a, b))


def restore(
    recording,
    tracked,
    published,
    decisions,
    ledger,
    tracking,
    motion,
    work_folder,
    *,
    model_path=preset.b.MODEL_PATH,
    censor_ms=1.0,
):
    fs = recording.get_sampling_frequency()
    if recording.get_num_segments() != 1 or not np.isclose(fs, 30000):
        raise ValueError("The drift-tracking preset supports a single 30 kHz segment.")
    if not np.isclose(tracked.get_sampling_frequency(), fs) or not np.isclose(
        published.get_sampling_frequency(), fs
    ):
        raise ValueError("Sorting and recording sample rates must agree.")
    published_ids = set(map(int, published.unit_ids))
    merged = {int(source) for _, source in decisions["old_merges"]}
    locations = recording.get_channel_locations()
    restored, audit, contributed = {}, {}, {}
    pending = []
    for index, info in enumerate(tracking):
        if not info.get("active"):
            continue
        ids = set(map(int, info["output_ids"])) & set(map(int, tracked.unit_ids))
        candidates = sorted(ids - published_ids - merged)
        if candidates:
            pending.append((index, info, ids & published_ids, candidates))
    if not pending:
        return published, audit, contributed
    main = dict(
        zip(map(int, tracked.unit_ids), recording.ids_to_indices(tracked.get_property("main_channel_id")))
    )
    Path(work_folder).mkdir(parents=True, exist_ok=True)
    with threadpool_limits(1), motion_backend.normalized_signal(recording, work_folder, model_path) as signal:
        for i, info, refs, candidates in pending:
            prototypes = {}
            channels = np.asarray(info["channels"], int)
            references = {u: published.get_unit_spike_train(u) for u in sorted(refs)}
            bank = anchor_models(signal, references, main, channels, locations, motion[i], fs)
            for t, states, c, templates in sorted(
                bank.values(), key=lambda z: -float(np.sum(z[3] ** 2) / len(z[3]))
            ):
                subtract_spikes(signal, t, states, c, templates)
            for u in candidates:
                train = tracked.get_unit_spike_train(u)
                log = ledger.get(u)
                if log is not None:
                    assigned = log["emitted"] & (log["target"] >= 0) & (log["target"] != u)
                    train = np.setdiff1d(train, log["sample"][assigned], assume_unique=True)
                train, locks = unexplained_times(train, references, u, main, locations, fs)
                patch = region(u, main, channels, locations)
                take, stats, h = recover_train(signal, u, train, patch, bank, fs)
                stats["locked_references"] = locks
                audit[u] = stats
                if len(take):
                    restored[u] = take
                    contributed[u] = take
                    prototypes[u] = (h, patch)
            combine_fragments(restored, contributed, prototypes, audit, fs, censor_ms)
    if not restored:
        return published, audit, contributed
    from spikeinterface.core import NumpySorting

    ids = [u for u in tracked.unit_ids if int(u) in published_ids or int(u) in restored]
    trains = {u: restored[int(u)] if int(u) in restored else published.get_unit_spike_train(u) for u in ids}
    out = NumpySorting.from_unit_dict(trains, fs)
    for key in tracked.get_property_keys():
        out.set_property(key, tracked.get_property(key, ids=ids))
    for key in published.get_annotation_keys():
        out.set_annotation(key, published.get_annotation(key), overwrite=True)
    out.annotate(curation_policy="residual_waveform")
    return out, audit, contributed


def save_recovered(path, evidence, contributed):
    source, target, sample = [], [], []
    for u, t in contributed.items():
        source.append(np.full(len(t), u, np.int64))
        target.append(np.full(len(t), evidence[u].get("target", u), np.int64))
        sample.append(t)

    def flatten(parts):
        return np.concatenate(parts) if parts else np.empty(0, np.int64)

    np.savez_compressed(path, source=flatten(source), target=flatten(target), sample=flatten(sample))


def curate(
    recording, tracked, events, tracking, motion, censor_ms, work_folder, *, model_path=preset.b.MODEL_PATH
):
    """Run the original curation and residual review on the same tracked archive."""
    with threadpool_limits(1):
        prior, decisions, ledger = legacy.curate(
            recording, tracked, events, tracking, motion, censor_ms, policy="confirmed"
        )
    # Local-peak waveform discovery precedes curation and uses the voltage itself.
    # Its mode count is a reason to inspect a group's discarded events; it is
    # neither a neuron count nor a target number of output clusters.
    reviewed_tracking = []
    scope = []
    published_ids = set(map(int, prior.unit_ids))
    for group in tracking:
        modes = group.get("discovery", {}).get("waveform_modes")
        n_published = len(published_ids.intersection(group.get("output_ids", [])))
        review = bool(group.get("active") and modes is not None and modes > n_published)
        reviewed_tracking.append({**group, "active": review})
        scope.append(dict(waveform_modes=modes, confirmed_units=n_published, residual_review=review))
    sorting, evidence, contributed = restore(
        recording,
        tracked,
        prior,
        decisions,
        ledger,
        reviewed_tracking,
        motion,
        work_folder,
        model_path=model_path,
        censor_ms=censor_ms,
    )
    if sorting is tracked:
        sorting = tracked.select_units(tracked.unit_ids)
    sorting.annotate(curation_policy="residual_waveform", ground_truth_used=False)
    return sorting, dict(confirmed=decisions, residual=evidence, group_review=scope), ledger, contributed


def sorting_backend(fraction):
    """Bind the existing drift-gate experiment to a private upstream namespace."""
    if not np.isfinite(fraction) or fraction < 0:
        raise ValueError("The drift amplitude fraction must be finite and nonnegative.")
    if fraction == 0.40:
        return preset.sort_recording
    # Older frozen presets embed the gate literal. Validate the specific expression,
    # and keep the original independent-halves check and numerical implementation.
    fn = motion_backend.estimate_group
    original = inspect.getsource(fn)
    gate = "if np.ptp(np.quantile(trajectory,[.05,.95])) < .4*pitch or fit['quality']<.35:"
    if original.count(gate) != 1:
        raise RuntimeError("The installed drift estimator differs from the validated version.")
    space = {**vars(motion_backend), "drift_fraction": fraction}
    exec(
        compile(
            original.replace(gate, gate.replace(".4*pitch", "drift_fraction*pitch")),
            "<VanillaSort drift amplitude>",
            "exec",
        ),
        space,
    )
    private_motion = types.SimpleNamespace(**vars(motion_backend))
    private_motion.estimate_recording = preset.clone(motion_backend.estimate_recording, space)
    upstream = preset.fast
    private = types.SimpleNamespace(**vars(upstream))
    private.previous = private_motion
    for name, value in vars(upstream).items():
        if inspect.isfunction(value) and value.__globals__ is vars(upstream):
            setattr(private, name, preset.clone(value, vars(private)))
    return preset.clone(preset.sort_recording, {**vars(preset), "fast": private})


def sort_recording(
    recording, work_folder, *, device="cuda", model_path=preset.b.MODEL_PATH, drift_fraction=0.30
):
    """Sort from raw voltage with the 0.4/1.0 ms preset and residual cluster curation."""
    upstream = sorting_backend(drift_fraction)
    tracked, audit, events = upstream(recording, work_folder, device=device, model_path=model_path)
    censor = (
        1000 * audit["nms_policy"]["merge_evidence_censored_samples"] / recording.get_sampling_frequency()
    )
    result, decision, ledger, contributed = curate(
        recording,
        tracked,
        events,
        audit["tracking"],
        audit["motion"],
        censor,
        work_folder,
        model_path=model_path,
    )
    audit.update(curation_policy="residual_waveform", drift_amplitude_fraction=drift_fraction)
    return result, audit, decision, ledger, contributed


if __name__ == "__main__":
    from spikeinterface import load

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("recording", type=Path)
    p.add_argument("output", type=Path, help="New output directory")
    p.add_argument("--device", default="cuda")
    p.add_argument("--drift-fraction", type=float, default=0.30)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a new output directory.")
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        temp = Path(temp)
        data = temp / "result"
        data.mkdir()
        out, audit, decision, ledger, additions = sort_recording(
            load(args.recording), temp, device=args.device, drift_fraction=args.drift_fraction
        )
        out.save(folder=data / "sorting")
        for name, obj in (("audit", audit), ("curation", decision)):
            (data / (name + ".json")).write_text(
                json.dumps(obj, default=legacy.json_value, allow_nan=False), encoding="utf-8"
            )
        legacy.save_ledger(data / "confirmed_events.npz", ledger)
        save_recovered(data / "recovered_events.npz", decision["residual"], additions)
        data.rename(args.output)
