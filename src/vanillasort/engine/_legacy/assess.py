"""Offline test of per-event template fitting on candidates rejected by the final merge.

Run with the experiment environment's Python. Only the new output folder is
written. The input is the frozen K=10, threshold=0.139 verified-merge run.
"""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
from vanillasort.engine._legacy import vanillasort_merge_validation_20261205 as merged

v = merged.v
FROZEN = ROOT / 'vanillasort_merge_validation_20261205/full_validation'
CASES = ('32s1', '32s2')
PARAMETERS = dict(max_shift=4, min_amplitude=2/3, max_amplitude=1.5,
                  min_coherence=.90, min_relative_gain_margin=.06, min_gain_margin=9.,
                  block_size=192, refractory_samples=12)


def load_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def shifted_bank(templates, max_shift):
    """All fits see the same observed samples, including at the shift limits."""
    n_units, length, n_channels = templates.shape
    n_shifts = 2 * max_shift + 1
    bank = np.zeros((n_units, n_shifts, length + 2 * max_shift, n_channels), dtype=np.float32)
    for offset in range(n_shifts):
        bank[:, offset, offset:offset + length, :] = templates
    return np.ascontiguousarray(bank.reshape(n_units * n_shifts, -1))


def match_block(waves, channels, candidates, bank, energy, templates, quality_channels, cfg):
    waves -= waves.mean(axis=1, keepdims=True)
    count = len(waves)
    max_shift = cfg['max_shift']
    num_shifts = 2 * max_shift + 1
    local = np.ascontiguousarray(waves[:, :, channels]).reshape(count, -1)
    dots = (local @ bank.T).reshape(count, len(candidates), num_shifts)
    scale = np.clip(dots / energy, cfg['min_amplitude'], cfg['max_amplitude'])
    gains = scale * (2 * dots - scale * energy)
    # Gains from competing templates are measured on identical samples/channels.
    best_gains = gains.max(axis=2)
    which = best_gains.argmax(axis=1)
    rows = np.arange(count)
    best = best_gains[rows, which].copy()
    offsets = gains[rows, which].argmax(axis=1)
    best_gains[rows, which] = -np.inf
    second = np.maximum(0., best_gains.max(axis=1))  # includes the noise-only model
    margin = best - second
    passed = (best > 0) & (margin >= np.maximum(cfg['min_relative_gain_margin'] * best, cfg['min_gain_margin']))
    units = candidates[which]
    length = templates.shape[1]
    for unit in np.unique(units[passed]):
        selected = np.flatnonzero(passed & (units == unit))
        strong = quality_channels[unit]
        window_indices = offsets[selected, None] + np.arange(length)
        values = waves[selected[:, None, None], window_indices[:, :, None], strong[None, None, :]]
        values -= values.mean(axis=1, keepdims=True)
        values = values.reshape(len(selected), -1)
        ref = np.ascontiguousarray(templates[unit][:, strong]).ravel()
        norm2 = max(float(ref @ ref), 1e-10)
        dot = values @ ref
        amplitude = dot / norm2
        signal = np.maximum(np.sum(values * values, axis=1) - values.shape[1], .25 * norm2)
        coherence = dot / np.sqrt(signal * norm2)
        passed[selected] = ((amplitude >= cfg['min_amplitude']) & (amplitude <= cfg['max_amplitude']) &
                            (coherence >= cfg['min_coherence']))
    return units, passed, margin


def recover(events, stats, quality, cache, patches, partitions, cfg):
    samples = events['samples']
    original_labels, original_keep = events['labels'], events['keep']
    anchor_units = np.asarray(quality['anchor_local_units'])
    anchor_rows = np.searchsorted(stats['units'], anchor_units)
    np.testing.assert_array_equal(stats['units'][anchor_rows], anchor_units)
    templates = stats['templates'][anchor_rows]
    quality_channels = stats['quality_channels'][anchor_rows]
    main_channels = stats['main_channels'][anchor_rows]
    local_units, first = np.unique(events['local_labels'], return_index=True)
    anchor_patches = events['patches'][first[np.searchsorted(local_units, anchor_units)]]
    labels = original_labels.copy()
    keep = original_keep.copy()
    priority = np.zeros(len(samples), np.float32)
    eligible = original_labels < 0
    half_length = templates.shape[1] // 2 + cfg['max_shift']
    for patch_id, (channels, owners) in enumerate(patches):
        ids = np.flatnonzero(eligible & (events['patches'] == patch_id))
        spatial = np.isin(main_channels, channels) | np.isin(quality_channels, owners).any(axis=1)
        same_partition = np.array([partitions[int(other)] == partitions[patch_id] for other in anchor_patches])
        candidates = np.flatnonzero(spatial & same_partition)
        if not len(ids) or not len(candidates):
            continue
        support = np.union1d(channels, quality_channels[candidates].ravel())
        local_templates = np.ascontiguousarray(templates[candidates][:, :, support])
        bank = shifted_bank(local_templates, cfg['max_shift'])
        energy = np.maximum(np.sum(local_templates ** 2, axis=(1, 2)), 1e-10)[None, :, None]
        for start in range(0, len(ids), cfg['block_size']):
            block = ids[start:start + cfg['block_size']]
            waves = cache.windows(samples[block], half_length, half_length, scaled=True)
            units, passed, margin = match_block(waves, support, candidates, bank, energy,
                                               templates, quality_channels, cfg)
            labels[block[passed]] = units[passed]
            priority[block[passed]] = margin[passed]
    proposed = np.flatnonzero(eligible & (labels >= 0))
    # Existing spikes take priority; only additional spikes compete with one another.
    radius = cfg['refractory_samples']
    for unit in np.unique(labels[proposed]):
        ids = proposed[labels[proposed] == unit]
        old_times = np.sort(samples[original_keep & (original_labels == unit)])
        left = np.searchsorted(old_times, samples[ids] - radius, side='left')
        right = np.searchsorted(old_times, samples[ids] + radius, side='right')
        ids = ids[left == right]
        keep[ids] = v.b.within_unit_keep(samples[ids], priority[ids], labels[ids], radius)
    added = np.flatnonzero(keep & ~original_keep)
    labels[eligible & ~keep] = -1
    np.testing.assert_array_equal(labels[original_keep], original_labels[original_keep])
    assert keep[original_keep].all() and (original_labels[added] < 0).all()
    return labels, keep, added, len(proposed)


def predict(case, out):
    folder = FROZEN / case
    frozen = load_json(folder / 'result.json')
    with np.load(folder / 'events.npz') as data:
        events = dict(data)
    with np.load(folder / 'statistics.npz') as data:
        stats = dict(data)
    audit = frozen['audit']
    assert audit['parameters']['components'] == 10 and audit['parameters']['detection_threshold'] == .139
    assert (events['scores'] >= np.float32(.139)).all()
    rec = v.si.load(v.dataset_path(case) / 'recording')
    loc, patches = v.b.local_neighborhoods(rec, mode='dense')
    partitions = v.b.patch_partition_keys(rec, patches)
    for (channels, owners), stored in zip(patches, audit['neighborhoods'], strict=True):
        np.testing.assert_array_equal(channels, stored['channels'])
        np.testing.assert_array_equal(owners, stored['owners'])
    fs = rec.get_sampling_frequency()
    assert fs == 30000 and audit['config']['refractory_samples'] == PARAMETERS['refractory_samples']
    base = v.sorting_from_events(events['samples'], events['labels'], events['keep'], fs)
    assert v.b.sorting_digest(base) == frozen['output_digest']
    begin = perf_counter()
    cache = merged.PhysicalCache(ROOT / 'gmm_benchmark' / case / 'physical.npy', fs)
    cache_seconds = perf_counter() - begin
    seconds = []
    earlier = None
    try:
        for repeat in range(3):
            begin = perf_counter()
            labels, keep, added, proposals = recover(events, stats, audit['quality_merge'], cache,
                                                    patches, partitions, PARAMETERS)
            seconds.append(perf_counter() - begin)
            digest = v.b.sorting_digest(v.sorting_from_events(events['samples'], labels, keep, fs))
            assert earlier is None or digest == earlier
            earlier = digest
    finally:
        cache.close()
    np.savez_compressed(out / f'{case}_additions.npz', frozen_event_index=added, samples=events['samples'][added],
                        output_unit=labels[added], local_unit=events['local_labels'][added])
    result = dict(added=len(added), proposed=proposals, rejected_pool=int((events['labels'] < 0).sum()),
                  sorting_digest=digest, previous_digest=frozen['output_digest'], stage_seconds=seconds,
                  recompute_noise_scales_seconds=cache_seconds, input_hashes={key:v.b.digest_file(folder / key)
                  for key in ('events.npz', 'statistics.npz', 'result.json')})
    print(f'{case} predicted {len(added)} additional events, pass time {np.median(seconds):.3f}s', flush=True)
    return result


def time_only_matches(truth, predicted):
    """Maximum one-to-one time matches with labels ignored, at ±12 samples."""
    i = j = matched = 0
    while i < len(truth) and j < len(predicted):
        if truth[i] < predicted[j] - 12:
            i += 1
        elif predicted[j] < truth[i] - 12:
            j += 1
        else:
            i += 1
            j += 1
            matched += 1
    return matched


def evaluate(case, out, record):
    import vanillasort_k15_20261204 as metrics
    with np.load(FROZEN / case / 'events.npz') as arrays:
        events = dict(arrays)
    with np.load(out / f'{case}_additions.npz') as arrays:
        extra = dict(arrays)
    gt = v.si.load(v.dataset_path(case) / 'ground_truth')
    gt_samples = gt.to_spike_vector()['sample_index']
    record['time_only_max_matches'] = dict(post_nms=time_only_matches(gt_samples, events['samples']),
        baseline_kept=time_only_matches(gt_samples, events['samples'][events['keep']]))
    for mode in ('previous', 'plus_template_fit'):
        if mode == 'plus_template_fit':
            ids = extra['frozen_event_index']
            events['labels'][ids] = extra['output_unit']
            events['keep'][ids] = True
        sorting = v.sorting_from_events(events['samples'], events['labels'], events['keep'], gt.get_sampling_frequency())
        assert v.b.sorting_digest(sorting) == record['previous_digest' if mode == 'previous' else 'sorting_digest']
        accuracy, agreement = v.b.evaluate(gt, sorting)
        high = metrics.evaluate_snr(case, sorting, accuracy, agreement)
        rows, cols = linear_sum_assignment(-agreement)
        record[mode] = dict(accuracy=accuracy, snr_ge3=high, matched_ids=list(zip(gt.unit_ids[rows], sorting.unit_ids[cols])))
        print(f"{case} {mode} P={accuracy['precision']:.6f} R={accuracy['recall']:.6f} F1={accuracy['f1']:.6f} high={high['macro_f1']:.6f}", flush=True)
    previous, newer = record['previous']['accuracy'], record['plus_template_fit']['accuracy']
    assert newer['spikes'] - previous['spikes'] == record['added'] and newer['units'] == previous['units']
    record['delta_tp'] = newer['matched_tp'] - previous['matched_tp']
    record['delta_fp'] = record['added'] - record['delta_tp']
    record['assignment_identical'] = record['previous']['matched_ids'] == record['plus_template_fit']['matched_ids']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=HERE / 'replay')
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=False)
    v.b.write_json(out / 'protocol.json', dict(cases=CASES, parameters=PARAMETERS, source_sha256=v.b.digest_file(__file__),
        baseline='verified final merge, K=10, dense, threshold .139',
        population='Only already detected, post-cross-NMS label=-1 candidates. Prior output times and unit IDs are frozen.',
        evaluation='Freeze both predictions before GT access. Hungarian on Jaccard at ±0.4 ms, all output in F1 denominator. SNR>=3 uses canonical GT SNR with all-GT correspondence fixed.',
        time_scope='Three warm-cache CPU replays using 8 numerical threads; includes waveform reads, fitting, duplicate suppression. Previously measured front end and recomputation of shared channel scales excluded.'))
    with threadpool_limits(limits=8):
        records = {case: predict(case, out) for case in CASES}
        for case in CASES:
            evaluate(case, out, records[case])
    v.b.write_json(out / 'results.json', records)


if __name__ == '__main__':
    main()
