"""Recording-level electrode geometry preset and detector gate selector."""
from __future__ import annotations

import inspect
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from vanillasort.engine._legacy import vanillasort_curation as release
from vanillasort.engine._legacy import vanillasort_voltage as voltage

FS = 30000
DEFAULT_GATE = dict(base=0.039, direct=0.045, primary=3.0, secondary=2.0)
ARMS = {
    "release": {
        "gate": {"base": 0.039, "direct": 0.045, "primary": 3.0, "secondary": 2.0},
        "support": 2,
        "layout": "cover",
    },
    "frozen_dense_calibration": {
        "gate": {
            "base": 0.06,
            "direct": 0.48,
            "primary": 2.6319768834114075,
            "secondary": 1.8315375149250028,
        },
        "support": 2,
        "layout": "cover",
    },
}


def geometry(recording):
    fast = release.preset.fast
    coords, patches = fast.b.local_neighborhoods(recording, mode="dense")
    keys = fast.b.patch_partition_keys(recording, patches)
    stats = []
    for key in dict.fromkeys(keys):
        used = np.unique(np.concatenate([owners for (_, owners), k in zip(patches, keys) if k == key]))
        distance = cKDTree(coords[used]).query(coords[used], k=4)[0]
        a, b_dist = np.median(distance[:, [1, 3]], axis=0)
        stats.append(dict(group=list(key), channels=len(used), nearest_um=float(a), third_um=float(b_dist)))
    dense = all(max(abs(s["nearest_um"] - 10), abs(s["third_um"] - 10)) <= 0.5 for s in stats)
    return stats, dense


def sort_with_gate(recording, work_folder, gate, *, device="cuda"):
    """Run residual-curation release with the four supplied gate settings."""
    from vanillasort.engine._legacy import vanillasort_curation as release

    if (
        set(gate) != set(DEFAULT_GATE)
        or not 0 <= gate["base"] <= gate["direct"] <= 1
        or min(gate["primary"], gate["secondary"]) < 0
    ):
        raise ValueError("Invalid detector gate.")

    def backend(fraction):
        private=release.sorting_backend(fraction)
        code = inspect.getsource(release.preset.sort_recording)
        changes = {
            "config['profiles']['d1']['base_threshold']=.039": "config['profiles']['d1']['base_threshold']=gate['base']",
            "assert config['profiles']['d1']['direct_keep']==.045": (
                "config['profiles']['d1']['direct_keep']=gate['direct']\n"
                "        config['primary_snr']=gate['primary']\n"
                "        config['secondary_snr']=gate['secondary']"
            ),
            "audit['threshold']==.039 and audit['direct_keep']==.045": (
                "audit['threshold']==gate['base'] and audit['direct_keep']==gate['direct'] "
                "and audit['primary_snr']==gate['primary'] and audit['secondary_snr']==gate['secondary']"
            ),
            "detection_threshold=.039,components=10": "detection_threshold=gate['base'],components=10",
            "sorting.annotate(detector_threshold=.039,": "sorting.annotate(detector_threshold=gate['base'],",
        }
        for before, after in changes.items():
            if code.count(before) != 1:
                raise RuntimeError("The installed preset no longer matches the gate adapter: " + before)
            code = code.replace(before, after)
        space = {**private.__globals__, "gate": gate.copy()}
        exec(compile(code, "<isolated FP32 gate preset>", "exec"), space)
        return space["sort_recording"]

    run = release.preset.clone(release.sort_recording, {**vars(release), "sorting_backend": backend})
    return run(recording, work_folder, device=device, drift_fraction=0.30)


prior = SimpleNamespace(sort_with_gate=sort_with_gate, DEFAULT=DEFAULT_GATE)
fixed_settings = SimpleNamespace(FS=FS, ARMS=ARMS, voltage=voltage, prior=prior)


def select_gate(recording):
    """Choose one fixed gate from the measured spacing on each shank."""
    physical_groups = fixed_settings.voltage.release.motion_backend.channel_groups(recording)
    if len(physical_groups) > 1:
        group_ids = np.empty(recording.get_num_channels(), dtype=np.intp)
        for group_id, channels in enumerate(physical_groups):
            group_ids[channels] = group_id
        recording = recording.select_channels(recording.channel_ids)
        recording.set_channel_groups(group_ids)
    shanks, dense = geometry(recording)
    name = "frozen_dense_calibration" if dense else "release"
    preset = "dense_10um" if dense else "general"
    gate = fixed_settings.ARMS[name]["gate"].copy()
    pitch20 = bool(shanks) and all(abs(s["nearest_um"] - 20.0) <= 0.5 for s in shanks)
    if pitch20:
        gate["base"] = 0.044
    return {
        "policy": "fixed_by_density",
        "preset": preset,
        "threshold_preset": "20um" if pitch20 else preset,
        "gate": gate,
        "shanks": shanks,
        "local_noise_adjustment": False,
    }


def sort_recording(recording, work_folder, *, device="cuda", passes=3):
    """Return the sorting, audit, curation decisions, event ledger and additions."""
    if not isinstance(passes, int) or passes < 1:
        raise ValueError("passes must be a positive integer")
    folder = Path(work_folder)
    folder.mkdir(parents=True, exist_ok=True)
    choice = select_gate(recording)
    gate = choice["gate"]
    seed, audit, decisions, ledger, additions = fixed_settings.prior.sort_with_gate(
        recording, folder, gate, device=device
    )
    expected = {
        "mode": "snr",
        "threshold": gate["base"],
        "direct_keep": gate["direct"],
        "primary_snr": gate["primary"],
        "secondary_snr": gate["secondary"],
        "min_secondary_channels": 1,
    }
    if not audit["gate_calls"] or any(
        call[key] != value for call in audit["gate_calls"] for key, value in expected.items()
    ):
        raise RuntimeError("The detector applied different settings from the selected geometry preset.")
    sorting, refinement = fixed_settings.voltage.refine_sorting(recording, seed, folder, passes=passes)
    sorting.annotate(
        detector_gate_policy=choice["policy"],
        detector_gate_preset=choice["preset"],
        detector_threshold=gate["base"],
        detector_gate=gate.copy(),
    )
    audit.update(density_gate=choice, voltage_refinement=refinement)
    return sorting, audit, decisions, ledger, additions
