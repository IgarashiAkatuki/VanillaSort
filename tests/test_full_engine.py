"""Contract tests for the full sorter without model downloads or a GPU."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from spikeinterface.core import NumpyRecording

import vanillasort as vs
from vanillasort import checkpoints
from vanillasort.engine import adapter, sorter
from vanillasort.engine.buffers import alloc_zca_buffer, temporary_buffers
from vanillasort.engine.denoising import _HuiduChannelMap
from vanillasort.engine.settings import SortResult


def test_full_api_and_segment_identity(tmp_path, monkeypatch):
    geometry = [[0, 0], [20, 0], [0, 20], [20, 20]]
    traces = [np.full((30000, 4), i, dtype="int16") for i in range(3)]
    rec = NumpyRecording(traces, 30000, channel_ids=["a", "b", "c", "d"])
    rec.set_dummy_probe_from_locations(np.asarray(geometry))
    rec.set_channel_gains([1, 2, 1, 2])
    rec.set_channel_offsets([0, 0, 0, 0])
    model = checkpoints.load_config()
    monkeypatch.setattr(checkpoints, "resolve_model", lambda *_: (model, {"version": "fixture"}))
    monkeypatch.setattr(adapter, "resolve_model", checkpoints.resolve_model)

    def simulate(source, cfg, weights, *, teacher_batch):
        assert weights is model and teacher_batch == 128
        assert cfg.seed == 42 and not cfg.verbose
        i = int(source.read(0, 1)[0, 0])
        assert source.read(10, 11)[0, 1] == i * 2
        n = int(i != 2)
        return SortResult(
            spike_times=np.array([104, 521], dtype="int64")[: 2 * n],
            spike_labels=np.zeros(2 * n, dtype="int32"),
            spike_amplitudes=np.ones(2 * n, dtype="float32"),
            unit_ids=np.arange(n, dtype="int32"),
            templates=np.zeros((n, 41, 4), dtype="float32"),
            template_channels=np.zeros((n, 4), dtype="int32"),
            template_norms=np.zeros(n, dtype="float32"),
            unit_channels=np.full(n, i, dtype="int32"),
            timings={"wall_s": 1.0},
            diagnostics={"scores": np.array([np.nan])},
        )

    monkeypatch.setattr(sorter, "run_sorter", simulate)
    output = tmp_path / "out"
    result = vs.sort(rec, output, device="cpu", verbose=False, seed=42)
    assert result.get_num_segments() == 3
    assert result.unit_ids.tolist() == [0, 1]
    assert result.get_property("main_channel_id").tolist() == ["a", "b"]
    assert result.get_unit_spike_train(1, segment_index=1).tolist() == [104, 521]
    assert not result.get_unit_spike_train(1, segment_index=0).size
    assert not result.get_unit_spike_train(0, segment_index=2).size
    with np.load(output / "events.npz") as events:
        assert events["unit_id"].tolist() == events["segment_index"].tolist() == [0, 0, 1, 1]
    audits = json.loads((output / "run.json").read_text())["audits"]
    assert len(audits) == 3 and audits[0]["scores"] == [None]
    assert not list(output.glob("vs_work_*"))

    sorting, audit, decisions, ledger, additions = vs.sort_recording(
        rec.select_segments([0]), tmp_path, device="cpu", gmm_seed=42
    )
    assert sorting.get_property("main_channel_id").tolist() == ["a"]
    assert audit["engine"] == "six_stage"
    assert ledger[0]["sample"].tolist() == sorting.get_unit_spike_train(0).tolist()
    assert set(decisions) == {"confirmed", "residual", "group_review"}
    assert additions == {}
    assert adapter._uses_classic(rec, {"stage_workers": 1})
    assert adapter._uses_classic(rec, {"detector_mode": "fp32_ref"})


def test_huidurep_preserves_physical_electrodes():
    for channels in range(4, 12):
        layout = _HuiduChannelMap(channels, 11, torch.device("cpu"))
        x = torch.arange(channels, dtype=torch.float32).reshape(1, 1, channels)
        expanded = layout.expand(x)
        assert expanded.shape[-1] == 11
        if channels == 4:
            assert expanded.flatten().tolist() == [0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]
        torch.testing.assert_close(layout.restore(expanded), x)


def test_failed_segment_releases_only_its_buffers(tmp_path):
    sentinel = tmp_path / "keep.bin"
    sentinel.touch()
    with pytest.raises(RuntimeError, match="interrupted"):
        with temporary_buffers(tmp_path):
            buffer, path, _ = alloc_zca_buffer(8, 4, force_f16=True, ram_f16_limit_gb=0)
            assert Path(path).is_file()
            assert buffer.shape == (8, 4)
            raise RuntimeError("interrupted")
    assert list(tmp_path.iterdir()) == [sentinel]


def test_cpu_subtraction_cannot_change_whitened_traces():
    from vanillasort.engine.buffers import slice_to_gpu_f32
    from vanillasort.engine.streaming import zca_blocks

    device = torch.device("cpu")
    signal = np.arange(48, dtype=np.float32).reshape(12, 4)
    original = signal.copy()
    with zca_blocks(signal, [(0, 8), (4, 12)], "verify_p1", device=device) as blocks:
        next(blocks).zero_()
        np.testing.assert_array_equal(next(blocks).numpy(), original[4:])
    slice_to_gpu_f32(signal, 2, 10, device).zero_()
    np.testing.assert_array_equal(signal, original)


def test_self_test_roundtrip_and_missing_dependency(monkeypatch, capsys):
    from vanillasort import diagnostics

    monkeypatch.setattr(checkpoints, "resolve_model", lambda *_: (checkpoints.load_config(), {"version": "fixture"}))
    calls = []

    def simulate(source, cfg, weights, *, teacher_batch):
        calls.append((source.samples, source.channels, cfg.device))
        stages = ("s1_zca_s", "s2_detect_s", "s3_huidu_ft_s", "s4_huidu_denoise_s", "s5_cluster_s", "s6_post_s")
        return SortResult(
            spike_times=np.array([100, 700]),
            spike_labels=np.zeros(2, dtype="int32"),
            spike_amplitudes=np.ones(2, dtype="float32"),
            unit_ids=np.array([0]),
            templates=np.zeros((1, 41, 4), dtype="float32"),
            template_channels=np.arange(4)[None, :],
            template_norms=np.ones(1),
            unit_channels=np.array([0]),
            timings=dict.fromkeys((*stages, "wall_s"), 0.1),
        )

    monkeypatch.setattr(sorter, "run_sorter", simulate)
    report = vs.self_test(device="cpu", verbose=False)
    assert report["ok"] and report["engine"] == "six_stage"
    assert (report["units"], report["spikes"]) == (1, 2)
    assert len(report["dependencies"]) > 0
    assert capsys.readouterr().out == ""

    original = diagnostics.import_module

    def missing_faiss(name):
        if name == "faiss":
            raise ImportError("unavailable")
        return original(name)

    monkeypatch.setattr(diagnostics, "import_module", missing_faiss)
    with pytest.raises(RuntimeError, match="faiss-cpu"):
        vs.self_test(verbose=False)
    assert calls == [(60000, 4, "cpu")]
