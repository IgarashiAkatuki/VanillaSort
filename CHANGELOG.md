# Changelog

## 0.3.0 — 2026-12-13

### Added and changed

- Integrate the complete 4-stage drift-aware multichannel sorting engine
  (`vanillasort.engine`) as the default full-recording pipeline in
  `vanillasort.sort()` and `vanillasort.sort_recording()`:
  - **Stage 1 (`frontend.py`)**: Pipelined GIL-free Numba blind non-rigid motion
    estimation, streaming asynchronous `StreamingColumnCache`, neural detector
    (`fp32_ref` + `flash2-packed`) + physical SNR gate + duration-invariant
    `huidu_mode="auto"` (`HybridHuidu32` / `FastHuidu32Fused`) with overlapped
    CPU snippet preparation, zero-IPC ThreadPool local GMM (`gmm_fit_cap=16000`),
    fragment-aware local merge, drift tracking, adaptive prefetch for large
    probes, and overlapped GPU spatial whitening.
  - **Stage 2 (`voltage_engine.py`)**: Whitened pre-curation (`curation_mode="whitened"`)
    eliminating redundant raw-voltage curation passes, followed by 2-pass
    drift-aware bump-bracketing whitened voltage template matching.
  - **Stage 3 (`topology.py`)**: Single-pass unified structural cleanup
    (grid split, coincidences, fragment joins, noise pruning with unfitted
    wingless pruning, refractory/spatial split, and adaptive fragment links).
  - **Stage 4 (`scoring.py`, `residual_discover.py`)**: GPU calibrated event
    scoring (`configs/small_weights.npz`, 5.5 KB pure float32 weights) with
    clean-unit trim budget conservation and residual weak-unit discovery.
- Add `pipeline={"auto", "full", "local"}` and `engine_kwargs` to
  `vanillasort.sort()`, plus `vanillasort.sort_recording()` for direct access to
  the full engine and detailed stage audits.
- Bundle `configs/small_weights.npz` and optional Windows SM120
  `local_flash_sm120.cubin` in package data, and declare `numba>=0.59` and
  `tqdm>=4.65` in `pyproject.toml`.

### Performance

Across 12 synthetic 600-second drifting recordings (6 × 128ch + 6 × 256ch with
random background noise and rigid/non-rigid drift, mean 274.2 GT units):

- **Accuracy**: `Micro F1 = 0.9343`, `Macro F1 = 0.9024`, `SNR ≥ 3 F1 = 0.9684`,
  `SNR 3–6 F1 = 0.8504`, `Precision = 0.9443`, `Recall = 0.9246`,
  `Well-Detected (SNR ≥ 3) = 94.0%`, mean output `286.0` units (`1.04× GT`).
- **Comparison vs Kilosort4** (`6/5` and `5/4`, all 12 cases): wins **12/12**
  simultaneously on Precision (`+15.5` / `+25.8 pp`), Recall (`+5.2` / `+2.7 pp`),
  Micro F1 (`+10.5` / `+15.7 pp`), Macro F1 (`+4.8` / `+2.6 pp`), and SNR ≥ 3
  (`+4.6` / `+2.9 pp`), plus `+15.8` / `+4.9 pp` on weak drifting SNR 3–6 units.
- **Runtime**: mean `681.3 s` (128ch × 600s) and `1522.5 s` (256ch × 600s) on
  RTX 5080, `1.19×` faster overall (`1.23×` on 256ch) than the prior unrefactored
  multichannel baseline.

### Compatibility

- Standard 30 kHz multichannel recordings (>= 1 s) using the published pretrained
  weights automatically run the full 4-stage engine via `vanillasort.sort()` and
  SpikeInterface `run_sorter("vanillasort", ...)`.
- Legacy local-patch options (`gate_fn`, `target_units`, `postprocessing`,
  `enable_gate=False`, `neighborhood_mode="cover"`, non-30 kHz sampling rates,
  or custom tiny test models) continue to work through `pipeline="auto"` or
  explicit `pipeline="local"`.
- Top-level `import vanillasort` remains lazy (does not eagerly import `torch`,
  `huggingface_hub`, or `numba`).
- Model checkpoints remain unchanged (`hybrid-janelia-2026.09`, pinned Hugging
  Face revision with SHA-256 verification and offline `model_path` support).
  On non-SM120 GPUs, Linux/macOS, or CPU, detector attention automatically falls
  back to the standard PyTorch implementation.

### Validation

- `ruff check src tests` passes with zero errors; static and runtime audits
  confirm zero external path or module dependencies.
- `pytest tests` passes all 19 package tests (1 optional wrapper test skipped
  when the updated SpikeInterface wrapper is absent).
- Hermetic end-to-end verification confirms 100% spike-for-spike SHA-256
  bit-exact parity against the reference `refactor_v4_par` implementation on
  both dense 64ch (`held_64_u100_p10`, 95 units / 47,739 spikes) and strong
  non-rigid drifting 128ch (`drift_128_c04`, 171 units / 80,309 spikes)
  recordings, with silent `verbose=False` execution and bit-exact
  `output_folder` reload.

## 0.2.2 — 2026-10-20

### Changed

- Preserve the input recording's sampling frequency instead of rejecting rates
  other than 30 kHz. Filtering uses that frequency, with no implicit resampling;
  sample indices and the saved sorting retain the original clock.
- Maintain the [SpikeInterface parameter guide](docs/spikeinterface.md) and
  wrapper-specific regression tests in this repository. SpikeInterface retains
  its common sorter suite and links to this guide. Document all 17 serializable
  wrapper parameters, fixed-K policies, and direct Python gate callbacks.
- Align the English and Chinese READMEs with multichannel input and link the
  integration guide from both.

### Compatibility

Existing 30 kHz calls retain their preprocessing, model weights, and defaults.
Input sampling frequencies must be finite and positive, and the filter cutoffs
must fit below the Nyquist frequency. Waveform windows and refractory distances
remain measured in samples. Custom `gate_fn` callbacks still require the direct
Python API; serializable controls use the updated SpikeInterface wrapper.

### Validation

The package and wrapper integration suite passes all 21 tests, including
20/25/30 kHz result round trips and 25 kHz multichannel input. With the public
SpikeInterface distribution, 18 package tests pass and the optional wrapper
module skips when that wrapper is unavailable. The installed wheel passes the
same checks. Wheel and source distribution metadata pass `twine check --strict`;
the source distribution includes the relocated guide and tests, and neither
archive contains pretrained weights. The pinned-model CPU self-test produces
447 accepted detections and 446 sorted events.

## 0.2.1 — 2026-10-19

Release the detector-gating and fixed-K postprocessing changes from
[`9eaa1a7`](https://github.com/IgarashiAkatuki/VanillaSort/commit/9eaa1a761e118ce5db3603772e7ce6b435ba04b7).

### Added and changed

- Expose detector selection settings in `vanillasort.sort()`: `enable_gate`,
  `threshold`, `direct_keep`, `primary_snr`, `secondary_snr`, and
  `min_secondary_channels`. Add corresponding CLI flags, including `--no-gate`.
  Omitted thresholds retain the loaded model's defaults. Disabling the SNR gate
  retains score thresholding, peak/NMS selection, and channel ownership checks.
- Add Python `gate_fn(context)` callbacks through the independent
  [gating utility](src/vanillasort/gating.py). A custom gate replaces the built-in
  SNR and direct-acceptance rule after score thresholding. `GateContext` provides
  read-only candidate arrays and channel/segment metadata; callbacks must return
  a boolean keep mask. Empty inputs skip the callback, invalid masks fail
  explicitly, and callback exceptions propagate to the caller.
- Add the standalone [fixed-K utility](src/vanillasort/postprocessing.py) and
  optional `target_units`/`postprocessing` arguments to the recording API. Merge
  local clusters after cross-neighborhood event deduplication, using common-channel
  waveforms. `components` remains the GMM size per neighborhood; `target_units`
  constrains nonempty output units per segment, with separate identities across
  segments.
- Handle missing reliable anchors, empty detections, degenerate templates,
  input noise labels, invalid inputs, and K=1 in fixed-K postprocessing.
  Insufficient reliable anchors raise `InsufficientAnchorsError` with diagnostics
  by default. `on_shortfall="return_available"` explicitly permits fewer units;
  `anchor_policy="supplement"` permits observed weak/duplicate clusters and marks
  degraded results. Missing units are never fabricated, and events are
  deduplicated within each output unit.
- Add opt-in `neighborhood_mode="cover"` to reduce repeated full-record detector
  passes using a covering subset of nearest-four neighborhoods. Every channel
  remains an input and owns exactly one patch, respecting group/shank boundaries.
  Keep `"dense"` as the default: sparser contexts reduced sorting accuracy in
  validation recordings despite reducing detector runtime.
- Save resolved gate settings, selection counts, gating time, and fixed-K
  diagnostics in run outputs. Expose gate settings and postprocessing diagnostics
  as sorting annotations, and save per-segment postprocessing arrays/JSON when an
  output folder is supplied. Preserve the model configuration; custom callback
  logs contain the callable name, so reproduction also requires its code and
  captured parameters. Document the new options and examples in both READMEs.

### Compatibility

Existing calls retain their default gate, thresholds, dense neighborhoods, and
disabled fixed-K postprocessing. `threshold` and `direct_keep` are independent:
when `threshold >= direct_keep`, every eligible event bypasses the built-in SNR
check. Custom functions require `enable_gate=True` and are available through the
Python API only. SpikeInterface `run_sorter()` wrappers must expose the new API
options separately before forwarding them.

### Validation

All 16 tests pass against both the source and installed wheel, covering
inference, gating, fixed-K postprocessing, and probe coverage. The wheel and
source distribution pass `twine check --strict` and contain no pretrained
weights. A CPU self-test with the pinned models produces 447 accepted detections
and 446 sorted events.

Development regression checks with real checkpoints showed that default
inference and an equivalent custom gate matched the frozen 0.2.0 arrays exactly.
An eight-channel,
60-second run with `threshold=0.139`, gating disabled, and `target_units=10`
matched the previous output exactly: 10 units and 6,526 spikes. These are
regression checks, not a general accuracy or runtime guarantee.

## 0.2.0 — 2026-10-18

- Unify research development and the Python package on `main`, retaining the
  `src/vanillasort/` layout, public `sort()` API, CLI, and pinned model downloads.
- Evaluate long rotary-detector inference with local attention tiles. The
  receptive field, checkpoint format, and training path are preserved.
- Report detection and embedding progress, neighborhood counters, and per-stage
  timings in `run.json`.
- Use up to eight PyTorch CPU threads for API sorting, respecting and restoring
  the caller's limit. Reuse reduced CUDA batch sizes across neighborhoods.
- Update bilingual documentation and add a reusable SpikeInterface reproduction
  script and [profiling report](docs/performance-pr4832.md).

On one complete 60-second, four-channel neighborhood, measured CPU runtime fell
from 96.31 s to 54.12 s with two threads, and to 33.27 s with eight threads.
Spike times, labels, and features matched exactly; detector scores differed by
at most 1.20e-7. The report records the hardware, conditions, and partial
64-channel verification. CUDA performance was not measured.

## 0.1.0 — 2026-10-06

Initial PyPI release with the SpikeInterface recording API, command-line
inference, and SHA-256-verified pretrained checkpoints cached from Hugging Face.
