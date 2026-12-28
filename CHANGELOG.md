# Changelog

## 0.4.0 Vanilla Chocolate — 2026-12-28

The full-recording sorter now uses the six-stage engine evaluated with the
`2026-12-27-log-rate` configuration. The public Python entry points keep their
0.3.0 signatures.

### Added

- Run `vanillasort.self_test()` to check imports, model loading, six-stage
  sorting and output round trips on a built-in two-second recording.
- Estimate drift, distill a detector from VanillaDet, adapt HuiduRep to each
  recording, denoise waveforms, discover local templates and match spikes to
  static or drift-specific template banks.
- Verify first-pass events, split and merge units, and selectively rematch
  units and their competitors. Search residuals for weak units, refine spike
  assignments, reject artifacts and consolidate compatible fragments.
- Support 4–10 physical channels in HuiduRep by repeating channels for its
  11-slot input and combining replicas after decoding.
- Organize the six-stage implementation into 42 sibling modules. See the
  [module index](docs/modules.md) for entry points and responsibilities.

### Upgrading from 0.3.0

- With standard weights, `pipeline="auto"` uses the new full engine for 30 kHz
  recordings with at least four channels and at least one second per segment.
  Local-only settings still select the patch workflow. Classic-only full-engine
  options still invoke the earlier implementation.
- Keep `sort_recording`'s five return values. For the six-stage path, the ledger
  describes emitted spikes and its weights are fitted amplitudes. Diagnostics
  and decisions reflect the stages used. Check `audits[0].engine` in `run.json`
  for `six_stage`.
- Retain the default seed of 0, the existing CLI and the pinned model files.
  Pass `seed=42` to `sort` or `gmm_seed=42` to `sort_recording` to reproduce
  the evaluated seed.
- Add `faiss-cpu>=1.8` for nearest-neighbor search on both CPU and CUDA setups.

### Fixed

- Isolate CPU working blocks before in-place spike subtraction. Verification
  and residual recovery now leave the original whitened traces intact.
- Preserve segment boundaries, including trailing empty segments, and assign
  distinct unit IDs across independently sorted segments. Keep the physical
  electrode IDs in `main_channel_id`.
- Restore NumPy and PyTorch random state and release temporary file-backed
  buffers when a full-engine run exits.

### Validation

Three full recordings (one tetrode, one static 16-channel recording and one
drifting 16-channel recording) reproduced the archived sample indices, spike
labels and unit IDs for all 345,753 events. Separately, 64 archived outputs
spanning 4–384 channels passed the SpikeInterface conversion checks. The
64-recording check used existing results and did not rerun sorting.

## 0.3.0 — 2026-12-13

Major release upgrading VanillaSort from the `v0.2.2` local four-channel patch
pipeline to a complete end-to-end, drift-aware multichannel spike sorting engine
(`vanillasort.engine`), while keeping full compatibility with the existing
local-patch workflow, CLI, and pretrained model checkpoints.

### Added

- **End-to-end 4-stage drift-aware multichannel engine (`vanillasort.engine`)**:
  - **Stage 1 — Motion estimation, neural front-end & local clustering
    (`motion_field.py`, `frontend.py`, `nn_engines.py`, `stage3_merge.py`,
    `signal_kernels.py`)**:
    - Blind rigid and statistically-gated multi-band non-rigid depth motion
      estimation using edge-preserving Cauchy-IRLS temporal regularization and
      probe-pitch bilateral smoothing (handling both abrupt step bumps and
      gradual non-rigid drift without ground truth), adaptive `1 s`/`2 s` time
      binning, half-split cross-validation with automatic rigid fallback, and
      geometry-scaled lag ceilings.
    - Pipelined 1-reader + multi-thread GIL-free Numba localization
      (`fast_localize_pipelined`), Kriging spatial registration, and
      RAM-budgeted asynchronous `StreamingColumnCache` with adaptive prefetching
      for large probes (64–384+ channels).
    - High-throughput VanillaDet detection with double-buffered GPU execution,
      background Numba peak finding, and optional packed FP32 local
      FlashAttention (`flash2-packed` with bundled Windows SM120
      `local_flash_sm120.cubin` and automatic PyTorch fallback).
    - Duration-invariant HuiduRep embedding (`huidu_mode="auto"`, combining
      `HybridHuidu32` and pure-IEEE-FP32 `FastHuidu32Fused` CUDA Graphs with
      fused Tile-16 attention) overlapped with CPU snippet preparation.
    - Zero-IPC multi-threaded local GMM clustering with deterministic strided
      subsample fitting (`gmm_fit_cap=16000`) and exact full-event prediction,
      channel-count-invariant fragment-aware local cluster merging
      (`stage3_merge.py`), and full cross-probe drift tracking.
  - **Stage 2 — Spatial whitening & drift-aware voltage template matching
    (`voltage_engine.py`, `gpu_matching.py`, `unified_curation.py`)**:
    - Single-pass GPU spatial ZCA shrinkage whitening (`gpu_whiten_array`) into
      shared read-only RAM reused across all downstream stages.
    - Parallelized whitened pre-curation (`curation_mode="whitened"`) with
      Numba waveform subtraction and held-out evidence scoring, plus a
      flood-triggered early wingless-noise gate (`early_noise_gate`) before
      full template matching.
    - Two-pass bump-bracketing, drift-coherent whitened voltage template
      matching (`motion_voltage_grid`, 4-stream lock-free GPU rank-2 projected
      candidates via exact `24×24` Gram eigendecomposition, Numba quickselect
      templates, and bounded template memoization).
  - **Stage 3 — Single-pass unified topological cleanup
    (`topology.py`, `unified_post.py`)**:
    - Zero-copy streaming grid residual splitting (`streaming_grid_splits`)
      with automatic multi-way crowded unmixing on high-density probes.
    - Coincidence reconciliation, single-profile-build drift-warped fragment
      linking (`noise_open` and `adaptive` trough-merge passes),
      self-calibrating held-out noise-unit pruning (empirical
      noise-autocorrelation wing testing with refractory-dip protection), and
      drift-aligned refractory and spatial-mode splitting.
  - **Stage 4 — Calibrated event scoring & residual weak-unit discovery
    (`scoring.py`, `residual_discover.py`, `configs/small_weights.npz`)**:
    - GPU-accelerated event feature extraction and bundled compact pure-FP32
      event scorer (`configs/small_weights.npz`, 5.5 KB), featuring `O(N)`
      single-pass unit bucketing, incremental template-grid reuse,
      convergence-based Pass-2 skipping, and global clean-unit trim-budget
      conservation (`f1 + f2 <= trim_cap`) to avoid over-trimming bursting
      neurons.
    - Streaming GPU residual weak-unit discovery from whitened residuals after
      32-channel + first-derivative (`dh/dt`) sub-sample peeling, with
      local-epoch seeding, alternate-second cross-fold validation, sign-reversed
      decoy FDR, refractory/lock checks, full-recording drift-tracked GPU
      rescanning, and targeted post-residual split/fragment refinement.
  - **Progress reporting (`verbose_logger.py`)**: Live 1-second-heartbeat `tqdm`
    progress bar with stage breakdown, ETA, and RAM/VRAM telemetry in
    interactive consoles, compact ASCII milestone logging in non-TTY streams,
    and silent execution when `verbose=False`.
- **Public API & assets**:
  - Export `vanillasort.sort_recording()` for direct access to the full engine
    and detailed stage audits `(sorting, audit, decisions, ledger, additions)`.
  - Add `pipeline={"auto", "full", "local"}` and `engine_kwargs` to
    `vanillasort.sort()`.
  - Add `DEFAULT_EVENT_POLICY` and `default_scorer_weights_path()` in
    `vanillasort.checkpoints`.
  - Add unit test `test_full_engine_surface_and_assets` covering the new API
    surface, bundled scorer weights, and pipeline validation.

### Changed

- **Default multichannel routing in `vanillasort.sort()`**:
  - Standard 30 kHz multichannel recordings (`>= 4` channels, `>= 1 s` per
    segment) using the published pretrained checkpoints now default to the full
    4-stage drift-aware engine (`pipeline="auto"`), including multi-segment
    recordings and `sorting/`, `events.npz`, and `run.json` output persistence
    with `pipeline="full"` and per-segment audits.
  - Change `detector_batch` default in `vanillasort.sort()` to `None`
    (resolving to `4` for the full engine and `8` for the local-patch pipeline).
- **Packaging and dependencies**:
  - Bump version from `0.2.2` to `0.3.0`.
  - Declare `numba>=0.59` and `tqdm>=4.65` in `pyproject.toml`, and relax exact
    version pins in `requirements.txt` to compatible lower bounds.
  - Include `configs/*.npz` and `engine/_legacy/*.cubin` in setuptools
    `package-data`, and update Ruff per-file lint ignores for
    `src/vanillasort/engine/**/*.py`.

### Documentation

- Consolidate detailed English and Chinese tutorials, CLI/API/SpikeInterface
  guides, configuration references, architecture notes, paper results,
  profiling reports, and release procedures into the repository's bilingual
  [GitHub Wiki](https://github.com/IgarashiAkatuki/VanillaSort/wiki)
  ([`3079d64`](https://github.com/IgarashiAkatuki/VanillaSort/commit/3079d6448a899dad2eecab4fb42c4c78da32d237)).
- Replace verbose in-repo guides (`README.md`, `README.zh-CN.md`,
  `docs/spikeinterface.md`, `docs/performance-pr4832.md`, `docs/releasing.md`)
  with concise landing pages linking to the Wiki, add `docs/README.md`, and
  point `[project.urls].Documentation` in `pyproject.toml` to the Wiki.

### Performance

Across 12 synthetic 600-second drifting recordings (6 × 128ch + 6 × 256ch with
random background noise and rigid/non-rigid drift, mean 274.2 GT units):

- **Accuracy**: `Micro F1 = 0.9343`, `Macro F1 = 0.9024`, `SNR ≥ 3 F1 = 0.9684`,
  `SNR 3–6 F1 = 0.8504`, `Precision = 0.9443`, `Recall = 0.9246`,
  `Well-Detected (SNR ≥ 3) = 94.0%` mean across recordings (`2,863 / 3,034`,
  `94.4%` pooled), mean output `286.0` units (`1.04× GT`).
- **Comparison vs Kilosort4** (`6/5` and `5/4`, all 12 cases): wins **12/12**
  simultaneously on Precision (`+15.5` / `+25.8 pp`), Recall (`+5.2` / `+2.7 pp`),
  Micro F1 (`+10.5` / `+15.7 pp`), Macro F1 (`+4.8` / `+2.6 pp`), and SNR ≥ 3
  (`+4.6` / `+2.9 pp`), plus `+15.8` / `+4.9 pp` on weak drifting SNR 3–6 units.
- **Runtime**: mean `681.3 s` (128ch × 600 s) and `1522.5 s` (256ch × 600 s) on
  an RTX 5080 GPU.

### Compatibility

- Standard 30 kHz multichannel recordings (`>= 4` channels, `>= 1 s`) using the
  published pretrained weights automatically run the full 4-stage engine via
  `vanillasort.sort()` and SpikeInterface `run_sorter("vanillasort", ...)`.
- Legacy local-patch options (`gate_fn`, `target_units`, `postprocessing`,
  `enable_gate=False`, `direct_keep`, `primary_snr`, `secondary_snr`,
  `min_secondary_channels`, `profile="canonical"`, `neighborhood_mode="cover"`,
  non-30 kHz sampling rates, segments shorter than 1 s, or custom test models)
  continue to work transparently via `pipeline="auto"` or explicit
  `pipeline="local"`.
- The four-channel `vanillasort` CLI (`cli.py`) retains its existing workflow
  and arguments unchanged.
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
