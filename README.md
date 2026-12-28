# VanillaSort 0.4.0 · Vanilla Chocolate

**English** · [简体中文](README.zh-CN.md) · [Changelog](CHANGELOG.md) · [Module index](docs/modules.md)

VanillaSort identifies the firing times of individual neurons in multichannel extracellular recordings. It combines **VanillaDet** for detection, **HuiduRep** for waveform representations and **VanillaCluster** for clustering.

## What's new in 0.4.0

**Vanilla Chocolate** brings the six-stage full-recording sorter to the existing Python API. It estimates drift, detects spikes, adapts HuiduRep to the recording, denoises waveforms, discovers templates and matches spikes to units.

- After splitting, merging and quality checks, a **selective second pass** rematches selected units and their competitors. The sorter then searches the residual for weak units and screens the final spike trains.
- On **4–10 channel probes**, HuiduRep repeats channels internally to fill 11 input slots and combines the replicas after decoding. `main_channel_id` refers to a physical electrode.
- For **multi-segment recordings**, each segment receives distinct unit IDs. Empty segments retain their place in the returned sorting.
- **Upgrading from 0.3.0** preserves the signatures of `sort` and `sort_recording`, the four-channel CLI and the pinned model weights. The full sorter adds `faiss-cpu>=1.8` for neighbor search, including on CUDA systems.

## Check your installation

From a local checkout, install the package with `python -m pip install .`. Then run the self-test without supplying a recording.

```python
import vanillasort as vs

report = vs.self_test()
```

The check imports the dependencies, loads the real model weights and runs the six-stage engine on a built-in two-second, four-channel signal with shorter training schedules. It verifies nonempty results and reads back the temporary SpikeInterface sorting, `events.npz` and `run.json`. The test removes its temporary outputs. The first run may download and cache the standard weights.

A successful run prints `VanillaSort self-test PASSED` and returns the device, unit and spike counts, elapsed time and dependency versions. Failures raise an exception. Use `vs.self_test(device="cpu")` to test CPU execution, `model_path=...` for a local copy of the standard model or `verbose=False` for a quiet check. The existing CLI `--self-test` continues to check the local four-channel workflow.

## Sort a recording

The example assumes a SpikeInterface `BaseRecording` with 2D electrode locations in micrometres.

```python
import vanillasort as vs

sorting = vs.sort(recording, output_folder="vs_run", seed=42, verbose=True)
```

With the standard model, `pipeline="auto"` selects the six-stage engine at 30 kHz with at least four channels and at least one second per segment. Local options such as a custom gate select the patch workflow. The public seed still defaults to 0. Use 42 to match the evaluated configuration `2026-12-27-log-rate`.

| Task | How to do it |
| --- | --- |
| Check which engine ran | Open `vs_run/run.json` and look for `six_stage` in `audits[0].engine`. The same folder contains `sorting/` and `events.npz`. |
| Inspect one segment | `vs.sort_recording(recording, work_folder, gmm_seed=42)` returns `(sorting, audit, decisions, ledger, additions)`. In the six-stage engine, `ledger` describes emitted events and the audit follows the stages used. |
| Keep the local patch workflow | Pass `pipeline="local"` to `vs.sort`. |
| Use the earlier full engine | Pass a classic-only option such as `gmm_workers`, `tracking_mode` or `event_policy` through `engine_kwargs`. |

## Engine modules

The [sorter](src/vanillasort/engine/sorter.py) coordinates the stages. All 42 modules listed below are siblings in [`src/vanillasort/engine/`](src/vanillasort/engine/). The [module index](docs/modules.md) links to each file and also covers the local sorter, models and compatibility code.

<details>
<summary>Show all 42 modules by responsibility</summary>

| Responsibility | Module names |
| --- | --- |
| API and orchestration | `adapter`, `recording`, `sorter`, `results` |
| Configuration and runtime | `settings`, `state`, `runtime`, `progress` |
| Signal access | `buffers`, `streaming`, `windows` |
| Stage 1 · Preprocessing | `preparation`, `whitening`, `drift` |
| Stages 2–4 · Detection and denoising | `detection`, `distillation`, `denoising` |
| Stage 5 · Template discovery | `discovery`, `graph`, `clustering`, `metrics` |
| Stage 6 · Templates and first pass | `fitting`, `bank`, `waveforms`, `pursuit`, `verification` |
| Stage 6 · Residuals | `subtraction`, `peeling` |
| Stage 6 · Unit curation | `curation`, `splitting`, `merging`, `quality` |
| Stage 6 · Rematching and reassignment | `rematching`, `rescue`, `reassignment`, `reconciliation` |
| Stage 6 · Final screening | `finishing`, `refinement`, `recovery`, `artifacts`, `deduplication`, `fragments` |

</details>

> **Project policy**
>
> **We do not accept or merge contributions involving Claude or any other Anthropic product, even after human review.** This includes indirect use through other agents. We also oppose using these tools to fetch, read, analyze or modify VanillaSort source or to develop forks, derivatives or integrations.
>
> This policy applies to the specific VanillaSort task. You can use SpikeInterface and other dependencies regardless of their development history. Past or current use of Claude for unrelated work is fine.
>
> A human must review the full diff before each push to a PR branch and before submission. Only a human may open a PR, including a draft. See the [contribution guide](https://github.com/IgarashiAkatuki/VanillaSort/blob/main/CONTRIBUTING.md) and [agent instructions](https://github.com/IgarashiAkatuki/VanillaSort/blob/main/AGENTS.md). The [GNU AGPLv3](https://github.com/IgarashiAkatuki/VanillaSort/blob/main/LICENSE) remains unchanged.

<p align="center">
  <a href="https://raw.githubusercontent.com/IgarashiAkatuki/VanillaSort/main/assets/vanilla.jpg"><img src="https://raw.githubusercontent.com/IgarashiAkatuki/VanillaSort/main/assets/vanilla.jpg" alt="Vanilla, our Maine Coon cat" width="320"></a>
  <br>
  <em>Meet Vanilla, our lovely Maine Coon! 🤍</em>
</p>

## What's new in 0.3.0

**Over 2× as fast as VanillaSort 0.2.2** in our multichannel benchmarks, the new engine tracks drift, matches voltage templates across the probe, and recovers weak units from the residual signal.

**Revisit your sorting parameters when upgrading.** Start with `vanillasort.sort(recording)` on a representative recording. With the published models and default settings, `pipeline="auto"` selects the full engine for 30 kHz recordings with at least four channels and at least one second per segment. Custom gates, fixed-K merging, and `neighborhood_mode="cover"` select the local pipeline. See the [upgrade notes](https://github.com/IgarashiAkatuki/VanillaSort/releases/tag/v0.3.0) before reusing a 0.2.2 configuration.

On 12 synthetic drifting recordings of 600 seconds each (six 128-channel and six 256-channel), VanillaSort averaged **0.9343 micro F1** and **0.9024 macro F1**. Both scores were higher than those of the two Kilosort4 settings shown below. Kilosort4 finished sooner, averaging 505–561 seconds per recording versus 1,102 seconds for VanillaSort.

[![Mean runtime and F1, precision and recall for VanillaSort 0.3.0 and Kilosort4 across 12 drifting recordings](https://raw.githubusercontent.com/IgarashiAkatuki/VanillaSort/v0.3.0/assets/pareto_vs_ks4_12x600s.jpg)](https://github.com/IgarashiAkatuki/VanillaSort/releases/download/v0.3.0/pareto_vs_ks4_12x600s.svg)

## Wiki

[English Wiki](https://github.com/IgarashiAkatuki/VanillaSort/wiki/English-Wiki) · [中文 Wiki](https://github.com/IgarashiAkatuki/VanillaSort/wiki/%E4%B8%AD%E6%96%87-Wiki)

- [Installation and deployment](https://github.com/IgarashiAkatuki/VanillaSort/wiki/Installation) — CPU/CUDA, environments, first run.
- [Command-line tutorial](https://github.com/IgarashiAkatuki/VanillaSort/wiki/CLI) — NPZ/NPY input, sorting, detection, options.
- [Python API tutorial](https://github.com/IgarashiAkatuki/VanillaSort/wiki/Python-API) — Recordings, geometry, custom gates.
- [SpikeInterface tutorial](https://github.com/IgarashiAkatuki/VanillaSort/wiki/SpikeInterface) — run_sorter, parameters, saved results.
- [Configuration reference](https://github.com/IgarashiAkatuki/VanillaSort/wiki/Configuration) — Profiles, SNR gates, neighborhoods, fixed-K.
- [Outputs and analysis](https://github.com/IgarashiAkatuki/VanillaSort/wiki/Outputs) — Array schemas, metadata, reload.
- [Models and offline use](https://github.com/IgarashiAkatuki/VanillaSort/wiki/Models) — Checkpoints, cache, local bundles.
- [Architecture and methods](https://github.com/IgarashiAkatuki/VanillaSort/wiki/Methods) — VanillaDet, HuiduRep, VanillaCluster.
- [Paper results and figures](https://github.com/IgarashiAkatuki/VanillaSort/wiki/Paper-Results) — Three figures, detection, sorting, ablations.
- [Runtime and performance](https://github.com/IgarashiAkatuki/VanillaSort/wiki/Performance) — Progress, memory, CPU measurements.
- [Development and releases](https://github.com/IgarashiAkatuki/VanillaSort/wiki/Development) — Source layout, tests, package and Wiki publishing.

## Citation

Use of VanillaSort requires citation of the following paper:

Zishuo Feng and Feng Cao. **Spike Sorting with VanillaSort.** bioRxiv, 2026. [doi:10.64898/2026.09.18.752552](https://doi.org/10.64898/2026.09.18.752552).

```bibtex
@article{feng2026vanillasort,
  title   = {Spike Sorting with {VanillaSort}},
  author  = {Feng, Zishuo and Cao, Feng},
  journal = {bioRxiv},
  year    = {2026},
  doi     = {10.64898/2026.09.18.752552},
  url     = {https://www.biorxiv.org/content/10.64898/2026.09.18.752552}
}
```
