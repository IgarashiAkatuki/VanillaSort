# VanillaSort 🐾

**English** | [简体中文](https://github.com/IgarashiAkatuki/VanillaSort/blob/main/README.zh-CN.md)

VanillaSort combines **VanillaDet** spike detection, **HuiduRep** waveform representations, and **VanillaCluster** clustering for extracellular multichannel recordings. Use the CLI, Python API, or SpikeInterface to obtain spike times and neuronal-unit assignments.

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
