# VanillaSort 🐾

**English** | [简体中文](https://github.com/IgarashiAkatuki/VanillaSort/blob/main/README.zh-CN.md)

VanillaSort combines **VanillaDet** spike detection, **HuiduRep** waveform representations, and **VanillaCluster** clustering for extracellular multichannel recordings. Use the CLI, Python API, or SpikeInterface to obtain spike times and neuronal-unit assignments.

<p align="center">
  <a href="https://raw.githubusercontent.com/IgarashiAkatuki/VanillaSort/main/assets/vanilla.jpg"><img src="https://raw.githubusercontent.com/IgarashiAkatuki/VanillaSort/main/assets/vanilla.jpg" alt="Vanilla, our Maine Coon cat" width="320"></a>
  <br>
  <em>Meet Vanilla, our lovely Maine Coon! 🤍</em>
</p>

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
