# VanillaSort 🐾

[English](https://github.com/IgarashiAkatuki/VanillaSort/blob/main/README.md) | **简体中文**

VanillaSort 将 **VanillaDet** 尖峰检测、**HuiduRep** 波形表征和 **VanillaCluster** 聚类结合，用于细胞外多通道记录的尖峰分选。通过 CLI、Python API 或 SpikeInterface，可获得尖峰时间与神经元单元分配。

> **项目政策**
>
> **凡有 Claude 或其他 Anthropic 产品参与的贡献，即使经过人工审核，我们也不接收、不合并。** 通过其他代理间接调用同样适用。我们也反对用这些工具拉取、阅读、分析或修改 VanillaSort 源码，以及开发其 fork、衍生项目或集成模块。
>
> 政策只看本次涉及 VanillaSort 的工作。使用 SpikeInterface 和其他依赖库无需追溯其开发历史。开发者过去或现在使用 Claude 处理无关任务，不影响参与本项目。
>
> 每次向 PR 分支推送前以及提交 PR 前，必须由人类审核全部改动。只有人类可以创建 PR，包括草稿 PR。详见[贡献指南](https://github.com/IgarashiAkatuki/VanillaSort/blob/main/CONTRIBUTING.md#贡献指南)和 [AGENTS 指南](https://github.com/IgarashiAkatuki/VanillaSort/blob/main/AGENTS.md)。[GNU AGPLv3](https://github.com/IgarashiAkatuki/VanillaSort/blob/main/LICENSE) 许可保持不变。

<p align="center">
  <a href="https://raw.githubusercontent.com/IgarashiAkatuki/VanillaSort/main/assets/vanilla.jpg"><img src="https://raw.githubusercontent.com/IgarashiAkatuki/VanillaSort/main/assets/vanilla.jpg" alt="Vanilla, our Maine Coon cat" width="320"></a>
  <br>
  <em>认识 Vanilla，我们可爱的缅因猫！🤍</em>
</p>

## 0.3.0 版本亮点

在我们的多通道基准测试中，**VanillaSort 0.3.0 的运行速度超过 0.2.2 的两倍**。新引擎可跟踪漂移，在整个探针上进行电压模板匹配，并从残差信号中找回较弱的单元。

**升级后建议重新评估分选参数。** 先选一段有代表性的记录，用 `vanillasort.sort(recording)` 试跑。使用已发布的模型和默认参数时，对于至少 4 个通道、每个 segment 至少 1 秒的 30 kHz 记录，`pipeline="auto"` 会选择完整引擎。自定义门控、固定 K 合并和 `neighborhood_mode="cover"` 会让自动模式选择局部流程。沿用旧配置前，请参阅[升级说明](https://github.com/IgarashiAkatuki/VanillaSort/releases/tag/v0.3.0)。

在 12 段各 600 秒的合成漂移记录上（128 通道和 256 通道各 6 段），VanillaSort 的平均 **micro F1 为 0.9343**，**macro F1 为 0.9024**，两项均高于下图中的两种 Kilosort4 配置。Kilosort4 平均每段用时 505–561 秒，VanillaSort 为 1,102 秒。

[![VanillaSort 0.3.0 与 Kilosort4 在 12 段漂移记录上的平均耗时、F1、精确率和召回率](https://raw.githubusercontent.com/IgarashiAkatuki/VanillaSort/v0.3.0/assets/pareto_vs_ks4_12x600s.jpg)](https://github.com/IgarashiAkatuki/VanillaSort/releases/download/v0.3.0/pareto_vs_ks4_12x600s.svg)

## Wiki

[中文 Wiki](https://github.com/IgarashiAkatuki/VanillaSort/wiki/%E4%B8%AD%E6%96%87-Wiki) · [English Wiki](https://github.com/IgarashiAkatuki/VanillaSort/wiki/English-Wiki)

- [安装与部署](https://github.com/IgarashiAkatuki/VanillaSort/wiki/%E5%AE%89%E8%A3%85%E4%B8%8E%E9%83%A8%E7%BD%B2) — CPU/CUDA、环境配置、首次运行。
- [CLI 使用教程](https://github.com/IgarashiAkatuki/VanillaSort/wiki/%E5%91%BD%E4%BB%A4%E8%A1%8C%E6%95%99%E7%A8%8B) — NPZ/NPY 输入、分选、检测、选项。
- [Python API 使用教程](https://github.com/IgarashiAkatuki/VanillaSort/wiki/Python-API-%E4%BD%BF%E7%94%A8%E6%95%99%E7%A8%8B) — 记录对象、探针坐标、自定义门控。
- [SpikeInterface 调用教程](https://github.com/IgarashiAkatuki/VanillaSort/wiki/SpikeInterface-%E8%B0%83%E7%94%A8%E6%95%99%E7%A8%8B) — run_sorter、参数、结果读取。
- [参数配置参考](https://github.com/IgarashiAkatuki/VanillaSort/wiki/%E5%8F%82%E6%95%B0%E9%85%8D%E7%BD%AE) — 预处理、SNR 门控、邻域、固定 K 合并。
- [输出与结果分析](https://github.com/IgarashiAkatuki/VanillaSort/wiki/%E8%BE%93%E5%87%BA%E4%B8%8E%E7%BB%93%E6%9E%9C%E5%88%86%E6%9E%90) — 数组结构、运行元数据、重新加载。
- [模型与离线使用](https://github.com/IgarashiAkatuki/VanillaSort/wiki/%E6%A8%A1%E5%9E%8B%E4%B8%8E%E7%A6%BB%E7%BA%BF%E4%BD%BF%E7%94%A8) — 权重、缓存、本地模型。
- [架构与方法](https://github.com/IgarashiAkatuki/VanillaSort/wiki/%E6%9E%B6%E6%9E%84%E4%B8%8E%E6%96%B9%E6%B3%95) — VanillaDet、HuiduRep、VanillaCluster。
- [论文结果与图表](https://github.com/IgarashiAkatuki/VanillaSort/wiki/%E8%AE%BA%E6%96%87%E7%BB%93%E6%9E%9C%E4%B8%8E%E5%9B%BE%E8%A1%A8) — 三幅原图、检测、分选、消融实验。
- [运行效率与性能](https://github.com/IgarashiAkatuki/VanillaSort/wiki/%E8%BF%90%E8%A1%8C%E6%95%88%E7%8E%87%E4%B8%8E%E6%80%A7%E8%83%BD) — 进度、内存、CPU 测量。
- [开发与发布](https://github.com/IgarashiAkatuki/VanillaSort/wiki/%E5%BC%80%E5%8F%91%E4%B8%8E%E5%8F%91%E5%B8%83) — 源码结构、测试、软件包与 Wiki 发布。

## 引用

使用 VanillaSort 时，必须引用以下论文：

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
