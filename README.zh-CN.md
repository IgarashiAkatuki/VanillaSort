# VanillaSort 0.4.0 · Vanilla Chocolate

[English](README.md) · **简体中文** · [更新日志](CHANGELOG.md) · [模块索引](docs/modules.md)

VanillaSort 用于从多通道细胞外记录中识别神经元及其放电时间。**VanillaDet** 负责尖峰检测，**HuiduRep** 提取波形表征，**VanillaCluster** 完成聚类。

## 0.4.0 主要更新

**Vanilla Chocolate** 将六阶段全长分选流程接入现有 Python API。流程依次进行漂移估计、尖峰检测、HuiduRep 适配、波形去噪、模板发现和模板匹配。

- 首轮拆分、合并和质量筛选后，**二次匹配只处理选中的单元及其竞争邻居**。随后从残差中寻找弱单元，筛选最终事件。
- 对于 **4–10 通道探针**，HuiduRep 在网络内部复制通道以填满 11 个输入位，解码后合并同一电极的输出。`main_channel_id` 仍指向物理电极。
- 处理**多段记录**时，每段独立分配单元 ID，空段也保留在原位置。
- **从 0.3.0 升级**时，`sort` 和 `sort_recording` 的函数签名、四通道 CLI 和预训练权重保持不变。完整引擎新增 `faiss-cpu>=1.8` 依赖，使用 CUDA 时也由它执行近邻搜索。

## 首次安装自检

从本地仓库安装时，先运行 `python -m pip install .`。随后在 Python 中调用自检函数，无需准备自己的记录。

```python
import vanillasort as vs

report = vs.self_test()
```

自检会导入依赖、加载真实模型权重，用内置的 2 秒四通道信号运行六阶段分选。为缩短等待时间，自检会减少训练轮数。它会检查结果是否非空，重新读取 SpikeInterface 排序对象、`events.npz` 和 `run.json`，完成后清理临时输出。首次运行可能会下载并缓存标准模型权重。

成功时会显示 `VanillaSort self-test PASSED`，返回的字典包含运行设备、单元数、尖峰数、耗时和依赖版本。失败时会抛出异常。可用 `vs.self_test(device="cpu")` 单独测试 CPU，用 `model_path=...` 指定本地标准权重，或用 `verbose=False` 关闭进度输出。原有的 CLI 参数 `--self-test` 仍检查四通道局部分选流程。

## 分选一条记录

下面的 `recording` 是带二维电极坐标的 SpikeInterface `BaseRecording`，坐标单位为微米。

```python
import vanillasort as vs

sorting = vs.sort(recording, output_folder="vs_run", seed=42, verbose=True)
```

使用标准模型时，`pipeline="auto"` 对 30 kHz、至少 4 通道且每段至少 1 秒的记录启用六阶段流程。自定义门控等局部选项会启用局部分选。公开接口的默认种子仍为 0，复现 `2026-12-27-log-rate` 评测配置请使用 42。

| 需求 | 用法 |
| --- | --- |
| 确认运行的引擎 | 查看 `vs_run/run.json` 中的 `audits[0].engine` 是否为 `six_stage`。同一目录下还有 `sorting/` 和 `events.npz`。 |
| 检查单段结果 | `vs.sort_recording(recording, work_folder, gmm_seed=42)` 返回 `(sorting, audit, decisions, ledger, additions)`。六阶段的 `ledger` 记录最终输出事件，审计字段随实际处理阶段变化。 |
| 保留四通道局部分选 | 调用 `vs.sort` 时指定 `pipeline="local"`。 |
| 使用旧版完整引擎 | 通过 `engine_kwargs` 传入 `gmm_workers`、`tracking_mode` 或 `event_policy` 等旧版专用参数。 |

## 引擎模块

[主流程](src/vanillasort/engine/sorter.py) 负责依次调用各阶段。下列 42 个模块都位于 [`src/vanillasort/engine/`](src/vanillasort/engine/) 同一层级。[模块索引](docs/modules.md) 列出每个文件的职责和源码链接，也收录局部分选、模型及旧版兼容代码。

<details>
<summary>按职责查看全部 42 个模块</summary>

| 职责 | 模块名 |
| --- | --- |
| 接口与流程 | `adapter`, `recording`, `sorter`, `results` |
| 配置与运行环境 | `settings`, `state`, `runtime`, `progress` |
| 信号存取 | `buffers`, `streaming`, `windows` |
| 阶段 1 · 预处理 | `preparation`, `whitening`, `drift` |
| 阶段 2–4 · 检测与去噪 | `detection`, `distillation`, `denoising` |
| 阶段 5 · 模板发现 | `discovery`, `graph`, `clustering`, `metrics` |
| 阶段 6 · 模板与首次匹配 | `fitting`, `bank`, `waveforms`, `pursuit`, `verification` |
| 阶段 6 · 残差计算 | `subtraction`, `peeling` |
| 阶段 6 · 单元筛选 | `curation`, `splitting`, `merging`, `quality` |
| 阶段 6 · 二次匹配与重分配 | `rematching`, `rescue`, `reassignment`, `reconciliation` |
| 阶段 6 · 最终筛选 | `finishing`, `refinement`, `recovery`, `artifacts`, `deduplication`, `fragments` |

</details>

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
