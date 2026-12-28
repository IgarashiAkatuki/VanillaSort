# VanillaSort 0.4.0 Vanilla Chocolate · 模块索引 / Module index

[简体中文](../README.zh-CN.md) · [English](../README.md) · [更新日志 / Changelog](../CHANGELOG.md)

## 六阶段引擎 / Six-stage engine

从 [`api.py`](../src/vanillasort/api.py) 的 `sort` 或 `sort_recording` 进入。[`engine/adapter.py`](../src/vanillasort/engine/adapter.py) 选择引擎，[`engine/sorter.py`](../src/vanillasort/engine/sorter.py) 中的 `run_sorter` 组织单段分选。下表按职责列出 [`src/vanillasort/engine/`](../src/vanillasort/engine/) 下的 42 个同级模块。共享模块只列一次。

Start with `sort` or `sort_recording` in `api.py`. The adapter selects the engine, and `run_sorter` coordinates a single segment. The 42 sibling modules are grouped by their main responsibility. Some participate in multiple stages.

| 阶段 / Stage | 调用顺序 / Call order |
| --- | --- |
| 1 · 预处理 / Preprocessing | `prepare_traces` |
| 2–5 · 检测、适配、去噪和模板发现 / Detection, adaptation, denoising and discovery | `find_units` |
| 6 · 匹配与筛选 / Matching and curation | `prepare_templates` → `first_pass` → `curate_units` → `second_pass` → `recover_spikes` → `finalize` |

### 接口与流程 / API and orchestration

| 文件 / File | 职责 | Responsibility |
| --- | --- | --- |
| [`adapter.py`](../src/vanillasort/engine/adapter.py) | 根据模型和调用参数选择引擎，转换旧参数。 | Select an engine and translate existing options. |
| [`recording.py`](../src/vanillasort/engine/recording.py) | 按块读取 SpikeInterface 记录并处理电压增益、偏移量。 | Read recording blocks and apply channel calibration. |
| [`sorter.py`](../src/vanillasort/engine/sorter.py) | 按顺序调用六阶段分选函数，处理单段记录。 | Run the six stages for one segment. |
| [`results.py`](../src/vanillasort/engine/results.py) | 构建 SpikeInterface 排序对象、审计信息和事件表。 | Build the SpikeInterface sorting, audit and event ledger. |

### 配置与运行环境 / Configuration and runtime

| 文件 / File | 职责 | Responsibility |
| --- | --- | --- |
| [`settings.py`](../src/vanillasort/engine/settings.py) | 定义参数、计算预算和结果类型。 | Define settings, workload budgets and result types. |
| [`state.py`](../src/vanillasort/engine/state.py) | 定义各阶段传递的信号、运动、模板和事件数据。 | Define the trace, motion, template and event data passed between stages. |
| [`runtime.py`](../src/vanillasort/engine/runtime.py) | 管理单次运行的随机数状态、线程和临时缓冲区。 | Scope random generators, threads and temporary buffers to a run. |
| [`progress.py`](../src/vanillasort/engine/progress.py) | 输出阶段进度、耗时和资源占用。 | Report stage progress, timing and resource usage. |

### 信号存取 / Signal access

| 文件 / File | 职责 | Responsibility |
| --- | --- | --- |
| [`buffers.py`](../src/vanillasort/engine/buffers.py) | 分配内存或文件映射缓冲区，提取波形窗口。 | Allocate in-memory or file-backed buffers and extract waveform windows. |
| [`streaming.py`](../src/vanillasort/engine/streaming.py) | 分批读取并预取白化信号。 | Read and prefetch whitened traces in blocks. |
| [`windows.py`](../src/vanillasort/engine/windows.py) | 为事件验证选择并缓存信号窗口。 | Select and cache trace windows for spike verification. |

### 阶段 1 · 预处理 / Stage 1 · Preprocessing

| 文件 / File | 职责 | Responsibility |
| --- | --- | --- |
| [`preparation.py`](../src/vanillasort/engine/preparation.py) | 加载权重，组织预处理以及后续的候选检测和模板发现。 | Load weights and coordinate preprocessing, detection and template discovery. |
| [`whitening.py`](../src/vanillasort/engine/whitening.py) | 执行带通滤波和局部 ZCA 白化。 | Apply bandpass filtering and local ZCA whitening. |
| [`drift.py`](../src/vanillasort/engine/drift.py) | 估计探针相对运动，对齐模板发现所用信号。 | Estimate probe motion and align traces for template discovery. |

### 阶段 2–4 · 检测与去噪 / Stages 2–4 · Detection and denoising

| 文件 / File | 职责 | Responsibility |
| --- | --- | --- |
| [`detection.py`](../src/vanillasort/engine/detection.py) | 选择电极邻域，学习时间基并检测候选事件。 | Choose electrode neighborhoods, learn temporal bases and detect candidates. |
| [`distillation.py`](../src/vanillasort/engine/distillation.py) | 用 VanillaDet 在当前记录上训练小型检测器，并扫描整段信号。 | Train a smaller detector from VanillaDet and scan the recording. |
| [`denoising.py`](../src/vanillasort/engine/denoising.py) | 适配 HuiduRep，扩展小探针的通道，去噪后还原物理通道。 | Adapt HuiduRep, expand small probes, denoise waveforms and restore physical channels. |

### 阶段 5 · 模板发现 / Stage 5 · Template discovery

| 文件 / File | 职责 | Responsibility |
| --- | --- | --- |
| [`discovery.py`](../src/vanillasort/engine/discovery.py) | 从去噪波形和局部聚类结果生成初始模板。 | Build initial templates from denoised waveforms and local clusters. |
| [`graph.py`](../src/vanillasort/engine/graph.py) | 构建近邻图并识别图中的社区。 | Build nearest-neighbor graphs and identify communities. |
| [`clustering.py`](../src/vanillasort/engine/clustering.py) | 根据波形和放电时间拆分或合并初始聚类。 | Split or merge local clusters using waveform and timing evidence. |
| [`metrics.py`](../src/vanillasort/engine/metrics.py) | 计算波形相似度、不应期统计和相关图。 | Compute waveform similarities, refractory statistics and correlograms. |

### 阶段 6 · 模板与首次匹配 / Stage 6 · Templates and first pass

| 文件 / File | 职责 | Responsibility |
| --- | --- | --- |
| [`fitting.py`](../src/vanillasort/engine/fitting.py) | 准备模板库，组织首轮匹配和事件验证。 | Prepare template banks and run the first matching and verification pass. |
| [`bank.py`](../src/vanillasort/engine/bank.py) | 按漂移状态构建模板库，将事件映射到对应状态。 | Build drift-specific template banks and map spikes to states. |
| [`waveforms.py`](../src/vanillasort/engine/waveforms.py) | 利用对齐的波形片段重新估计模板。 | Re-estimate templates from aligned waveform snippets. |
| [`pursuit.py`](../src/vanillasort/engine/pursuit.py) | 使用匹配追踪算法在静态或漂移模板库中匹配事件。 | Use matching pursuit with static or drifting template banks. |
| [`verification.py`](../src/vanillasort/engine/verification.py) | 训练记录专用的事件验证器，给候选事件评分。 | Train a recording-specific spike verifier and score candidates. |

### 阶段 6 · 残差计算 / Stage 6 · Residuals

| 文件 / File | 职责 | Responsibility |
| --- | --- | --- |
| [`subtraction.py`](../src/vanillasort/engine/subtraction.py) | 从信号中减去拟合波形，计算局部残差。 | Subtract fitted waveforms and compute local residuals. |
| [`peeling.py`](../src/vanillasort/engine/peeling.py) | 提取已扣除重叠尖峰影响的波形片段。 | Extract snippets after subtracting overlapping spikes. |

### 阶段 6 · 单元筛选 / Stage 6 · Unit curation

| 文件 / File | 职责 | Responsibility |
| --- | --- | --- |
| [`curation.py`](../src/vanillasort/engine/curation.py) | 重新估计首轮模板，组织拆分、合并和质量筛选。 | Coordinate template re-estimation, splitting, merging and quality checks. |
| [`splitting.py`](../src/vanillasort/engine/splitting.py) | 拆分单元并重建子单元模板。 | Split units and rebuild child templates. |
| [`merging.py`](../src/vanillasort/engine/merging.py) | 按模板相似度和放电时间验证合并。 | Check candidate merges against template similarity and spike timing. |
| [`quality.py`](../src/vanillasort/engine/quality.py) | 识别同步出现的重复单元，筛除低质量单元。 | Identify coincident duplicates and filter low-quality units. |

### 阶段 6 · 二次匹配与重分配 / Stage 6 · Rematching and reassignment

| 文件 / File | 职责 | Responsibility |
| --- | --- | --- |
| [`rematching.py`](../src/vanillasort/engine/rematching.py) | 只对选中的单元及竞争邻居执行二次匹配。 | Rematch selected units and their competitors. |
| [`rescue.py`](../src/vanillasort/engine/rescue.py) | 在残差信号中寻找弱单元并验证候选事件。 | Find weak units in the residual and verify their events. |
| [`reassignment.py`](../src/vanillasort/engine/reassignment.py) | 比较竞争模板，重新分配重叠事件。 | Compare competing templates to reassign overlapping events. |
| [`reconciliation.py`](../src/vanillasort/engine/reconciliation.py) | 处理相互重叠的次级模板并重新分配事件。 | Resolve overlapping secondary templates and reassign their spikes. |

### 阶段 6 · 最终筛选 / Stage 6 · Final screening

| 文件 / File | 职责 | Responsibility |
| --- | --- | --- |
| [`finishing.py`](../src/vanillasort/engine/finishing.py) | 组织弱单元恢复、事件重分配和最终输出。 | Coordinate weak-unit recovery, reassignment and final output. |
| [`refinement.py`](../src/vanillasort/engine/refinement.py) | 比较相邻模板，修正事件归属并补回漏检。 | Compare local templates to refine assignments and recover missed events. |
| [`recovery.py`](../src/vanillasort/engine/recovery.py) | 结合放电率评估补充事件。 | Evaluate additional spikes using a firing-rate prior. |
| [`artifacts.py`](../src/vanillasort/engine/artifacts.py) | 过滤波形尾部和时间偏移造成的伪事件。 | Filter residual tail and lag artifacts. |
| [`deduplication.py`](../src/vanillasort/engine/deduplication.py) | 剔除同一单元的重复检测。 | Remove duplicate detections within a unit. |
| [`fragments.py`](../src/vanillasort/engine/fragments.py) | 合并不应期约束允许的单元片段，保留事件变更记录。 | Join refractory-compatible fragments and preserve event history. |

## 其他入口与模型 / Other entry points and models

下列路径相对于 [`src/vanillasort/`](../src/vanillasort/)。包根目录的 `pipeline.py` 处理局部四通道分选，`engine/pipeline.py` 保留早期完整引擎，六阶段流程从 `engine/sorter.py` 进入。

Paths below are relative to `src/vanillasort/`. The top-level `pipeline.py` runs the local four-channel workflow. The earlier full engine lives in `engine/pipeline.py`, and the six-stage engine starts in `engine/sorter.py`.

| 用途 / Purpose | 文件 / Files |
| --- | --- |
| 公开接口与包版本 / Public API and version | [`__init__.py`](../src/vanillasort/__init__.py), [`api.py`](../src/vanillasort/api.py) |
| 首次安装自检 / Installation self-test | [`diagnostics.py`](../src/vanillasort/diagnostics.py) |
| 命令行 / Command line | [`__main__.py`](../src/vanillasort/__main__.py), [`cli.py`](../src/vanillasort/cli.py) |
| 模型和权重 / Models and weights | [`checkpoints.py`](../src/vanillasort/checkpoints.py), [`models/__init__.py`](../src/vanillasort/models/__init__.py), [`models/detector.py`](../src/vanillasort/models/detector.py) |
| HuiduRep 网络 / HuiduRep network | [`models/huidurep/__init__.py`](../src/vanillasort/models/huidurep/__init__.py), [`models/huidurep/FeatureEncoder.py`](../src/vanillasort/models/huidurep/FeatureEncoder.py), [`models/huidurep/FeatureDecoder.py`](../src/vanillasort/models/huidurep/FeatureDecoder.py), [`models/huidurep/Prediction.py`](../src/vanillasort/models/huidurep/Prediction.py), [`models/huidurep/ProjectionHead.py`](../src/vanillasort/models/huidurep/ProjectionHead.py), [`models/huidurep/CMAES.py`](../src/vanillasort/models/huidurep/CMAES.py) |
| 局部四通道流程 / Local four-channel workflow | [`pipeline.py`](../src/vanillasort/pipeline.py), [`geometry.py`](../src/vanillasort/geometry.py), [`gating.py`](../src/vanillasort/gating.py), [`ops.py`](../src/vanillasort/ops.py), [`postprocessing.py`](../src/vanillasort/postprocessing.py) |
| 引擎入口与兼容逻辑 / Engine entry points and compatibility | [`engine/__init__.py`](../src/vanillasort/engine/__init__.py), [`engine/pipeline.py`](../src/vanillasort/engine/pipeline.py), [`engine/_v16_pipeline.py`](../src/vanillasort/engine/_v16_pipeline.py) |
| 旧版检测与运动估计 / Earlier detection and motion estimation | [`engine/frontend.py`](../src/vanillasort/engine/frontend.py), [`engine/motion_field.py`](../src/vanillasort/engine/motion_field.py), [`engine/nn_engines.py`](../src/vanillasort/engine/nn_engines.py), [`engine/signal_kernels.py`](../src/vanillasort/engine/signal_kernels.py), [`engine/stage3_merge.py`](../src/vanillasort/engine/stage3_merge.py) |
| 旧版电压匹配 / Earlier voltage matching | [`engine/gpu_matching.py`](../src/vanillasort/engine/gpu_matching.py), [`engine/voltage_engine.py`](../src/vanillasort/engine/voltage_engine.py) |
| 旧版筛选和评分 / Earlier curation and scoring | [`engine/topology.py`](../src/vanillasort/engine/topology.py), [`engine/unified_curation.py`](../src/vanillasort/engine/unified_curation.py), [`engine/unified_post.py`](../src/vanillasort/engine/unified_post.py), [`engine/scoring.py`](../src/vanillasort/engine/scoring.py), [`engine/residual_discover.py`](../src/vanillasort/engine/residual_discover.py), [`engine/verbose_logger.py`](../src/vanillasort/engine/verbose_logger.py) |

<details>
<summary>早期实现 / Legacy internals · engine/_legacy/</summary>

这些文件用于保持早期实现的行为。它们不计入上面的 42 个六阶段模块。

These internal files support the earlier implementation. They are listed separately from the 42 six-stage modules.

- [`__init__.py`](../src/vanillasort/engine/_legacy/__init__.py)
- [`assess.py`](../src/vanillasort/engine/_legacy/assess.py)
- [`calibrated_post.py`](../src/vanillasort/engine/_legacy/calibrated_post.py)
- [`competitive_curation.py`](../src/vanillasort/engine/_legacy/competitive_curation.py)
- [`context_paths.py`](../src/vanillasort/engine/_legacy/context_paths.py)
- [`dense_votes.py`](../src/vanillasort/engine/_legacy/dense_votes.py)
- [`detector_buffers.py`](../src/vanillasort/engine/_legacy/detector_buffers.py)
- [`detector_layout.py`](../src/vanillasort/engine/_legacy/detector_layout.py)
- [`drift_prefetch.py`](../src/vanillasort/engine/_legacy/drift_prefetch.py)
- [`fast_fragments.py`](../src/vanillasort/engine/_legacy/fast_fragments.py)
- [`fast_post.py`](../src/vanillasort/engine/_legacy/fast_post.py)
- [`fast_voltage.py`](../src/vanillasort/engine/_legacy/fast_voltage.py)
- [`flash_local.py`](../src/vanillasort/engine/_legacy/flash_local.py)
- [`fragment_link.py`](../src/vanillasort/engine/_legacy/fragment_link.py)
- [`fragment_pairs.py`](../src/vanillasort/engine/_legacy/fragment_pairs.py)
- [`legacy_links.py`](../src/vanillasort/engine/_legacy/legacy_links.py)
- [`macro_precision_sort.py`](../src/vanillasort/engine/_legacy/macro_precision_sort.py)
- [`multichannel_optimizations_20261204.py`](../src/vanillasort/engine/_legacy/multichannel_optimizations_20261204.py)
- [`multiview.py`](../src/vanillasort/engine/_legacy/multiview.py)
- [`native_ops.py`](../src/vanillasort/engine/_legacy/native_ops.py)
- [`orphan_rescan.py`](../src/vanillasort/engine/_legacy/orphan_rescan.py)
- [`orphan_views.py`](../src/vanillasort/engine/_legacy/orphan_views.py)
- [`packed_attention.py`](../src/vanillasort/engine/_legacy/packed_attention.py)
- [`peak_processing.py`](../src/vanillasort/engine/_legacy/peak_processing.py)
- [`polish.py`](../src/vanillasort/engine/_legacy/polish.py)
- [`raw_fast.py`](../src/vanillasort/engine/_legacy/raw_fast.py)
- [`recall_postprocessing.py`](../src/vanillasort/engine/_legacy/recall_postprocessing.py)
- [`recall_sort.py`](../src/vanillasort/engine/_legacy/recall_sort.py)
- [`reconcile_spikes.py`](../src/vanillasort/engine/_legacy/reconcile_spikes.py)
- [`refractory_split.py`](../src/vanillasort/engine/_legacy/refractory_split.py)
- [`registration_and_gmm.py`](../src/vanillasort/engine/_legacy/registration_and_gmm.py)
- [`residual.py`](../src/vanillasort/engine/_legacy/residual.py)
- [`small_scorer.py`](../src/vanillasort/engine/_legacy/small_scorer.py)
- [`sort_progress.py`](../src/vanillasort/engine/_legacy/sort_progress.py)
- [`spatial_modes.py`](../src/vanillasort/engine/_legacy/spatial_modes.py)
- [`spike_confidence.py`](../src/vanillasort/engine/_legacy/spike_confidence.py)
- [`split_sort.py`](../src/vanillasort/engine/_legacy/split_sort.py)
- [`split_voltage.py`](../src/vanillasort/engine/_legacy/split_voltage.py)
- [`split_wave.py`](../src/vanillasort/engine/_legacy/split_wave.py)
- [`template_competition.py`](../src/vanillasort/engine/_legacy/template_competition.py)
- [`template_summary.py`](../src/vanillasort/engine/_legacy/template_summary.py)
- [`threshold_sort.py`](../src/vanillasort/engine/_legacy/threshold_sort.py)
- [`topology.py`](../src/vanillasort/engine/_legacy/topology.py)
- [`vanillasort_curation.py`](../src/vanillasort/engine/_legacy/vanillasort_curation.py)
- [`vanillasort_density.py`](../src/vanillasort/engine/_legacy/vanillasort_density.py)
- [`vanillasort_detector.py`](../src/vanillasort/engine/_legacy/vanillasort_detector.py)
- [`vanillasort_drift_fixed.py`](../src/vanillasort/engine/_legacy/vanillasort_drift_fixed.py)
- [`vanillasort_merge_validation_20261205.py`](../src/vanillasort/engine/_legacy/vanillasort_merge_validation_20261205.py)
- [`vanillasort_mixed.py`](../src/vanillasort/engine/_legacy/vanillasort_mixed.py)
- [`vanillasort_nms.py`](../src/vanillasort/engine/_legacy/vanillasort_nms.py)
- [`vanillasort_parallel.py`](../src/vanillasort/engine/_legacy/vanillasort_parallel.py)
- [`vanillasort_pipeline.py`](../src/vanillasort/engine/_legacy/vanillasort_pipeline.py)
- [`vanillasort_quality_speed_v3_threshold.py`](../src/vanillasort/engine/_legacy/vanillasort_quality_speed_v3_threshold.py)
- [`vanillasort_ready.py`](../src/vanillasort/engine/_legacy/vanillasort_ready.py)
- [`vanillasort_scaling.py`](../src/vanillasort/engine/_legacy/vanillasort_scaling.py)
- [`vanillasort_selective_gmm.py`](../src/vanillasort/engine/_legacy/vanillasort_selective_gmm.py)
- [`vanillasort_shared_voltage.py`](../src/vanillasort/engine/_legacy/vanillasort_shared_voltage.py)
- [`vanillasort_voltage.py`](../src/vanillasort/engine/_legacy/vanillasort_voltage.py)
- [`vanillasort_voltage_backend.py`](../src/vanillasort/engine/_legacy/vanillasort_voltage_backend.py)
- [`voltage_cache.py`](../src/vanillasort/engine/_legacy/voltage_cache.py)
- [`voltage_post.py`](../src/vanillasort/engine/_legacy/voltage_post.py)
- [`voltage_validation.py`](../src/vanillasort/engine/_legacy/voltage_validation.py)
- [`vs_cpu_grid.py`](../src/vanillasort/engine/_legacy/vs_cpu_grid.py)

</details>
