# Forking and contributing to VanillaSort

[简体中文](#贡献指南)

## Project policy

**Was an Anthropic product used for this VanillaSort task?** We assess each contribution by how it was prepared. No audit of a contributor’s past projects or a dependency’s development history is required.

**Official development and contributions.** Do not use Claude, Claude Code, the Anthropic API or other Anthropic products at any stage of VanillaSort work. This covers source retrieval and analysis, planning, coding, documentation, testing, review and drafting a PR. Calls through an editor, bot, CI job or another agent count. **We will neither accept nor merge a contribution involving these tools, even if a human reviews and submits it.**

**Downstream work.** We oppose using Anthropic products to fetch, read, analyze or modify VanillaSort source, develop a fork or derivative, or build an integration involving VanillaSort. This position does not change the [GNU AGPLv3](LICENSE). We cannot guarantee compliance by independent developers or ensure that agents follow [AGENTS.md](AGENTS.md).

| Example | Policy |
|---|---|
| Use SpikeInterface, even if its history includes Claude-assisted contributions | Allowed |
| Use a third-party dependency containing Claude-generated code | Allowed |
| Previously used Claude on a different, unrelated project | Allowed |
| Use Claude for a current task unrelated to VanillaSort, even in the same repository | Allowed |
| Use agent assistance without Anthropic products, with a human reviewing and submitting the change | Allowed |
| Ask Claude to fetch, read or analyze VanillaSort source | Opposed downstream, prohibited in official work |
| Ask Claude to modify VanillaSort | Opposed downstream, prohibited in official work |
| Use Claude to develop a fork or derivative of VanillaSort | Opposed downstream, ineligible for submission here |
| Use Claude to implement a VanillaSort adapter in SpikeInterface | Opposed downstream, ineligible for submission here |
| Have another agent call Claude to test a fork or review a patch | The same rule applies as for direct use |
| Use Claude only to draft the PR description, then have a human submit it | Rejected |

By contributing, you confirm that you may submit the work under the [GNU AGPLv3](LICENSE). Identify third-party material and preserve its notices.

## 1. Fork and create a branch

Fork [VanillaSort](https://github.com/IgarashiAkatuki/VanillaSort) on GitHub. Replace `YOUR-USERNAME` with your GitHub username. The commands below set `origin` to your fork and start a branch from the upstream `main`.

```bash
git clone https://github.com/YOUR-USERNAME/VanillaSort.git
cd VanillaSort
git remote add upstream https://github.com/IgarashiAkatuki/VanillaSort.git
git fetch upstream
git switch --no-track --create dev/my-change upstream/main
```

## 2. Make and check the change

Keep the branch focused. For code changes, use a Python 3.10+ virtual environment, add a regression test where applicable and run the relevant checks.

```bash
python -m pip install -e ".[dev]"
python -m ruff check src tests
python -m pytest -q
```

For documentation changes, check the links and keep both README languages in sync. Report any checks you skipped and why. If an agent helps, follow [AGENTS.md](AGENTS.md).

## 3. Get human review before pushing

Commit the intended files locally. Fetch the latest base and inspect the complete change, including new files.

```bash
git fetch upstream
git status --short
git diff --check upstream/main...HEAD
git diff upstream/main...HEAD
git rev-parse HEAD
```

**A human must review the full diff and check results before every push to a PR branch and before opening a PR.** This includes the first push, draft PRs and subsequent updates. Automated checks and agent reviews cannot satisfy this requirement. If the diff changes after review, a human must review it again.

## 4. Push to your fork and open the PR

After human review, push the reviewed branch to your fork.

```bash
git push --set-upstream origin HEAD
```

**Only a human may open the PR**, including a draft. Compare your fork branch against `IgarashiAkatuki/VanillaSort:main` and verify that the diff matches the reviewed changes. Describe the problem, solution, tests and limitations. Confirm human review and compliance with the project policy in the PR checklist.

## 贡献指南

### 项目政策

本项目按具体开发行为判断贡献是否符合要求。**本次涉及 VanillaSort 的任务中，是否有 Anthropic 产品参与？** 无需追溯贡献者、第三方仓库或依赖库使用 Claude 的历史。

**官方开发与贡献。** VanillaSort 官方开发及贡献流程的任何环节均不得使用 Claude、Claude Code、Anthropic API 或其他 Anthropic 产品。范围包括拉取和分析源码、规划、编码、撰写文档、测试、审核和起草 PR。通过编辑器、机器人、CI 或其他代理间接调用同样适用。**凡有上述产品参与的贡献，即使由人类审核并提交，我们也不接收、不合并。**

**下游开发。** 我们反对使用 Anthropic 产品拉取、阅读、分析或修改 VanillaSort 源码，开发其 fork、衍生项目或涉及 VanillaSort 的集成模块。这一立场不改变 [GNU AGPLv3](LICENSE) 许可。我们无法保证独立开发者遵守本指南，也无法保证代理遵循 [AGENTS.md](AGENTS.md)。

| 场景 | 政策 |
|---|---|
| 使用 SpikeInterface，即使其历史中有 Claude 辅助的贡献 | 允许 |
| 使用含 Claude 生成代码的第三方依赖库 | 允许 |
| 开发者曾在无关项目中使用 Claude | 允许 |
| 现在使用 Claude 处理与 VanillaSort 无关的任务，即使在同一仓库内 | 允许 |
| 使用代理辅助开发，全程无 Anthropic 产品参与，由人类审核并提交 | 允许 |
| 让 Claude 拉取、阅读或分析 VanillaSort 源码 | 反对下游这样做，官方开发中禁止 |
| 让 Claude 修改 VanillaSort | 反对下游这样做，官方开发中禁止 |
| 使用 Claude 开发 VanillaSort 的 fork 或衍生项目 | 反对下游这样做，相关贡献不予接收 |
| 使用 Claude 在 SpikeInterface 中开发 VanillaSort 适配器 | 反对下游这样做，相关贡献不予接收 |
| 通过其他代理调用 Claude 测试 fork 或审查补丁 | 按直接使用 Claude 处理 |
| 只让 Claude 起草 PR 说明，再由人类提交 | 不予接收 |

提交贡献即表示你确认有权按 [GNU AGPLv3](LICENSE) 提交相关内容。请注明第三方材料的来源并保留原声明。

### 1. Fork 并创建分支

在 GitHub 上 fork [VanillaSort](https://github.com/IgarashiAkatuki/VanillaSort)。将 `YOUR-USERNAME` 换成你的 GitHub 用户名。以下命令将你的 fork 设为 `origin`，并从上游 `main` 创建分支。

```bash
git clone https://github.com/YOUR-USERNAME/VanillaSort.git
cd VanillaSort
git remote add upstream https://github.com/IgarashiAkatuki/VanillaSort.git
git fetch upstream
git switch --no-track --create dev/my-change upstream/main
```

### 2. 修改与验证

每个分支集中解决一个问题。修改代码时，使用 Python 3.10 或更高版本的虚拟环境，按需补充回归测试并运行相关检查。

```bash
python -m pip install -e ".[dev]"
python -m ruff check src tests
python -m pytest -q
```

修改文档时，检查链接并同步中英文 README。说明跳过了哪些检查以及原因。使用代理协助时，遵守 [AGENTS.md](AGENTS.md)。

### 3. 推送前完成人工审核

在本地提交本次改动涉及的文件，获取最新上游分支，查看完整差异，包括新增文件。

```bash
git fetch upstream
git status --short
git diff --check upstream/main...HEAD
git diff upstream/main...HEAD
git rev-parse HEAD
```

**每次向 PR 分支推送前以及创建 PR 前，必须由人类审核完整差异和检查结果。** 首次推送、草稿 PR 和后续更新都适用。自动检查和代理审核不能替代人工审核。若审核后差异发生变化，须重新进行人工审核。

### 4. 推送到个人 fork 并提交 PR

人工审核通过后，将审核过的分支推送至你的 fork。

```bash
git push --set-upstream origin HEAD
```

**只有人类可以创建 PR**，包括草稿 PR。以 `IgarashiAkatuki/VanillaSort:main` 为目标分支，核对页面上的差异与审核内容一致。说明问题、解决方案、测试结果及已知限制，在 PR 清单中确认已完成人工审核并遵守项目政策。
