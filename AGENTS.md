# AGENTS.md — Gemini & GPT 协同研究工作规范

本文件为 **Gemini（项目总负责人）** 与 **GPT（Codex CLI 深度研究与技术审查协作者）** 共同遵守的工程与研究规范。

## 1. 核心目标与分工

- **核心原则**：本项目以深入、严谨的大模型技术研究、论文/源码溯源与数学推导为核心，网站仅作为清晰、美观的知识呈现载体。
- **Gemini 职责**：
  - 检索官方技术报告、arXiv 论文、GitHub 官方仓库、Hugging Face `config.json` 与 `modeling_*.py`；
  - 维护项目进度 (`docs/progress.md`) 与资料索引 (`docs/references.md`)；
  - 分配深度分析任务给 Codex CLI 中的 GPT，与 GPT 讨论分歧并回溯原文/源码核验；
  - 汇总并撰写最终中文技术报告与专题文章，绘制高精度 SVG 技术图，完成网站构建与 GitHub Pages 部署。
- **GPT (Codex CLI) 职责**：
  - 深度阅读论文与官方源码，推导核心数学公式、张量维度（Shape）与计算/显存复杂度；
  - 分析预训练、后训练（RL/蒸馏）及 AI Infra（并行策略、低精度、通信重叠、推理优化）；
  - 必要时生成技术概念示意图（GPT Image）；
  - 对 Gemini 编写的报告进行严格技术审查，发现并纠正数学、维度、源码引用与事实错误。

## 2. 高效并行协同流程（Gemini + Codex CLI GPT）

- **质量示范基准**：`collaboration/deepseek-v3/` 保留完整的 7 步分析、讨论与审校闭环作为全库质量标杆。
- **高效并行分工**（Phase 3 起）：
  - **Gemini**：拉取官方 `config.json`、arXiv 论文与源码、运行 `research/scripts/calc_params.py` 核算参数、绘制统一配色 SVG 图表、撰写模型家族报告/家族演进总结/部分综合总结，负责全站构建 (`pnpm build`) 与 Git 提交推送。
  - **GPT (Codex CLI)**：通过 `codex exec -C /home/xzw/projects/llms_arch -s workspace-write -c model_reasoning_effort="low" -o collaboration/<slug>/gpt-log.md "<任务Prompt>"` 并行直接撰写核心算法专题、重数学/重源码模型报告，并在收官阶段执行全站交叉核验。
- **双端统一排版铁律**：所有独立公式块 `$$` 必须前后空行并独占一行；正文禁止出现未转义美元符号（统一用 `\$` 或 `USD`）；SVG 路径统一使用 `/llms/diagrams/...`。

## 3. 事实严谨性与反编造红线

- **语言**：正文、注释与说明统一使用简体中文；专有名词、论文标题、代码符号与模型官方名称保留英文原名。
- **严禁编造**：对于闭源模型（如 GPT-4/4o/4.5/5/6）或未公开具体参数/数据的开源/半闭源最新模型（如 Qwen4-Max、GLM-5.4 的未披露细节），一律如实标注 **`未公开`**，禁止根据经验猜测或伪造数值。
- **区分实现来源**：必须明确区分 **官方推理/训练仓库源码**（如 `deepseek-ai/DeepSeek-V3`）、**Hugging Face Transformers 适配实现**（如 `modeling_deepseek_v3.py`）和 **第三方复现代码**。
- **强制标注出处**：关键技术结论必须标注论文对应章节/表格或源码文件名/类名/函数名，以及资料检索日期（格式 `YYYY-MM-DD`）。

## 4. 统一图表与配色规范

所有架构图、模块图与流程图必须遵循以下统一颜色规范：

| 语义模块 | 主色调 (Stroke / Accent) | 填充色 (Fill) |
| :--- | :--- | :--- |
| **Attention** | `#2563EB` (蓝) | `#DBEAFE` |
| **MLP / FFN** | `#16A34A` (绿) | `#DCFCE7` |
| **MoE** | `#7C3AED` (紫) | `#EDE9FE` |
| **Router / Gate** | `#EA580C` (橙) | `#FFEDD5` |
| **Memory / State / KV Cache** | `#0891B2` (青) | `#CFFAFE` |
| **Normalization / Residual** | `#475569` (灰) | `#F1F5F9` |
| **GPU Communication / Parallel** | `#DC2626` (红) | `#FEE2E2` |

- 关键张量必须在连线或节点旁明确标注 Shape（例如 `[B, L, 7168]`）。
- 图表下方必须包含图注与资料来源，支持网站端点击放大。

## 5. Git 与安全规范

- 严禁提交 API Key、Token、账号密码或任何本地凭证。
- 严禁执行 `git push --force` 或覆写远程历史。
- 网站基于 Astro + Starlight 构建，部署路径前缀为 `/llms`，所有静态资源引用必须适配 `/llms/` Base URL。
