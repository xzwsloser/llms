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

## 2. 7 步协同研究流程（每个重要模型与算法专题必须严格执行）

1. **原始资料检索与落地**：获取官方技术报告/arXiv 论文、官方 GitHub/HF `config.json` 与核心源码片段，记录于 `research/<family>/<model>/` 与 `docs/references.md`。
2. **数值与参数核验**：使用 `research/scripts/calc_params.py` 基于官方 `config.json` 独立核验 Embedding、Attention、FFN/MoE、总参数、激活参数与 KV Cache 大小。
3. **GPT 深度分析（真实调用 Codex CLI）**：
   ```bash
   codex exec -C /home/xzw/projects/llms_arch -s workspace-write --search \
     -o collaboration/<slug>/gpt-analysis.md "<分析任务Prompt>"
   ```
   严禁模拟或编造 GPT 输出。
4. **双方观点交换与事实核验**：对比 Gemini 与 GPT 的公式、Shape 与机制理解，将疑问、分歧及回溯论文/源码的核验结论记录在 `collaboration/<slug>/discussion.md`。
5. **绘制高精度技术图表**：按统一配色规范制作 SVG 架构图、流程图与数据图表（存于 `public/diagrams/<category>/`），并在必要时辅以 GPT Image / Nano Banana 概念图（存于 `public/images/`）。
6. **撰写报告与 GPT 技术审查**：按模板完成文档后，调用 Codex CLI 执行审查：
   ```bash
   codex exec -C /home/xzw/projects/llms_arch -s read-only \
     -o collaboration/<slug>/gpt-review.md "<审查任务Prompt>"
   ```
7. **修正、构建验证与提交**：修正审查发现的所有问题，运行 `pnpm build`（及校验脚本）确认无误后更新 `docs/progress.md` 并 `git commit && git push`。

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
