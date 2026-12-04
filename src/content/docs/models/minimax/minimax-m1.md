---
title: "MiniMax-M1：混合线性推理模型、CISPO 算法与 80K 思维链 RL 破局"
description: "深入解析全球首个大规模开源混合线性推理模型 MiniMax-M1 (arXiv:2506.13585) 的 7.5T 推理续训、CISPO 重要性权重裁切算法（2x 快于 DAPO）以及训练-推理浮点失配解决之道。"
sidebar:
  order: 2
---

> **资料检索日期**：`2026-12-03`  
> **官方定位与代码区分**：本报告基于官方论文 [`arXiv:2506.13585`](https://arxiv.org/abs/2506.13585) (`MiniMax-M1`) 及 Hugging Face 开源仓库 [`MiniMaxAI/MiniMax-M1-80k`](https://huggingface.co/MiniMaxAI/MiniMax-M1-80k) / `MiniMax-M1-40k` 的 `config.json` 编写。

![MiniMax CISPO 算法核心思想与 M2 Forge 智能体强化学习系统](/llms/diagrams/minimax/minimax-m1-cispo.svg)

图 1。左侧为 CISPO 的采样权重裁剪，右侧是后续 M2 Forge 的系统实现。来源为 MiniMax-M1 §3.1 与 MiniMax-M2 Forge 技术报告。（资料检索日期 2026-12-03）。

---

## 1. 模型概览：将测试时算力（Test-Time Compute）带入线性复杂度时代

2025 年 6 月发布的 **MiniMax-M1**（`40K` 与 `80K` 思考预算双版本）基于 `MiniMax-Text-01` 底座（完全相同的 `456B / 45.9B`, `80L 7:1` 混合结构与 `1M` 原生上下文）构建。相比于同时期纯依赖 Softmax / MLA 的 `DeepSeek-R1` 或 `Qwen3-235B`，`MiniMax-M1` 依靠 Lightning Attention 架构特性，**在生成 `64K` 长思维链时推理 FLOPs 不足 DeepSeek-R1 的 `50%`，在生成 `100K` 时仅需约 `25%` FLOPs**，并凭借自研 **`CISPO`** 算法在 **`512` 块 H800 上仅用 3 周（硬件租金仅 `\$534,700` USD）** 即完成全量大规模强化学习。

| 模型规格 | MiniMax-M1-40k / M1-80k | 演进对比 (`vs MiniMax-Text-01`) |
| :--- | :--- | :--- |
| **发布时间** | `2025-06-16` (`arXiv:2506.13585`) | `40k` 为 `80k` 训练的中间里程碑检查点 |
| **主干架构** | `MiniMaxM1ForCausalLM` (`456B / 45.9B`, `80L 7:1`) | 与 `Text-01` 结构同源（文本 cfg 精算 `446.40B / 38.71B`） |
| **推理增强续训** | **`+7.5T` Tokens** 高密度推理语料 CPT | SFT 注入反思规划 Long-CoT 起步模式 |
| **Context / Max Output** | **`1M`** (`8×` 于 R1) / `40K` & **`80K`** | — |
| **核心 RL 算法** | **CISPO** (`Clipped IS-weight Policy Optimization`) | 比 DAPO 快 **`2×`**，无损保留低概率反思分叉 Token |
| **RL 算力消耗** | `512 × H800`，耗时 `3` 周（`~\$0.53M USD`） | 极致体现线性混布的长程 Rollout 效率 |

---

## 2. CISPO 算法原理深度解析（`arXiv:2506.13585 §3.1`）

### 2.1 为什么 GRPO/DAPO 会在混合线性 Zero-RL 中“失灵”？

在推动 `M1` 从基础模型通过 Zero-RL 涌现长思维链时，团队发现标准 `PPO / GRPO`（以及提高上界后的 `DAPO`）在每轮 Rollout 配以 **16 轮 Off-Policy 梯度更新** 时表现大幅受挫。根因解剖显示：

- **“分叉反思 Token”处于极低初始概率区**：诸如 `"However"`、`"Recheck"`、`"Wait"`、`"Aha"` 等负责推翻错误思路、引出回溯验证的关键转折词在基座分布中概率很低；
- **Trust-Region 裁切误杀全部多步梯度**：只要政策略微抬高这些词的概率，重要性比率 $r_{i,t}(\theta) = \pi_\theta / \pi_{\theta_{\mathrm{old}}}$ 便瞬间越过 $1 + \epsilon$。在 PPO/GRPO 的 $\min(r_{i,t}\hat{A}_{i,t},\,\operatorname{clip}(r_{i,t})\hat{A}_{i,t})$ 形式下，**一旦落入平坦裁剪区，该 Token 对参数 $\theta$ 的反向梯度直接变为精确零**，导致第 1 次更新后第 2–16 步离线更新彻底丢失这些最核心的反思方向。

### 2.2 CISPO：只裁切重要性权重系数，永不掐断梯度流（Eq. 3–5）

`MiniMax-M1` 彻底抛弃传统的信赖域目标截断，回归经过重要性修正的 REINFORCE 形式，并 **直接对带 Stop-Gradient 算子 `sg(·)` 的权重因子本身限幅**：

$$
\mathcal{J}_{\mathrm{CISPO}}(\theta) = \mathbb{E}_{(q,a)\sim\mathcal{D},\,\{o_i\}_{i=1}^G \sim \pi_{\theta_{\mathrm{old}}}(\cdot\mid q)} \left[\frac{1}{\sum_{i=1}^G |o_i|}\sum_{i=1}^G\sum_{t=1}^{|o_i|} \operatorname{sg}\!\big(\hat{r}_{i,t}(\theta)\big)\,\hat{A}_{i,t}\log \pi_\theta\big(o_{i,t}\mid q, o_{i,<t}\big)\right]
$$

其中裁切后权重与组内归一化优势定义为：

$$
\hat{r}_{i,t}(\theta) = \operatorname{clip}\!\left(r_{i,t}(\theta),\, 1 - \epsilon_{\mathrm{low}}^{IS},\, 1 + \epsilon_{\mathrm{high}}^{IS}\right), \qquad \hat{A}_{i,t} = \frac{R_i - \operatorname{mean}(R_1,\dots,R_G)}{\operatorname{std}(R_1,\dots,R_G)}
$$

- **本质飞跃**：因为 `sg(·)` 阻止梯度经由 $\hat{r}_{i,t}$ 回传，**每一个 Token（无论 $r_{i,t}$ 是否超出 $[1-\epsilon_{\mathrm{low}}^{IS}, 1+\epsilon_{\mathrm{high}}^{IS}]$）都始终保有来自 $\hat{A}_{i,t}\nabla_\theta \log \pi_\theta$ 的有效方向梯度**，区别仅仅是幅度最高受 $\hat{r}$ 封顶。实际调参中团队将下界 $\epsilon_{\mathrm{low}}^{IS}$ 放宽得极大，仅调优上界 $\epsilon_{\mathrm{high}}^{IS}$。
- **可控对比结果（Fig. 2）**：在 `Qwen2.5-32B-Base` 同一 `AIME 2024` 评测上，**`CISPO` 仅用一半训练步数（`2×` 加速）即超越了 `DAPO` 与 `GRPO` 的最高分**。

---

## 3. 混合线性架构 RL 的两大工程陷阱与配方（§3.2 & §4）

1. **训练前向与推理内核间的浮点精度失配**：在 `80K` 超长输出下，训练框架与 `vLLM` 推理内核在 **Lightning Attention 状态累积** 与 **`LM Head` 投影** 上的微弱舍入误差会跨数万步滚雪球般放大，一度彻底锁死奖励曲线不上升。团队通过针对性对齐高精度关键规约通道才打通长程 RL 收敛；
2. **SynLogic 41 类可验证逻辑合成 + SWE 沙盒 + 去长度偏置 GRM**：
   - 除了常规数学/编程规则验证外，引入自研 `SynLogic` 合成涵盖 41 类逻辑推理难题的可验证数据与真实 `SWE-bench` 容器沙盒；
   - 在通用不可验证域采用生成式奖励模型（GRM），并专门针对 **“Long CoT 过度崇拜长度偏差（Length Bias）”** 实施校正后引入课程式混合训练；
   - 通过 `40K → 80K` 两阶段平滑延长思维预算，实证长思考使复杂软件工程与长文本问答持续跃升（在 `TAU-Bench` 超越 `Gemini 2.5 Pro`，长上下文理解击败 `o3` 与 `Claude 4 Opus`）。

---

## 4. 关键文献与官方索引

- **MiniMax-M1 Technical Report (arXiv:2506.13585)**: https://arxiv.org/abs/2506.13585
- **官方开源库与权重**: https://github.com/MiniMax-AI/MiniMax-M1 | [`MiniMaxAI/MiniMax-M1-80k`](https://huggingface.co/MiniMaxAI/MiniMax-M1-80k)
