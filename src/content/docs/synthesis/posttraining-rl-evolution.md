---
title: "大模型后训练与强化学习演进跨家族综合研究"
description: "横向梳理人类偏好对齐（PPO/DPO）、可验证推理 RL（GRPO/OMD/RLVR）、MoE 稳态梯度优化（DAPO/GSPO/CISPO）到异步 Agentic 自我进化"
sidebar:
  order: 3
---

> **资料检索日期**：`2026-12-03`  
> **研究视角**：贯穿 2022 至 2026 年底七大家族的后训练范式跃迁，聚焦奖励函数数学结构、长尾推理稳态性、多教师同策略蒸馏与异步 RL 系统协同。

[![大模型后训练与强化学习演进路线图](/llms/diagrams/synthesis/posttraining-evolution.svg)](/llms/diagrams/synthesis/posttraining-evolution.svg)

图 1。强化学习目标、奖励机制与 Agent 后训练的演进。来源为正文所引各方法原论文和模型报告。（资料检索日期 2026-12-03）。

---

## 一、范式总览：从“教语言风格”走向“激发搜索与工程执行”

2022–2026 年间，大模型后训练在能力密度提升中的贡献权重已经从早期约 `10%~20%` 的“表面对齐装饰”，跃迁为决定数学、编码与自主智能体上限的**核心算力引擎**：

| 阶段 | 主导方法 | 奖励信号来源 | 核心优势与历史瓶颈 | 典型家族实践 |
| :--- | :--- | :--- | :--- | :--- |
| **Phase 1 (2022–2024)** | `SFT + BT-RM + PPO` / `DPO` | 人类标注成对偏好 | 解决“听懂指令、少说胡话”；但主观 RM 易被长度/格式欺骗，且四模型 PPO 显存沉重 | `InstructGPT`、`Llama 2/3`、`GPT-4` |
| **Phase 2 (2024.09–2025)** | `RLVR + GRPO` / `OMD` | **客观可验证结果**（代码单测/数学核验） | **零 Critic 显存减半**；纯强化学习即可诱发自我反思与长 CoT（Aha Moment） | `OpenAI o1/o3`、`DeepSeek-R1`、`Kimi k1.5`、`Qwen3` |
| **Phase 3 (2025–2026)** | `DAPO / Dr.GRPO / GSPO / CISPO` | 规则 + 沙盒环境执行 + 安全准则 | 消除熵坍塌、MoE 专家路由抖动与长句偏置，保留低概率反思分叉词（`Wait`/`However`） | `Qwen3.5/3.8`、`GLM-4.5~5.4`、`MiniMax-M1/M2` |
| **Phase 4 (2026)** | `Agentic RL` + `MOPD` + 自我进化 | 多轮容器环境反馈 + 专精教师反向 KL | 将能力边界推向数千步真实终端工程（`SWE-Bench`）与自主演化模型脚手架 | `Kimi K3`、`MiniMax-M2.7/M3`、`GLM-5.4`、`GPT-6.2` |

---

## 二、策略梯度演进的核心数学矛盾与家族解法

DeepSeek-R1 打开 `GRPO` 大门后，各大实验室在实际扩展 MoE 与长 CoT RL 时迅速撞上了**三大数值障碍**，并在 2025–2026 年间演化出极具洞察力的差异化修正方案：

### 2.1 问题一：Token 级重要性采样裁剪扼杀“低概率分叉词”（Entropy Collapse）

令 $a_{i,t}=o_{i,t}$、$s_{i,t}=(q,o_{i,<t})$。token 级策略比率为 $r_{i,t}(\theta)=\pi_\theta(a_{i,t}\mid s_{i,t})/\pi_{\mathrm{old}}(a_{i,t}\mid s_{i,t})$。对 PPO／GRPO 的裁剪策略项，正优势只在比率超过上界时进入平坦区，负优势只在比率低于下界时进入平坦区。虽然早期 DAPO 通过**提高上界（Clip-Higher, $\epsilon_{\text{high}} = 0.28$）**略微缓解熵坍塌，却仍会在激进更新时截掉关键转折词汇（如从惯性思路突然跳出的 `"Wait"`, `"Let's double check"`，这些词初始概率极低，比率极易越界）。

- **MiniMax-M1 / M2 的 `CISPO` 解法（`arXiv:2506.13585`）**：**只裁剪重要度权重本身并做 `stop_gradient`，而不裁剪目标损失中的对数似然项**：

$$
\begin{aligned}
\widehat r_{i,t}
  &=\operatorname{clip}\!\left(r_{i,t}(\theta),\,1-\epsilon_{\mathrm{low}}^{\mathrm{IS}},
          \,1+\epsilon_{\mathrm{high}}^{\mathrm{IS}}\right),\\
\mathcal{J}_{\mathrm{CISPO}}(\theta)
 &=\mathbb{E}\!\left[
 \frac{\sum_{i=1}^G\sum_{t=1}^{|o_i|}
   \operatorname{sg}(\widehat r_{i,t})\,\widehat A_{i,t}
   \log\pi_\theta(a_{i,t}\mid s_{i,t})}
 {\sum_{i=1}^G |o_i|}\right].
\end{aligned}
$$

**核心红利**：裁剪后的重要性权重以常数参与反传，因此裁剪本身不会把 $\nabla_\theta\log\pi_\theta(a_{i,t}\mid s_{i,t})$ 截断，使 MiniMax-M1 仅用 DAPO 一半训练步数即超越同级推理精度，仅耗费 `512×H800` 三周（约 53.47 万美元）便跑通 80K 长链 RL。

### 2.2 问题二：大型 MoE 稀疏激活路由引起 Token 级梯度方差爆炸

在千亿参数 MoE 模型（如 `Qwen3-235B / Qwen3.8`、`DeepSeek-V3.2`）中，随着每次 Rollout 参数更新，部分边界 Token 会跳变路由到不同专家，导致 Token 级概率比值 $r_{i,t}(\theta)$ 出现剧烈噪点并触发高频无意义裁剪。

- **Qwen 阵营的 `GSPO`（Group Sequence Policy Optimization）**：彻底放弃 Token 级比值裁剪，改为对整条输出序列定义**长度归一化的序列级重要性比率**：

$$
\begin{aligned}
s_i(\theta)
 &=\left(\frac{\pi_\theta(o_i\mid q)}
                {\pi_{\mathrm{old}}(o_i\mid q)}\right)^{1/|o_i|}\\
 &=\exp\!\left(\frac{1}{|o_i|}\sum_{t=1}^{|o_i|}\log r_{i,t}(\theta)\right).
\end{aligned}
$$

整条回答共享同一裁剪比率与优势。Qwen 报告观察到 MoE 训练更稳定，结果取决于实验配置和 rollout 口径。[GSPO §4–5](https://arxiv.org/abs/2507.18071)（检索日期 2026-12-04）。
- **DeepSeek-V3.2/V4 的补充稳态工具箱**：则通过 **Routing Replay（在策略更新梯度步强行锁定 Rollout 时使用的同组专家路由索引）** 与无偏 KL 估计保持 Token 级稳定更新。

### 2.3 问题三：SFT“死记硬背”窒息 RL 探索潜力

这一反直觉发现贯穿多个家族报告：
- **Llama 4（`2025-04`）**：公开宣布大幅砍掉经典重型 SFT，用历史 Llama 模型充当裁判**筛除 `>50%` 的低难度样本**，仅对极少数真正需要引导的难题做 **Lightweight SFT**，把主力计算全部留给“Online RL 动态专挑当前 Medium-to-Hard 题目”；
- **Kimi-K3 / DeepSeek-R1-Zero / Qwen3.8**：共同确立了**“极薄冷启动 SFT + 强 RL + Rejection Sampling 蒸馏回泛化能力”**标准环路——并且不再用大一统大模型单打独斗，而是先训出数学/代码/通用/智能体等分科专精 RL 教师，再通过 **On-Policy Distillation（同策略蒸馏 / Kimi `MOPD` 多专家策略蒸馏）** 消除分布偏移与思考模式割裂。

---

## 三、2026 前沿演进三大方向：融合思考控制、长程沙盒与自主演化

1. **快慢思考统一体（Hybrid Thinking Toggle → Effort-Controlled Single Model）**：
   - `2025` 年初还分为“聊天模型 vs 推理模型”（如 DeepSeek-V3 vs R1、GPT-4o vs o3）；
   - `2025.08–2026.11` 全行业完成合一：`GPT-5/5.6` 用实时路由器与 Effort 滑块控制、`gpt-oss` 通过 Harmony `low/medium/high`、`Qwen3/3.8` 与 `GLM-5.4` 与 `DeepSeek-V4` 均在单一模型内部通过系统指令/Token 预算控制实现思考深度无缝切换，且如 **`Kimi K2.7-Code` 已能在保持正确率的同时主动压缩 30% 无效 Thinking Tokens**。
2. **千步级 Agentic RL 与环境基础设施合一**：
   - GLM-5 (`slime` + TITO 防重分词漂移)、Kimi K2.6（`300` 并发子智能体、`4,000` 步）、MiniMax-M2 (`Forge` Windowed FIFO + Prefix Tree 合并复用前向算力 + `r^speed` 延迟奖惩)、OpenAI `GPT-5.3-Codex` / `GPT-6 Cyber`（Steerable 中途重导与沙盒攻防）共同证明，**2026 年的强化学习算法竞争，本质已是真实软件工程容器集群、并发沙盒调度与异步训推数值一致性工程的竞争**。
3. **安全对齐演进与自我改进边界**：
   - OpenAI 将对齐推进至 **`Deliberative Alignment`（在思考链内现场检索安全条文）** 与 **`Safe-Completions`**；而 `MiniMax-M2.7` 在自主读写 RL 脚手架实现“Self-Evolution”、`GPT-6.2 Astra` 首次在 Preparedness Framework 触发 **`AI Self-Improvement High`** 阈值，标志着行业正式步入“模型参与优化自身后训练流水线”的新纪元。
