---
title: "DeepSeek-R1 推理模型深度解析"
description: "DeepSeek-R1-Zero 纯 RL 涌现“顿悟时刻”、R1 四阶段冷启动与拒绝采样训练流水线、GRPO 数学细节及 Qwen/Llama 蒸馏实证"
sidebar:
  order: 3
---

> **资料检索日期**：`2026-12-03`  
> **研究与核验状态**：已对照 arXiv:2501.12948 官方技术报告、`deepseek-ai/DeepSeek-R1` 模型仓库与 `config.json`（与 DeepSeek-V3 主体骨干一致）完成核验。

## 官方资料与源码索引

| 资料类型 | 说明 | 链接 |
| :--- | :--- | :--- |
| 官方技术报告 | *DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning* (arXiv:2501.12948, 2025-01-22) | [arXiv:2501.12948](https://arxiv.org/abs/2501.12948) |
| 官方 GitHub 仓库 | `deepseek-ai/DeepSeek-R1` | [GitHub: DeepSeek-R1](https://github.com/deepseek-ai/DeepSeek-R1) |
| 模型权重 (HF) | `deepseek-ai/DeepSeek-R1` / `DeepSeek-R1-Zero` / 6 个蒸馏版 | [HF: DeepSeek-R1](https://huggingface.co/deepseek-ai/DeepSeek-R1) |
| 底座模型报告 | DeepSeek-V3 Technical Report (`arXiv:2412.19437`) | [DeepSeek-V3 解析](/llms/models/deepseek/deepseek-v3/) |
| RL 算法原始论文 | DeepSeekMath (`arXiv:2402.03300`) — GRPO 原型 | [arXiv:2402.03300](https://arxiv.org/abs/2402.03300) |

---

## 1. 模型概览

| 参数项 | DeepSeek-R1-Zero | DeepSeek-R1 | 来源依据 |
| :--- | :--- | :--- | :--- |
| 发布时间 | 2025-01-20（报告 2025-01-22） | 2025-01-20 | [arXiv:2501.12948](https://arxiv.org/abs/2501.12948) |
| 底座起点 | `DeepSeek-V3-Base`（零 SFT 起步） | `DeepSeek-V3-Base`（冷启动 + 4 阶段） | §2.2–§2.3 |
| 模型架构 | MLA + DeepSeekMoE（61 层） | MLA + DeepSeekMoE（61 层） | 继承 [DeepSeek-V3](/llms/models/deepseek/deepseek-v3/) |
| 总参数量 | **671.03 B**（主干 61 层） | **671.03 B**（主干 61 层） | §3.1 Table 5 |
| 激活参数量 | **37 B**（精确模块化统计 37.55 B） | **37 B**（精确模块化统计 37.55 B） | §3.1 Table 5 |
| Context Length | `128K`（评估最大生成长度 `32,768`） | `128K`（评估最大生成长度 `32,768`） | §3 |
| Vocabulary Size | `129,280` | `129,280` | 继承 DeepSeek-V3 |
| 核心 RL 算法 | GRPO（纯规则准确率 + 格式奖励） | 两阶段 GRPO（推理规则 + 语言一致性 + 全场景偏好） | §2.2.1, §2.3 |
| 核心蒸馏产物 | — | Qwen2.5 (1.5B/7B/14B/32B) &amp; Llama3 (8B/70B) | §2.4 |

---

## 2. 模型架构

DeepSeek-R1 与 DeepSeek-R1-Zero 在网络拓扑上**完全复用 DeepSeek-V3-Base 的 61 层骨干架构**（3 层 Dense MLP + 58 层 Aux-Loss-Free DeepSeekMoE，`hidden_size=7168`，128 头 MLA，`kv_lora_rank=512`，`qk_rope_head_dim=64`，256 路由专家 top-8 + 1 共享专家）。推理生成阶段丢弃 MTP 头，单 token 前向张量流与 KV Cache（`68.62 KiB/token` BF16）与 [DeepSeek-V3 技术解析](/llms/models/deepseek/deepseek-v3/) 完全一致。

DeepSeek-R1 的核心贡献不在于修改 Transformer 算子，而在于**无需人工标注思维链、无需进程奖励模型（PRM）或蒙特卡洛树搜索（MCTS）**，仅凭大规模可验证结果奖励的强化学习（RLVR），在推理期自动激励出 Test-Time Scaling（长链自我验证、反思与回溯）。

---

## 3. 参数量与模型规模

- **主体骨干（61 层）**：`671,026,419,200`（671.03 B），单 token 激活 `37,552,297,472`（37.55 B）；完整模块级推导见 [DeepSeek-V3 参数拆解](/llms/models/deepseek/deepseek-v3/#3-参数量与模型规模)。
- **推理阶段特征**：推理型号的显存压力重点从参数转向**超长生成序列的 KV Cache**。得益于 MLA 的低秩联合压缩（仅存 `576` 维/层/token，对应 `68.62 KiB/token`），在评估最大生成 `32,768` tokens 下，单条长思维链（CoT）推理轨迹的 BF16 KV Cache 仅占约 **2.14 GiB**（同层数标准 MHA 需 30+ GiB），这使大规模 RL Rollout 得以维持大批量并发采样。
- **6 个开源密集蒸馏模型规模**：基于 R1 采集的 800k 语料微调 `Qwen2.5-Math-1.5B`、`Qwen2.5-Math-7B`、`Qwen2.5-14B`、`Qwen2.5-32B`、`Llama-3.1-8B` 与 `Llama-3.3-70B-Instruct`（§2.4）。

---

## 4. 预训练

DeepSeek-R1 直接基于已完成 `14.8 T` tokens 预训练与 `128K` 长上下文扩展的 `DeepSeek-V3-Base` 检查点启动，**未新增独立预训练阶段**。关于语料清洗、文档级 FIM（0.1 比例）及 FP8 预训练超参，参见 [DeepSeek-V3 预训练章节](/llms/models/deepseek/deepseek-v3/#4-预训练)。

---

## 5. 后训练（核心突破）

![DeepSeek-R1-Zero 与 DeepSeek-R1 四阶段后训练流水线](/llms/diagrams/deepseek/deepseek-r1-pipeline.svg)

*图 1：DeepSeek-R1-Zero（分支 A）与 DeepSeek-R1 四阶段训练及蒸馏路径（分支 B）。资料来源：arXiv:2501.12948 §2.2–§2.4（检索日期 `2026-12-03`）。*

### 5.1 DeepSeek-R1-Zero：零 SFT 纯强化学习探索（§2.2）

#### 5.1.1 GRPO 目标函数与组内相对优势

为省去与策略模型同规模的 Critic（Value）网络（从而节省近一半训练显存），R1-Zero 采用 DeepSeekMath 提出的 **Group Relative Policy Optimization (GRPO)**。式 (1)–(3) 使用回答级记号。问题 $q\sim\mathcal{D}$，组内 $G$ 条回答 $o_{1:G}$ 从固定旧策略 $\pi_{\mathrm{old}}(\cdot\mid q)$ 独立采样，最大化以下代理目标：

$$
\begin{aligned}
\mathcal{J}_{\mathrm{GRPO}}(\theta)
 &= \mathbb{E}_{q,\,o_{1:G}}\!\left[\frac{1}{G}\sum_{i=1}^G
       \bigl(U_i(\theta)-\beta\widehat D_i\bigr)\right],\\
U_i(\theta)
 &= \min\!\left\{r_i(\theta)A_i,\,
    \operatorname{clip}\bigl(r_i(\theta),1-\epsilon,1+\epsilon\bigr)A_i\right\},\\
r_i(\theta)
 &= \frac{\pi_\theta(o_i\mid q)}{\pi_{\mathrm{old}}(o_i\mid q)}.
\end{aligned}
$$

令 $R_i$ 为第 $i$ 条回答的奖励，$\mu_R,\sigma_R$ 分别为组内均值与标准差，假定 $\sigma_R>0$。$\widehat D_i$ 为对应样本的 K3 KL 估计量：

$$
\begin{aligned}
A_i &= \frac{R_i-\mu_R}{\sigma_R},\\
z_i &= \frac{\pi_{\mathrm{ref}}(o_i\mid q)}{\pi_\theta(o_i\mid q)},\\
\widehat D_i &= z_i-\log z_i-1.
\end{aligned}
$$

在目标策略上采样且两策略在共同支持集上时，$\widehat D_i$ 的期望是 $D_{\mathrm{KL}}(\pi_\theta\Vert\pi_{\mathrm{ref}})$。这里的期望由旧策略采样，逐样本估计量与真实条件 KL 要分别理解。依据 [DeepSeek-R1 §2.2.1，式 (1)–(3)](https://arxiv.org/html/2501.12948)（检索日期 2026-12-04）。

#### 5.1.2 极简规则奖励与模板（§2.2.2–§2.2.3）

- **拒绝神经网络奖励模型（ORM/PRM）**：论文明确指出，大规模 RL 下神经网络奖励模型极易遭遇 **Reward Hacking**，且重训奖励模型增加大量工程与显存开销。
- **两类纯规则奖励**：
  1. **Accuracy Rewards**：数学题要求结果置于 `\boxed{}` 内做确定性匹配；编程题使用编译器与预定义测试用例（如 LeetCode）执行验证。
  2. **Format Rewards**：强制模型将思考过程放入 `<think>...</think>`，将最终答案放入 `<answer>...</answer>`，不施加任何推理步骤内容偏置。
- **顿悟时刻（Aha Moment）与缺陷（§2.2.4）**：纯 RL 推动 AIME 2024 Pass@1 从初始 **15.6%** 升至 **71.0%**（`cons@64` 达 **86.7%**，Table 2），平均响应长度自发从数百 tokens 拉长至数千 tokens，并自发涌现如 *"Wait, wait. Wait. That's an aha moment I can flag here."* 的回溯重算行为（Table 3）。但其缺陷在于输出**可读性差**且存在**中英文混杂（Language Mixing）**。

### 5.2 DeepSeek-R1 四阶段流水线（§2.3）

为兼顾推理强度、文本可读性与通用对齐能力，DeepSeek-R1 设计了冷启动交替 SFT+RL 流水线：

1. **Stage 1：Cold Start（数千条长 CoT 冷启动，§2.3.1）**：通过长 CoT 少样本提示、自我反思生成及人工筛选格式化，收集**数千条**可读长思维链微调 `DeepSeek-V3-Base`。输出固定为 `|special_token|<reasoning_process>|special_token|<summary>`。
2. **Stage 2：Reasoning-oriented RL（推理导向 RL，§2.3.2）**：针对数学、代码、科学和逻辑任务继续执行类似 R1-Zero 的大规模 GRPO；为解决多语种提示下 CoT 语种混杂，新增 **Language Consistency Reward**（计算 CoT 中目标语言词占比，直接与准确性奖励相加，以轻微性能代价换取人类可读性）。
3. **Stage 3：Rejection Sampling &amp; 重头 SFT（800k 数据，§2.3.3）**：在 Stage 2 收敛检查点上执行拒绝采样，从头微调 `DeepSeek-V3-Base` **2 epochs**：
   - **~600k 推理样本**：除规则验证题目外，引入 `DeepSeek-V3` 作为生成式裁判判断真值与预测一致性，并过滤掉语种混杂、冗长段落与代码块混乱的轨迹。
   - **~200k 非推理样本**：复用并扩展 DeepSeek-V3 在写作、事实 QA、自我认知与翻译等领域的 SFT 数据（复杂非推理任务由 V3 生成简短 CoT，简单问候如 `"hello"` 不加 CoT）。
4. **Stage 4：全场景 RL（§2.3.4）**：在推理规则奖励之外融合通用人类偏好对齐：**Helpfulness 仅评价 `<summary>` 部分**（避免干扰内部思考过程），**Harmlessness 评估含推理链与摘要在内的全输出**。

### 5.3 核心评测与蒸馏对比（§3 &amp; §4）

| 模型 | AIME 2024 (Pass@1) | MATH-500 (Pass@1) | GPQA Diamond | LiveCodeBench | Codeforces Rating |
| :--- | :---: | :---: | :---: | :---: | :---: |
| OpenAI-o1-1217 | 79.2 | 96.4 | **75.7** | 63.4 (`o1-0912`) | **2061**（论文引用公开值） |
| DeepSeek-V3 | 39.2 | 90.2 | 59.1 | 40.5 | 1134 |
| DeepSeek-R1-Zero | 71.0 (`cons@64` 86.7) | **95.9** | 73.3 | 50.0 | 1444 |
| **DeepSeek-R1** | **79.8** | **97.3** | 71.5 | **65.9** | 2029 (96.3% 分位) |
| R1-Distill-Qwen-32B | 72.6 | 94.3 | 62.1 | 57.2 | 1691 |
| Qwen2.5-32B-Zero-RL (§4.1) | 47.0 | 91.6 | 55.0 | 40.2 | — |

> **关键发现**：在 §4.1 *Distillation v.s. Reinforcement Learning*（Table 6）中，`Qwen2.5-32B` 直接经 10K+ 步纯 RL 训练在 AIME 2024 上仅达 `47.0%`，远低于从 DeepSeek-R1 蒸馏所得的 `72.6%`——表明突破小模型推理上限的核心在于由大基座通过 RL 发现的高阶思维模式并迁移，而非小模型独立探索。

### 5.4 未成功的探索总结（§4.2 Unsuccessful Attempts）

1. **Process Reward Model (PRM)**：难以定义通用推理中的显式步骤边界；在训练中途难以判断当前中间步骤绝对正确；引入模型型 PRM 会引发严重 Reward Hacking 且重训开销过大。
2. **Monte Carlo Tree Search (MCTS)**：Token 生成搜索空间远大于棋类游戏；若强行限制节点扩展会陷入局部最优；同时依赖价值网络（Value Model）精确评估中间状态本身极难训练。

---

## 6. AI Infra

DeepSeek-R1 论文主体聚焦于后训练与蒸馏方法学；其 RL 训练的底层系统架构（训练-推理混合引擎切换、vLLM/自研推理加速长序列采样、GRPO 无 Critic 省显存设计）承袭并演化自 DeepSeek-V2 与 DeepSeek-V3 的分布式平台：
- **显存解耦**：省去与 671B Policy 同规模的 Critic 模型及对应 AdamW 优化器状态，极大降低训练节点显存墙压力。
- **评估与采样口径**：由于长 CoT 推理使用 Greedy Decoding 会产生高重复率与检查点间剧烈波动（§3 Evaluation Setup），官方统一在 $T = 0.6$、$\text{top\_p} = 0.95$ 下采样 $k \in [4, 64]$ 条计算 $\text{pass@1} = \frac{1}{k}\sum_{i=1}^k p_i$。
- *更多早期 RL 系统与后续异步/Keep Routing 等大规模 RL Infra 优化参见 [DeepSeek-V3.2 解析](/llms/models/deepseek/deepseek-v3-2/) 与 [RL 训练基础设施专题](/llms/topics/infra/rl-training-infra/)*。
