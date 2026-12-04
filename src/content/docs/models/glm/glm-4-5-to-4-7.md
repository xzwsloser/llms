---
title: "GLM-4.5 至 GLM-4.7-Flash：ARC MoE、Muon 优化器、Slime RL 与 MLA 试水"
description: "深度剖析 GLM-4.5 (355B/32B)、GLM-4.5-Air (107B/13B)、GLM-4.7 (200K/QK-Norm) 与 GLM-4.7-Flash (30B/3.9B MLA) 的架构、预训练与 Slime 混合强化学习流水线。"
sidebar:
  order: 2
---

> **资料检索日期**：`2026-12-03`  
> **官方定位与代码区分**：本报告依据 `GLM-4.5` 官方论文 [`arXiv:2508.06471`](https://arxiv.org/abs/2508.06471)、`GLM-4.7` 官方 Model Card 及 Hugging Face 官方配置文件（`zai-org/GLM-4.5`、`GLM-4.5-Air`、`GLM-4.7`、`GLM-4.7-Flash`）编写；文中精确参数量均以 `research/scripts/calc_params.py` 对官方 `config.json` 的核算为准，同时对照论文标称口径。

![GLM-4.5 到 GLM-5 / GLM-5.3-Flash 核心架构演进](/llms/diagrams/glm/glm-4-5-to-5-arch.svg)

图 1。GLM-4.5 至 GLM-5.3-Flash 的注意力与专家布局对照。来源为 GLM-4.5、GLM-5 技术报告与公开配置。（资料检索日期 2026-12-03）。

---

## 1. 模型概览：统一 ARC 能力与代际参数谱系

2025 年 7 月发布的 **GLM-4.5**（`arXiv:2508.06471`）是智谱从传统对话 Dense 模型全面转向 **“Deep Thin MoE + 统一 ARC（Agentic, Reasoning, Coding）”** 底座的分水岭。随后在 2025 年下半年至 2026 年初，团队同一底座迭代出 `GLM-4.6`（`200K` 上下文扩展）与 `GLM-4.7`（引入 **QK-Norm** 与三态思考模板），并推出采用 **Multi-head Latent Attention (MLA)** 的轻量高效版 **`GLM-4.7-Flash`**（作为 GLM-5 全面切换 MLA 的技术探路先锋）。

| 模型版本 | GLM-4.5 | GLM-4.5-Air | GLM-4.7 | GLM-4.7-Flash |
| :--- | :--- | :--- | :--- | :--- |
| **发布时间** | 2025-07 | 2025-07 | 2025-12 | 2026-01 |
| **官方架构类名** | `Glm4MoeForCausalLM` | `Glm4MoeForCausalLM` | `Glm4MoeForCausalLM` | `Glm4MoeLiteForCausalLM` |
| **论文标称规模** | `355B` / `32B` Active | `106B` / `12B` Active | `355B` / `32B` Active | `30B-A3B` |
| **Config 精确主干 / 含 MTP** | `352.798B` / `356.786B` | `106.852B` / `109.227B` | `352.798B` / `356.786B` | `29.943B` / `30.587B` |
| **Config 精确激活参数** | `33.633B` | `13.424B` | `33.633B` | `3.897B` |
| **层数 $L$ (Dense + MoE)** | `92` (`3 + 89`) | `46` (`1 + 45`) | `92` (`3 + 89`) | `47` (`1 + 46`) |
| **Hidden Size $H$** | `5,120` | `4,096` | `5,120` | `2,048` |
| **Attention 类型** | `GQA-8` (`96Q / 8KV`, $d_h=128$) | `GQA-8` (`96Q / 8KV`, $d_h=128$) | `GQA-8` + **QK-Norm** | **MLA** (`20H`, $d_c=512, d_r=64$) |
| **QKV Bias / QK-Norm** | `bias=true` / `qk_norm=false` | `bias=true` / `qk_norm=false` | `bias=true` / `qk_norm=true` | `bias=false` |
| **Partial RoPE 比例** | `0.5` (`64` 维旋转) | `0.5` | `0.5` | 解耦 RoPE (`192 nope + 64 rope`) |
| **MoE 专家结构** | `160 Routed + 1 Shared`, `Top-8` | `128 Routed + 1 Shared`, `Top-8` | `160 + 1`, `Top-8` | `64 Routed + 1 Shared`, `Top-4` |
| **专家中间层维 ($d_{\mathrm{dense}}/d_{\mathrm{moe}}$)** | `12,288` / `1,536` | `10,944` / `1,408` | `12,288` / `1,536` | `10,240` / `1,536` |
| **Router 机制** | Sigmoid + `noaux_tc` (`scale=2.5`) | Sigmoid + `noaux_tc` (`scale=1.0`) | Sigmoid + `noaux_tc` (`scale=2.5`) | Sigmoid + `noaux_tc` (`scale=1.8`) |
| **Context Length / Vocab** | `131,072` / `151,552` | `131,072` / `151,552` | `202,752` / `151,552` | `202,752` / `154,880` |
| **KV Cache (BF16)** | `368.00 KiB / tok` | `184.00 KiB / tok` | `368.00 KiB / tok` | **`52.88 KiB / tok`** |
| **预训练数据 / MTP 层** | `23T` tokens / `1` MTP 层 | `23T` tokens / `1` MTP 层 | 延续基座 + 后训练增强 | 未公开独立总 Token 数 / `1` MTP |

---

## 2. 网络架构深度剖析

### 2.1 “减宽增深”的 GQA-8 设计与 Partial RoPE

在 `GLM-4.5`（`arXiv:2508.06471 §2.1`）中，设计团队反其道而行之：**未增大单层宽度（$H=5120$ 反而比许多同体量模型更窄），而是将层数拉深至 92 层**（前 3 层 Dense，后 89 层 MoE）。官方消融指出，深而窄的 MoE 结构配合细粒度专家划分在推理、代码基准上显著优于浅宽设计。

注意力层采用 **GQA-8 (`96Q / 8KV`, $d_h=128$)** 并在 Q/K 上施加 **`partial_rotary_factor = 0.5`**（仅前 64 维做 RoPE 旋转）。与 `GLM-4` 一致，注意力投影保留 `attention_bias=true`。单 token 的 KV Cache 占用为：

$$
M_{\mathrm{KV}}^{(\mathrm{tok})}=92\cdot2\cdot8\cdot128\cdot2\,\mathrm{B}=376{,}832\,\mathrm{B}=368\,\mathrm{KiB}.
$$

而在 `GLM-4.7` 中，配置从 `131K` 扩展至 `202,752` 并延续 **`use_qk_norm = true`**，有效抑制深层推理/长序列下 Query-Key 点积的 logits 漂移；至 `GLM-4.7-Flash`（`Glm4MoeLiteForCausalLM`），智谱首次在大规模公开系列中用 **MLA (`kv_lora_rank=512`, `q_lora_rank=768`, `qk_nope=192`, `qk_rope=64`, `v_head_dim=256`, `20 heads`)** 替换 GQA，将 47 层模型的 KV Cache 压缩至仅 **`52.88 KiB / token`**，为下一代 `GLM-5` 全面上马 `MLA-256 + DSA` 铺平道路。

### 2.2 Loss-Free Sigmoid MoE 与 MTP 投机层

`GLM-4.5` 全面采用细粒度混合专家（`160 Routed + 1 Shared`，Top-8 激活，$d_{\mathrm{moe}}=1536$），并遵循无辅助损失（Loss-Free）负载均衡路由范式（`scoring_func="sigmoid"`, `topk_method="noaux_tc"`）：

$$
\begin{aligned}
s_{t,i} &= \sigma(\mathbf{e}_i^{\top}\mathbf{x}_t),\\
\mathcal{I}_t &= \operatorname{TopK}\bigl((s_{t,i}+b_i)_{i=1}^{160},8\bigr),\\
g_{t,i} &=
\begin{cases}
\displaystyle\alpha_{\mathrm{scale}}\frac{s_{t,i}}{\sum_{j\in\mathcal{I}_t}s_{t,j}}, & i\in\mathcal{I}_t,\\
0, & i\notin\mathcal{I}_t.
\end{cases}
\end{aligned}
$$

其中 $\operatorname{TopK}$ 返回专家索引，$\sigma$ 是 Sigmoid，$\mathbf{e}_i$ 是第 $i$ 个专家的路由向量。路由偏置 $b_i$ (`e_score_correction_bias`) 在训练过程中依据专家负载动态微调而不进入反向梯度，`GLM-4.5 / 4.7` 中 `routed_scaling_factor` 设为 `2.5`。此外全系均配备 **1 层 Multi-Token Prediction (MTP) 模块**，推理时作为轻量 Draft 头实现投机解码加速。

---

## 3. 参数量拆解与对比（`calc_params.py` 实测）

| 模块分类 | `GLM-4.5` (`352.8B`) | `GLM-4.5-Air` (`106.9B`) | `GLM-4.7-Flash` (`29.9B`) |
| :--- | :--- | :--- | :--- |
| **Embedding + LM Head** | `1.552B` (`0.776B × 2`) | `1.242B` (`0.621B × 2`) | `0.634B` (`0.317B × 2`) |
| **Attention 总计** | `12.543B`（每层 `136.33M`） | `5.017B`（每层 `109.07M`） | `1.023B`（MLA 每层 `21.76M`） |
| **前置 Dense MLP** | `0.566B`（3 层） | `0.134B`（1 层） | `0.063B`（1 层） |
| **MoE 总计 / 激活** | `338.136B` / `18.971B` | `100.459B` / `7.031B` | `28.223B` / `2.177B` |
| **MTP 模块（独立附加）** | `3.988B` | `2.375B` | `0.644B` |
| **总参数 (Main / +MTP)** | `352.798B` / `356.786B` | `106.852B` / `109.227B` | `29.943B` / `30.587B` |
| **单 Token 激活参数** | **`33.633B`** | **`13.424B`** | **`3.897B`** |

---

## 4. 预训练与 Muon 优化器（23T Tokens）

`GLM-4.5` 预训练总计消耗 **`23T` Tokens**（`arXiv:2508.06471 §2.2`），结构上分为三大阶段：

1. **15T 通用预训练**：使用网页、百科、书籍等多源高质量筛选语料构建全面知识与语言底座；
2. **7T 代码与推理专项阶段**：大幅上调源码（GitHub/PR/Issue）、数学及 STEM 推理语料比重；
3. **1T+ Mid-Training（上下文扩展至 128K & Agentic 轨迹）**：包含基于真实软件工程 Issue-PR 拼接（Repo 级长序列）及合成搜索/代码代理长轨迹数据，并在 GLM-4.6/4.7 继续拉长至 `200K`。

### Muon 优化器工程配方

`GLM-4.5` 在 355B 大规模 MoE 训练中混合使用 **Muon（针对注意力/MLP 矩阵参数）** 与 **AdamW（针对 Embedding、LM Head、Bias 与一维 Norm）**：
- 通过 **5 步 Newton-Schulz 正交化迭代** 近似计算梯度的极分解，迫使各奇异值更新步长均一，在同算力下加快收敛并抑制病态方向振荡；
- 对 MoE 专家权重采用均匀独立正交化与专门的 RMS 尺度匹配（配以 Cosine 学习率调度），从而稳定完成 23T Token 的低抖动扩展。

---

## 5. 后训练范式、思考模式与 Slime 框架首秀

### 5.1 混合推理与三态思维流（GLM-4.5 → GLM-4.7）

`GLM-4.5` 打破了“推理模型与通用/代理模型分家”的格局，通过 **Cold-Start SFT + 64K 单阶段长程 RL + 迭代自蒸馏（Iterative Self-Distillation）** 在单一模型内融通思考与直答：
- **GLM-4.5 首创 Interleaved Thinking**：模型在每轮响应与工具调用（采用简洁 XML `<tool_call>` 模板）之间交错插入 `<think>` 推理链；
- **GLM-4.7 进一步引入 Preserved Thinking 与 Turn-level Thinking**（见官方 Model Card）：
  - **Preserved Thinking**：在 Coding Agent 多轮对话中保留所有历史思维块而不丢弃重建，大幅减少长程软件工程中的上下文遗忘与逻辑断裂（`SWE-bench Verified` 从 GLM-4.6 的 `68.0%` 升至 `73.8%`，`Terminal Bench 2.0` 从 `24.5%` 跃升至 `41.0%`）；
  - **Turn-level Thinking**：允许同一会话中按轮次开关思考，兼具低延时闲聊与高难度深推能力。

### 5.2 三轨强化学习与混合奖励体系（§3.3–§3.4）

- **Reasoning RL**：采用 64K 输出长度的 **单阶段课程式 RL**（非渐进扩窗），配以 **Dynamic Temperature 调节**（随训练推进动态调节采样温度以平衡探索与收敛）及去除 KL 惩罚、高难度裁剪增强的 GRPO 变体；
- **General RL**：划分 7 大类/151 细类的 **Instruction Following RL**、步级/端到端多轮 **Function Calling RL**（含 MCP Server 自动合成工具任务）以及专门针对低频“语言混杂/死循环”的 **Pathology RL**（精准筛选易触发病态输出的提示词集中惩罚）；
- **Agentic RL**：在真实代码沙盒与浏览器环境中长程滚动采样，训练专家模型后再蒸馏回主模型。

### 5.3 开源基础设施：Slime 混合异构架构（§3.5 Fig. 10）

智谱同步开源了自研 RL 训练框 **`THUDM/slime`**，由 **Training (Megatron)**、**Rollout (SGLang + Router)** 与 **Data Buffer** 三部分通过 **Ray** 统一调度：
- **同域同步 vs 解耦异步双模合一**：对于数学/代码等轨迹长度较均衡的任务，采用 **Colocated 同步模式**（训练与推理共享 GPU 消除空闲）；对于极度长尾、含大量容器交互的 SWE Agent 任务，则切换为 **Disaggregated 异步解耦模式**，独立调度高并发 Docker 沙盒与专用 Rollout GPU，彻底消除同步等待气泡；
- **在线块级 FP8 Rollout**：权重同步下发至 SGLang 前执行 **BF16 → 在线 Block-wise FP8 量化**，显著加快 RL 采样吞吐。

---

## 6. 官方权威基准表现与技术局限

在 `GLM-4.5` 与 `GLM-4.7` 官方评测中：
- `GLM-4.5`（355B/32B）在 12 项 ARC 基准均值位列当时综合第 3、Agent 第 2（`TAU-Retail 79.7%`、`BFCL V3 77.8%`、`AIME 24 91.0%`、`SWE-bench Verified 64.2%`）；
- `GLM-4.7` 凭借 `QK-Norm` 与 `Preserved Thinking` 跃升至 `SWE-bench Verified 73.8%`、`SWE-bench Multilingual 66.7%`、`HLE (w/ Tools) 42.8%`、`AIME 25 95.7%`、`τ²-Bench 87.4%`；
- **架构瓶颈**：受限于 `GQA-8` 在 200K 上下文下高达 `368 KiB/token` 的 KV Cache 占用，以及 92 层过深导致的大规模 Expert Parallelism (EP) 跨卡通信延迟，直接催生了 `GLM-4.7-Flash` 的 MLA 验证以及下一代 `GLM-5` 的架构重构。

---

## 7. 关键文献与官方资源索引

- **GLM-4.5 Technical Report (arXiv:2508.06471)**: https://arxiv.org/abs/2508.06471
- **官方代码与 RL 框架**: https://github.com/zai-org/GLM-4.5 | https://github.com/THUDM/slime
- **Hugging Face 官方模型与配置**: [`zai-org/GLM-4.5`](https://huggingface.co/zai-org/GLM-4.5) | [`zai-org/GLM-4.5-Air`](https://huggingface.co/zai-org/GLM-4.5-Air) | [`zai-org/GLM-4.7`](https://huggingface.co/zai-org/GLM-4.7) | [`zai-org/GLM-4.7-Flash`](https://huggingface.co/zai-org/GLM-4.7-Flash)
