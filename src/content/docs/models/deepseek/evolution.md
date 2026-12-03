---
title: "DeepSeek 家族架构与工程演进综述"
description: "从 DeepSeek LLM/MoE 到 V4.1-Flash：梳理注意力压缩（MHA→MLA→DSA→CSA/HCA→CSA2）、MoE 均衡路由、残差演进、推理 RL 与 AI Infra 的系统级脉络"
sidebar:
  order: 7
---

> **资料检索日期**：`2026-12-03`  
> **研究范围**：涵盖 2024-01 至 2026-09 DeepSeek 官方发布的全部关键代际模型，参数与效率数据均来自官方技术报告、`config.json` 及 `calc_params.py` 实测。

![DeepSeek 家族演进总览](/llms/diagrams/deepseek/deepseek-evolution.svg)

*图 1：DeepSeek 家族（2024.01–2026.09）技术演进时间线、参数规模对比与单 Token 全局 KV Cache 压缩跃迁。资料来源：DeepSeek 系列官方论文与模型配置（检索日期 `2026-12-03`）。*

---

## 1. 全代际关键规格全景表

| 模型版本 | 发布日期 | 总参数量 | 单 Token 激活 | 核心架构创新 | Context | 预训练量 | 全局 KV (每 Token) |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| [DeepSeek-LLM 67B](/llms/models/deepseek/deepseek-v2/) | 2024-01 | `67.43 B` | `67.43 B` | Dense Transformer + GQA-8 + 2T 缩放律 | `4K` | `2 T` | `389,120 B` (`380 KiB`) |
| [DeepSeekMoE 16B](/llms/models/deepseek/deepseek-v2/) | 2024-01 | `16.38 B` | `2.83 B` | 细粒度专家 (`64`) + 隔离共享专家 (`2`) | `4K` | `2 T` | `229,376 B` (`224 KiB`) |
| [DeepSeek-V2](/llms/models/deepseek/deepseek-v2/) | 2024-05 | `235.74 B` | `21.38 B` | **首创 MLA** + 设备受限路由 + GRPO 首用 | `128K` | `8.1 T` | `69,120 B` (`67.5 KiB`) |
| [DeepSeek-V3](/llms/models/deepseek/deepseek-v3/) | 2024-12 | `671.03 B` (`682.64B w/MTP`) | `37.55 B` | **Aux-Loss-Free** + `D=1` MTP + 细粒度 FP8 + DualPipe | `128K` | `14.8 T` | `70,272 B` (`68.6 KiB`) |
| [DeepSeek-R1](/llms/models/deepseek/deepseek-r1/) | 2025-01 | `671.03 B` | `37.55 B` | **纯 RL (R1-Zero)** + 四阶段冷启动拒绝采样 + 蒸馏 | `128K` | 沿用 V3 | `70,272 B` (`68.6 KiB`) |
| [DeepSeek-V3.2](/llms/models/deepseek/deepseek-v3-2/) | 2025-12 | `671.03 B+` | `37.55 B+` | **DSA 闪电索引器** + Scaling GRPO + Tool Thinking 留存 | `128K` | `+945.8 B` | `70,272 B` (加速长推理) |
| [DeepSeek-V4-Flash](/llms/models/deepseek/deepseek-v4/) | 2026 Mid | `284 B` | `13 B` | **mHC** + **CSA(4)/HCA(128)/SWA(128)** + Muon + FP4 MoE | **`1M`** | `32 T` | V3.2 的 **7%** (~`3.5 KiB` 级别) |
| [DeepSeek-V4-Pro](/llms/models/deepseek/deepseek-v4/) | 2026 Mid | **`1.6 T`** | `49 B` | 全层 MoE + Hash 前 3 层 + 10 教师全词表 OPD | **`1M`** | `33 T` | V3.2 的 **10%** |
| [DeepSeek-V4.1-Flash](/llms/models/deepseek/deepseek-v4-1-flash/) | 2026-09 | `552 B` + `196 B` Engram | **`8 B` Prefill / `16 B` Decode** | **CED (20+20)** + **CSA2 跨层共享** + FP4 Main KV + DSpark | **`1M`** | **`45 T`** | **`890 Bytes`** (**V1 的 1/437**) |

---

## 2. 五条核心技术演进主线

### 2.1 注意力与上下文压缩：从降维（MLA）到降长（DSA/CSA）再到降层（CSA2/CED）

DeepSeek 在 KV 压缩与长序列注意力上的突破呈现出清晰的**三维乘法压缩**逻辑：
1. **通道特征维压缩（V2 / V3）**：MLA 将多头 K/V 投影压缩到 $d_c = 512$ 联合潜空间，并通过解耦 RoPE（`64` 维）保证推理解码矩阵吸收不失效，打平约 2.25 组 GQA 的缓存开销。
2. **序列选择维降复杂度（V3.2）**：在 MLA 的 MQA 视图之上加装 ReLU FP8 Lightning Indexer（$H^I=64, d^I=128$），仅挑选 `Top-2048` 潜向量参与主注意力，把计算从 $\mathcal{O}(L^2)$ 压成 $\mathcal{O}(L\cdot 2048)$。
3. **序列压缩与混合尺度（V4）**：先对 KV 沿序列做 $m=4$ 重叠压缩（CSA）和 $m'=128$ 重压缩（HCA），再用 Shared-KV MQA 搭配对称逆向 $\operatorname{RoPE}(-i)$ 还原相对位置，并联 `n_win=128` 局部 SWA 与分组输出投影，推动上下文迈入 **1M** 时代。
4. **层间复用 + 编码解码结构 + FP4 存储（V4.1-Flash）**：通过 CED 让 Decode 全局 KV 直接投影自第 20 层 Encoder（Prefill 减半至 8B），再靠 CSA2 的 `Full / Reindex / Reuse` 跨层共享使 40 层全网仅存 4 个全局 KV 来源层，结合 Hierarchical Sparse Indexer 将深层索引降为 $\mathcal{O}(1)$ 并对 Main KV 实施 Post-RoPE QAT **FP4 量化**，最终实现 **`890 B/tok`** 与 **`1/8` SSD 持久缓存**（靠 SWA Bounded Replay）。

### 2.2 MoE 与条件记忆：精细化、无损均衡与存算解耦

- **V2 (160+2)** → **V3 (256+1)**：首创 **Auxiliary-Loss-Free** 动态偏置路由替代重型辅助惩罚，实现无 Token-Dropping 高质量收敛。
- **V4 (384+1)**：取消前层稠密 MLP，前 3 层切为 Hash 路由防震荡，门控从 Sigmoid 升级为 `sqrtsoftplus` 并配合 `SwiGLU [-10, 10]` 限幅及故障期 `Anticipatory Routing` 护航 1.6T 训练稳定性；专家权重进入 MXFP4 QAT 时代。
- **V4.1-Flash**：引入 **196B Engram 条件记忆** 与多模态独立均衡偏置，将死记硬背类 N-gram 查表知识从昂贵的 GPU MoE FFN 中剥离至确定性寻址表（可 RDMA 异步预取），进一步压低激活比（Decode 仅 `2.9%` 骨干激活）。

### 2.3 残差连接与预训练优化器演进

- **残差结构**：传统 Pre-RMSNorm 残差（V2/V3）→ **mHC**（V4，4 条并行流经 `20` 步 Sinkhorn-Knopp 投向 Birkhoff 双随机流形，保证 $\|B_l\|_2 \le 1$ 深度稳定）→ **Single-Pass mHC**（V4.1-Flash，通过移位消费 $A_{l-1}$ 解耦行内规约依赖，Mega-mHC 内核触及 $(2n+2)d$ 访存下界）。
- **优化器**：全 AdamW（V2/V3）→ **10 步混合 Newton-Schulz Muon** + AdamW（V4）→ **Head-wise Muon**（Q/K 按头独立正交预条件）+ **Sinkhorn-Balanced 动量更新**（专为 Embedding/Engram/LM Head 设计以取代二阶矩，V4.1-Flash）。

### 2.4 后训练范式演化：SFT 驱动 → 纯 RLVR → 全词表多教师 OPD

- **V2**：1.5M SFT + 两阶段 GRPO（偏向传统人类对齐）。
- **R1**：里程碑式验证无人工思维链标定下的 **RLVR（GRPO + 规则激励）** 自发涌现反思与顿悟，定型 `冷启动 SFT → 推理 RL → 拒绝采样全领域 SFT → 全场景 RL → 蒸馏` 蓝图。
- **V3.2**：打通多轮工具调用中的 **Thinking 留存机制** 与 `Scaling GRPO` 四大稳健性修正（Unbiased KL、Off-Policy Sequence Masking、Keep Routing、Keep Sampling Mask），辅以 8.5 万+自动化合成 Agent 环境。
- **V4 &amp; V4.1-Flash**：正式以 **Full-Vocabulary 多教师 OPD** 取代易遗忘的混合 RL 收尾阶段（只存教师末层隐状态在线算完整词表 KL），并升级至基于 DSec 百万并发沙盒、Sample-level 异步断点续采、可连续调节标量 `reasoning_effort ∈ [1, 100]` 的工业级智能体训练体系。

### 2.5 AI Infra 系统协同主线

从 V2 的 **HAI-LLM 无 TP 零气泡流水线**，到 V3 的 **细粒度 1×128 / 128×128 FP8 + DualPipe 双向调度 + 20-SM DeepEP 通信重叠**，再到 V4 的 **MegaMoE 波次融合核 + TileLang/Z3 + 按位批量不变性确定性算子 + 3FS DSec**，最终在 V4.1-Flash 上合流为 **EPD 三段分离部署、11-Kernel Reuse 解码与 10% Host DRAM SWA Bounded Replay**——构成大模型领域软硬件与算法联合设计的最高协同密度的开放工程标杆。
