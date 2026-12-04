---
title: "Llama 家族演进总结"
description: "从 LLaMA-1 奠定开源标准件、Llama 2/3 Dense Scaling 与 4D 并行，到 Llama 4 原生多模态 MoE 与 2026 Muse 转向"
sidebar:
  order: 4
---

> **资料检索日期**：`2026-12-03`  
> **演进全景**：`LLaMA-1` (`2023-02`) → `Llama 2` (`2023-07`) → `Llama 3/3.1/3.3` (`2024-04~12`) → `Llama 4 Scout/Maverick` (`2025-04`) → `Muse Glimmer-30B / Spark` (`2026-08`)。

[![Meta Llama 家族四代演进路线图](/llms/diagrams/llama/llama-evolution.svg)](/llms/diagrams/llama/llama-evolution.svg)

图 1。Llama 各代公开的架构与训练变更。来源为本文所列 Meta 论文、模型卡与官方发布。（资料检索日期 2026-12-03）。

---

## 一、全代际技术坐标对比表

| 世代与代表型号 | 发布时间 | 架构类型 | 总参数 / 激活参数 | 上下文长度 | 词表规模 | 预训练规模 | 核心工程与算法突破 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **LLaMA-1-65B** | `2023-02` | Dense (MHA) | `65.29B` / `65.29B` | `2,048` | `32,000` | `1.4T` | 收敛 **RMSNorm + SwiGLU + RoPE** 开源三大标准件；推广推理最优多训 |
| **Llama-2-70B** | `2023-07` | Dense (**GQA-8**) | `68.98B` / `68.98B` | `4,096` | `32,000` | `2.0T` | 34B/70B 率先大规模启用 GQA 降 8× KV；5 轮 `RS + PPO` + `Ghost Attention` |
| **Llama-3.1-405B** | `2024-07` | Dense (GQA 16:1) | `405.85B` / `405.85B` | `128,000` | `128,256` | `15.6T` | 16K H100 **4D 并行** (`3.8×10²⁵ FLOPs`)；6 阶段 128K 扩展 + 退火 + **DPO** |
| **Llama-4-Scout** | `2025-04` | 原生多模态 MoE | `107.77B` / `17.17B` *(+ViT ~109B)* | **`10M`** | `202,048` | `~40T` | **Early Fusion** + **iRoPE** (3:1 Chunk-8K + NoPE 温度缩放；全量 192 KiB/t，12 全局层 48 KiB/t) |
| **Llama-4-Maverick** | `2025-04` | 交错 MoE / Dense | `400.71B` / `17.19B` *(+ViT ~402B)* | `1M` | `202,048` | `~22T` | `24 MoE (128E) + 24 Dense` 交替；原生 FP8 + Behemoth 在线 Codistillation |
| **Muse Glimmer-30B** | `2026-08` | 多模态 Gated Dense | `29.6B` / `29.6B` *(含 1.8B ViT；文本骨干 27.85B)* | `131,072+` | `202,048` | 蒸馏自 `Muse Spark` | 3:1 `SWA-2048` + 全局 NoPE + GQA 16:1 (`13 KiB/t`) + **DFlash** 3.1× 加速 |

---

## 二、五大技术主线演化规律

1. **Dense 到 MoE 与交替稠密设计**：
   - `LLaMA-1` 至 `Llama 3.1` 连续三代坚定打磨纯 Dense 架构，将 `405B` 与 `15.6T` tokens 推到物理极限（单 token KV Cache 高达 `504 KiB`、单步激活全参开销巨大）；
   - `Llama 4` 终于全面拥抱细粒度 **Top-1 + Shared Expert MoE**，仅用 `17B` 激活参数即实现超越 `405B Dense` 的多模态实力。但耐人寻味的是，当 Meta 在 `2026-08` 为消费级端侧显卡打造 24GB 极限 Agent 模型 `Muse Glimmer-30B` 时，反而回到 **52 层 Dense + 16:1 GQA + 3:1 SWA**，以便彻底躲开 MoE 巨额显存权重驻留问题。
2. **位置编码与长上下文的三级跨越**：
   - `LLaMA-1/2`：标准 RoPE（$\theta=10{,}000$），上限仅 `2K–4K`；
   - `Llama 3.1`：$\theta=500{,}000$ + 分段频率波长缩放 + 6 步渐进训练 → **`128K`**；
   - `Llama 4 Scout`：**iRoPE（Interleaved RoPE &amp; NoPE）**——3 层 8K 局部块内做 RoPE，第 4 层做全序列 NoPE 搭配对数位置温度增益 `1 + 0.1 ln(1 + floor((p+1)/8192))` → 在极低计算增长下直达 **`10M` Tokens**。
3. **KV Cache 持续降维压缩轨迹**：
   - `65B MHA (2,560 KiB/tok)` → `70B GQA-8 (320 KiB/tok)` → `405B GQA 16:1 (504 KiB/tok)` → `Llama 4 17B-MoE (192 KiB/tok)` → `Muse Glimmer-30B (52L × 39 SWA-2048 封顶 78MiB + 13 Full 仅 13 KiB/tok)`。
4. **后训练范式三次转弯**：
   - `Llama 2`（Rejection Sampling + 5 轮双 RM PPO + Ghost Attention）→ `Llama 3`（全盘改用 6 轮 RS + SFT + 轻量 DPO + 模型权重平均，舍弃重型 PPO）→ `Llama 4`（删去一半简单 SFT 防止抑制探索，彻底以 **Lightweight SFT → Continuous Online RL → Lightweight DPO** 为主体）。
5. **开源生态与商业策略分化**：
   - 从最初仅限研究权重的 LLaMA-1、到开创生态标准的 Llama 2/3（700M MAU 社区协议），再到 `2025–2026` 因 `Behemoth` 搁置与 Meta Superintelligence Labs 成立转向以闭源 **`Muse Spark`** 主导 API、以 Apache 2.0 **`Muse Glimmer-30B`** 专注端侧 Agentic 推理。Meta 的路径深刻折射了全球大模型竞争中“前沿闭源探路 + 高效小体量开源普惠”的新常态。
