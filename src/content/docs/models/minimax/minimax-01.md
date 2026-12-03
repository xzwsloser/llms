---
title: "MiniMax-01（Text-01 & VL-01）：7:1 闪电线性注意力与 4M 百万上下文实战"
description: "深度剖析稀宇科技 MiniMax-01 (arXiv:2501.08313) 的 456B/45.9B 架构、7:1 Lightning Attention-2 + GQA 混布、DeepNorm 缩放、LASP-2 序列并行与 512B 多模态续训。"
sidebar:
  order: 1
---

> **资料检索日期**：`2026-12-03`  
> **官方定位与代码区分**：本报告基于官方技术报告 [`arXiv:2501.08313`](https://arxiv.org/abs/2501.08313) 与 Hugging Face 仓库 [`MiniMaxAI/MiniMax-Text-01`](https://huggingface.co/MiniMaxAI/MiniMax-Text-01) 的 `config.json` 编写；论文标称含 32 专家总参 `456B`、激活 `45.9B`，本文亦对照 `config.json` 给出文本主干精算值（`446.40B / 38.71B`）。

![MiniMax-01 / M1 混合架构与 Lightning Attention 分块机制](/llms/diagrams/minimax/minimax-01-lightning.svg)

图 1。MiniMax-Text-01 的混合层序与 Lightning Attention 分块计算。与 [MiniMax-01 论文原图 3](https://arxiv.org/html/2501.08313v1#S2.F3) 对照，层数来自模型配置。（资料检索日期 2026-12-03）。

---

## 1. 模型概览：商用百亿级 MoE 率先跑通 1M–4M 线性混合架构

2025 年 1 月，MiniMax 成为业界首个将 **线性注意力（Lightning Attention-2）与 Softmax 注意力以 `7:1` 混布** 落地到 **`456B` MoE** 旗舰规模并全面开源的团队：目标直指在 **单台 8×80GB (640GB) 机器配合 W8A16/INT8 量化** 下流畅运行 **`1,000,000` (1M) 上下文** 并可外推至 **`4M`**。

| 架构规格条目 | MiniMax-Text-01 (官方 `config.json`) | 备注 / 计算口径 |
| :--- | :--- | :--- |
| **发布时间** | `2025-01-15` (`arXiv:2501.08313`) | 同步发布 `MiniMax-Text-01` 与 `MiniMax-VL-01` |
| **官方类名** | `MiniMaxText01ForCausalLM` | 70 层 Lightning + 10 层 Softmax GQA |
| **总参数 / 激活参数** | 论文 **`456B / 45.9B`** (`446.399B / 38.713B` 文本 cfg) | 差异源于全局辅助投影与规范统计口径 |
| **层数 $L$ / 隐维 $H$** | `80` (`70` 线性 + `10` 全注意力) / `6,144` | 每 7 层 Lightning 后接 1 层 Softmax GQA |
| **Attention Heads** | `64` Q Heads / `8` KV Heads ($d_h = 128$) | GQA 层 `Partial RoPE (rotary_dim=64, θ=10M)` |
| **归一化策略** | **Post-Norm** (`layernorm_*_alpha = 3.5565588`, $\beta=1.0$) | 严格对应 DeepNorm 缩放系数 $(2 \times 80)^{1/4} \approx 3.5566$ |
| **MoE 专家设计** | `32` 路由专家 (`num_experts_per_tok = 2`) | $d_{\mathrm{moe}} = 9,216$（大颗粒专家，无独立共享专家） |
| **Vocab / 上下文** | `200,064` / 训练 **`1M`** → 推理外推 **`4M`** (`10.24M` cfg 上限) | — |
| **显存占用 (BF16)** | GQA KV **`40.00 KiB / tok`** + 线性定长状态 **`140.00 MiB / seq`** | `1M` 上下文 KV 仅需 ~`40 GiB` |

---

## 2. 核心架构深度剖析

### 2.1 Lightning Attention-2：分块消除慢速 Cumsum（§2.2.1）

常规因果线性注意力（如 TransNormer $\mathbf{O} = \operatorname{Norm}((\mathbf{Q}\mathbf{K}^\top)\mathbf{V})$ 改写为右乘结合）一旦带入因果下三角掩码，就会退化成极其缓慢的跨序列 `cumsum` 扫描，导致实际吞吐在较短序列甚至慢于 FlashAttention-2。**Lightning Attention** 的工程破局在于按硬件友好的块大小 $B$ 切分序列，实施 **块内左乘 + 块间右乘**：
- **Intra-Block（块内左乘）**：对于当前分块内局部注意 $\mathbf{O}_{\text{intra}} = [(\mathbf{Q}_i\mathbf{K}_i^\top)\odot \mathbf{M}_{\text{causal}}]\mathbf{V}_i$，由于分块 $B$ 固定且极小，直接在 GPU 片上 SRAM 以稠密矩阵乘高占用率跑完；
- **Inter-Block（块间右乘）**：利用可分离核维护单一 $d_h\times d_h$ 状态矩阵 $\mathbf{KV}_i = \lambda^B \mathbf{KV}_{i-1} + \mathbf{K}_i^\top\mathbf{V}_i$，计算 $\mathbf{O}_{\text{inter}} = (\Lambda_{\text{decay}}\mathbf{Q}_i)\mathbf{KV}_{i-1}$。

整套过程 **零 `cumsum` 操作**，端到端推理在 NVIDIA H20 上实现了 **超过 `75%` 的 Model FLOPs Utilization (MFU)**。

### 2.2 7:1 混布与 DeepNorm Post-Norm 稳定缩放

- **7:1 混布比率（70 Lightning + 10 GQA-8）**：全线性模型在精确检索（NIAH / Long ICL）上存在有限状态容量天花板，每 7 层线性 Transnormer 插入 1 层 **Softmax GQA-8** 充当“全球索引与记忆刷新器”，既守住了 `40.00 KiB/tok` 的极薄 KV Cache，又在 Scaling Law 实验（70M–7B 训至 300B tokens，Table 2）中取得比纯 Softmax ($3.7087 C^{-0.0798}$) 与纯线性 ($3.5391 C^{-0.0768}$) 更低的 Loss 前沿（$3.4797 C^{-0.0763}$）；
- **Post-Norm 比例因子 `3.5565588`**：从 `config.json` 可见，MiniMax-01 对 Full Attention、Linear Attention 与 MLP 三路分别设置 `alpha = 3.5565588200778455`，恰为 $(2 \times 80)^{1/4}$，确保 80 层深网在残差叠加后的数值稳定性。

### 2.3 Global-Router MoE（§2.1）

针对微批极小下各 Expert Parallel (EP) 组内路由波动严重导致的 Token Drop 率过高问题，`MiniMax-01` 在路由分发前增加一步 **全 EP 组 All-Gather 统计全局各专家待处理 Token 数**（`Global Router`），在 Token-Drop 固定容量约束下显著降低有效特征丢失。

---

## 3. 系统工程：LASP-2 序列并行、Varlen Ring 与分离 P/D（§3）

1. **改进版 LASP（Linear Attention Sequence Parallelism）**：面对 `1M` 极长序列训练，跨 GPU 仅需交换固定大小的 $d\times d$ 局部线性状态矩阵，**通信字节数彻底脱离序列长度 $N$**；
2. **Varlen Ring Attention + Multi-Level Padding**：为每 8 层才出现一次的变长 Softmax GQA 避免冗余掩码计算，并针对 Lightning 推理手写融合 CUDA Kernel；
3. **分离式 Prefill / Decode（Separated P/D）**：在百万上下文服务场景下解耦高算力吞吐型预填充与低延时高显存带宽型解码，使 `MiniMax-Text-01` 的预填充耗时呈近线性扩展（对比 Llama3-70B 的二次陡增曲线，Fig. 2）。

---

## 4. 预训练与视觉扩展（§4–§6）

- **三阶段 1M 长上下文扩窗（§4.2）**：配以重复感知数据实验（验证语料重复次数对泛化折损）与奖励模型质量打分过滤；
- **MiniMax-VL-01**：在 `Text-01` 底座上接入轻量级 ViT 并经由 **4 阶段共 `512B` 图文 Token 持续训练**（涵盖 Caption、Description、Instruction 与用户体验精细对齐），实现原生多模态理解。

---

## 5. 关键文献与官方索引

- **MiniMax-01 Technical Report (arXiv:2501.08313)**: https://arxiv.org/abs/2501.08313
- **官方代码与权重**: https://github.com/MiniMax-AI/MiniMax-01 | [`MiniMaxAI/MiniMax-Text-01`](https://huggingface.co/MiniMaxAI/MiniMax-Text-01)
