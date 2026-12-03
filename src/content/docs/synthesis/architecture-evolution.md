---
title: "大模型架构演化跨家族综合研究"
description: "横向对比 Qwen、DeepSeek、GLM、Kimi、MiniMax、GPT 与 Llama 七大家族在注意力压缩、线性混合、细粒度 MoE、残差/MTP 及原生多模态上的收敛路线"
sidebar:
  order: 1
---

> **资料检索日期**：`2026-12-03`  
> **研究视角**：贯穿 2018 至 2026 年底七大主流大模型家族架构谱系，揭示驱动计算密度、长上下文内存墙突破与模型容错率提升的底层数理与工程脉络。

[![七大家族大模型架构核心演进谱系](/llms/diagrams/synthesis/architecture-evolution.svg)](/llms/diagrams/synthesis/architecture-evolution.svg)

图 1。七个家族的注意力、专家和残差结构演进。来源为正文各家族报告与文末参考资料。（资料检索日期 2026-12-03）。

---

## 一、宏观收敛主线：为什么 2026 年的前沿架构殊途同归？

尽管 2018 至 2023 年间各大实验室尝试过 Post-LN vs Pre-LN、GEGLU vs SwiGLU、MHA vs MQA、Encoder-Decoder vs Decoder-Only 等多重路线，到 2026 年年底，所有主流万亿/准万亿前沿模型已经高度收敛于围绕 **“降 KV Cache、提激活效率、稳梯度传播、零开销投机采样”** 四大核心矛盾的工程演进。

### 1.1 第一主线：KV Cache 内存墙倒逼的三代注意力压缩革命

随着上下文长度从 `2K/4K` 跨越至 `128K`、`1M` 甚至 `10M`，推理 Decode 阶段的瓶颈早已由计算量彻底转为 **KV Cache 带宽墙与显存容量墙**：

| 演进世代 | 代表技术 | 核心思想 | 代表模型 &amp; BF16 全局 KV Cache 对比 |
| :--- | :--- | :--- | :--- |
| **第一代** | Standard MHA → **GQA** | 多个 Query 头共享一组 K/V 投影头 | `GPT-3 175B` (`4.5 MiB/t`) → `Llama-2-70B` (`320 KiB/t`) → `Llama-4` (`192 KiB/t`) |
| **第二代** | **MLA** (低秩键值联合压缩) | 将多头 K/V 压缩入低维潜向量 $c_t^{KV}$，利用矩阵吸收消去展开矩阵 | `DeepSeek-V2/V3` (`68.6 KiB/t`) · `GLM-5` (`70.3 KiB/t`) · `Kimi-K2` (`68.6 KiB/t`) |
| **第三代 A** | **Dynamic Sparse Attn (DSA / MSA)** | 引入极轻量化检索器选出 Top-k KV 块，长文本保持 $O(L \cdot k)$ 计算 | `DeepSeek-V3.2 / V4` (`Top-2048`) · `Kimi-K3.1-Pro` · `MiniMax-M3.1` (`MSA 100M`) |
| **第三代 B** | **3:1 线性注意力 / 滑窗混布 + NoPE** | 75% 层压缩至 $O(d^2)$ 常数固定态，仅保留 25% 全局层 + 去除 RoPE 泛化外推 | `MiniMax-01` (`7:1`) · `Qwen3.5/3.8` (`GDN 3:1`) · `GLM-5.3` (`GDN+DSA`) · `Kimi-K3` (`KDA+NoPE 24 KiB/t`) |

**关键跨家族对比结论**：
- **OpenAI (`gpt-oss`) &amp; Meta (`Muse Glimmer-30B`)** 选择了极致工程实用主义：不引入复杂的线性状态递归核，而是用 **1:1 SWA-128**（`gpt-oss`，全局 KV 压缩 50% + Attention Sinks）或 **3:1 SWA-2048 + 16:1 GQA + NoPE**（`Muse Glimmer-30B`，全局仅 `13 KiB/token`）换取与现成 FlashAttention/vLLM 生态 100% 兼容。
- **中国前沿阵营（DeepSeek / Kimi / Qwen / GLM / MiniMax）** 则大举推进硬件友好的代数创新：`MLA`、`Gated DeltaNet (GDN)`、`Kimi Delta Attention (KDA, DPLR/UT 提速 100%)` 与 `DSA/MSA` 稀疏索引，将 `2.8T` 级超大模型的每 token 线性递增 KV Cache 压低至令人惊叹的 **`24 KiB/token`（Kimi-K3）** 甚至 **`38 KiB` 级别**（DeepSeek-V4.1）。

---

## 二、第二主线：MoE 细粒度稀疏化与路由稳态工程

2024 年前流行的早期 MoE（如 Mixtral-8x7B）受限于粗粒度划分与辅助负载均衡损失（Auxiliary Loss）的梯度冲突。从 `DeepSeekMoE` 开始，全行业实现了三次关键进化：

1. **细粒度切分 + 共享专家隔离**：把原本巨大的专家按 $1/4$ 或 $1/8$ 拆分（如 `DeepSeek-V3` 256 选 8 + 1S；`GLM-5` 256 选 8 + 1S；`Qwen3.8` 高稀疏无共享或细粒度 MoE；`Kimi-K3` **896 选 16 + 2S**），使激活组合呈指数级增长；同时将跨领域高频通用语法/常识剥离到 **Shared Expert**，大幅避免路由专家冗余复刻通识知识。
2. **Aux-Loss-Free 动态偏置与 Sigmoid 亲和度**：传统 `aux_loss` 直接惩罚热门专家，会拖累交叉熵收敛；`DeepSeek-V3` 提出“仅微调路由阈值偏置 $b_i$、不将均衡项加入主反向梯度”的 **Aux-Loss-Free** 算法，随后被 `GLM-4.5~5.4` 与 `MiniMax-M3` 广泛采纳；`Kimi-K3` 进一步使用梯度更平缓的 **Quantile Balancing**。
3. **高阶通信压缩 `LatentMoE`（`Kimi-K3`）**：当专家数逼近千级时，EP `All-to-All` 的传输张量维度 $[T, H]$ ($H=7168$) 成为瓶颈。`Kimi-K3` 率先在进入专家之前先把路由 Token 投影至低秩潜空间再执行分发计算（**Normalized LatentMoE**），用更小矩阵通信完成 `896E` 路由调度。
4. **超简洁设计分支（`Llama 4` Top-1 &amp; `gpt-oss` 无共享）**：Meta 在 `Llama 4` 中实证仅激活 **Top-1 路由专家 + 1 个共享专家** 即可通过超大规模（40T tokens）预训练匹配多专家表现；而 `gpt-oss` 为极致适配 **MXFP4 4.25-bit 分块打包内核**，直接去掉共享专家并以 `128E Top-4` + 带截断偏置的 `Clamped SwiGLU`（`limit=7.0`）换取单张 80GB GPU 的极高计算密度。

---

## 三、第三主线：突破 Pre-LN 与单 Token 预测的天花板

### 3.1 从残差旁路单通道到深度注意力混合

Pre-LN 自 GPT-2 起几乎未曾改变，却随层数突破 90+ 层暴露出浅层与深层梯度稀释和表示坍塌（Representation Collapse）问题：
- **DeepSeek-V4 — Manifold-Constrained Hyper-Connections（`mHC`）**：将单一残差流扩宽为多路流，并利用 Sinkhorn 投影约束混合矩阵落在**双随机流形（Birkhoff 多胞形）**内，在不炸梯度的前提下实现跨层多路特征交互；
- **Kimi-K3 — Block Attention Residuals（`AttnRes`, `arXiv:2603.15031`）**：彻底用跨深度的 Softmax Query-Key 注意力替代固定权重 `+1` 残差求和，按 `12` 层分块总结，使高层特征能按需直取早期浅层表征。

### 3.2 MTP（Multi-Token Prediction）的双重红利

`DeepSeek-V3` 将单个 **MTP 模块**引入大规模预训练后，引发全行业跟进：
- **训练期稠密监督**：一步前向同时监督 $t+1, t+2, \dots, t+d$ 个未来 Token，相当于免费增加训练信号密集度与长程规划表征；
- **推理期免费投机草稿**：`DeepSeek-V3/V4`、`GLM-5`、`MiniMax-M2 (3×MTP)`、`MiniMax-M3 (7×MTP)` 与 `Kimi-K3 (EAGLE-3 兼容 4 层融合草稿头)` 均直接在生产服务中开启自投机解码，实现 **`1.8× ~ 2.5×` 无损解码提速**。

---

## 四、七大家族最新旗舰架构基因快照（2026-12-03）

| 家族 | 最新代表型号 | 注意力骨架 | FFN / MoE 拓扑 | 位置/残差/激活特性 |
| :--- | :--- | :--- | :--- | :--- |
| **DeepSeek** | `DeepSeek-V4.1-Flash` | `MLA + DSA` 联合稀疏 | `DeepSeekMoE` (Aux-Loss-Free) | **`mHC`** 残差流形超连接 + Multi-Token Prediction |
| **Qwen** | `Qwen3.8-Next / Qwen4-Max` | `3:1 GDN + Full Gated GQA` | 细粒度高稀疏 MoE (`Qwen4-Max` 闭源`未公开`) | `Zero-Centered RMSNorm` + `NoPE/RoPE` + 原生多模态 |
| **GLM** | `GLM-5.3-Flash / GLM-5.4` | `3:1 GDN + DSA/MLA` (5.4 细节`未公开`) | `256E/8A+1S` Aux-Loss-Free MoE | `QK-Norm` + `MTP` + 原生推理一体化 |
| **Kimi** | `Kimi-K3 / K3.1-Pro` | `3:1 KDA + Gated MLA/DSA (NoPE)` (`24 KiB/t`) | `896E/16A+2S Normalized LatentMoE` | **`Block AttnRes`** + `SiTU-GLU` (`β₁=4, β₂=25`) |
| **MiniMax** | `MiniMax-M3 / M3.1-Flash` | `3:57 MSA + Full GQA` (`100M` 极长窗) | `128E/4A+1S` Aux-Loss-Free MoE | `Clamped SwiGLU (α=1.702, limit=7)` + `GemmaNorm` + `7×MTP` |
| **GPT** | `gpt-oss-120b` / `GPT-6.2` | `gpt-oss`: 1:1 `SWA-128 + Full GQA`；`GPT-6`: `未公开` | `gpt-oss`: `128E/4A` MXFP4 MoE；`GPT-6`: `未公开` | `gpt-oss`: **Attention Sinks** + `Clamped SwiGLU`；`GPT-6`: 实时路由与 Safe-Completions |
| **Llama** | `Llama 4 Scout` / `Muse Glimmer` | `Scout`: 3:1 `iRoPE` (`10M`); `Glimmer`: `SWA+NoPE` (`13 KiB/t`) | `Scout`: `16E/1A+1S` (`128E` 交替 Dense)；`Glimmer`: Dense | Early Fusion ViT + 温度缩放 + `DFlash` 3.1× 投机 |
