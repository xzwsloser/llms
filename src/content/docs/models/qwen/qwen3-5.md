---
title: "Qwen3.5 & Qwen3.6 技术深度解析"
description: "原生早期融合多模态（27B–397B-A17B）：3:1 GDN + Gated Attention、Interleaved MRoPE、248,320 大词表、201 语种与百万环境异步 RL"
sidebar:
  order: 4
---

> **资料检索日期**：`2026-12-03`  
> **研究与核验状态**：已对照 `Qwen/Qwen3.5-397B-A17B`、`Qwen3.5-27B`、`Qwen3.5-35B-A3B`、`Qwen3.6-35B-A3B` 官方 `config.json` 与 `README.md` 完成核验；未公布详细指标（如 Qwen3.5 精确预训练总 Token 数与 RL 内部脚本）严格标注 `未公开`。

## 官方资料与源码索引

| 资料类型 | 说明 | 链接 |
| :--- | :--- | :--- |
| 官方技术博客与模型卡 | *Qwen3.5: Towards Native Multimodal Agents* (2026-02) | [Qwen Blog: Qwen3.5](https://qwen.ai/blog?id=qwen3.5) · [HF: Qwen3.5-397B-A17B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B) |
| 同系列开源权重 | `Qwen3.5-122B-A10B`、`35B-A3B`、`27B`（Dense）、`0.8B–9B` 与 `Qwen3.6-27B / 35B-A3B` | [HF: Qwen3.5-27B](https://huggingface.co/Qwen/Qwen3.5-27B) · [HF: Qwen3.6-35B-A3B](https://huggingface.co/Qwen/Qwen3.6-35B-A3B) |
| 官方配置文件 | `config.json`（含 `text_config` + `vision_config` + `mrope_interleaved`） | [HF: 397B config.json](https://huggingface.co/Qwen/Qwen3.5-397B-A17B/blob/main/config.json) |
| 全模态延伸报告 | *Qwen3.5-Omni Technical Report* (`arXiv:2604.15804`, 2026-04) | [arXiv:2604.15804](https://arxiv.org/abs/2604.15804) |

---

## 1. 模型概览（Qwen3.5 / 3.6 全家族谱系）

Qwen3.5 于 2026 年 2–4 月推出（`Qwen3.6-27B / 35B-A3B` 为 2026-11 同架构增量优化版），核心战略升级是**取消独立文本版与 VL 版分裂——所有 0.8B 至 397B 模型自预训练第一天起采用 Native Multimodal Early Fusion（原生早期多模态融合）**，并在主力尺寸中全面普及 `3:1 Gated DeltaNet + Gated Attention` 混合架构。

| 参数项 | Qwen3.5-27B (Dense) | Qwen3.5-35B-A3B | Qwen3.5-122B-A10B | **Qwen3.5-397B-A17B** |
| :--- | :---: | :---: | :---: | :---: |
| 模型类型 | 原生图文多模态 Dense | 原生图文多模态 MoE | 原生图文多模态 MoE | **原生图文多模态 MoE 旗舰** |
| 总参数量 / 激活参数 | `27 B` / `27 B` | `35 B` / `3 B` | `122 B` / `10 B` | **`397 B` / `17 B`** |
| 层数 (`L`) | `64` (`48 GDN + 16 Full`) | `40` (`30 GDN + 10 Full`) | `48` | **`60`** (`45 GDN + 15 Full`) |
| Hidden Size (`d`) | `5120` | `2048` | `3072` | **`4096`** |
| Attention (`Q / KV / d_h`) | `24 / 4 / d_h=256` | `16 / 2 / d_h=256` | — | **`32 / 2 / d_h=256`** |
| Gated DeltaNet (`QK / V / d_h`) | `16 / 48 / d_h=128` | — | — | **`16 / 64 / d_h=128`** |
| Experts (`路由+共享 / Top-K`) | Dense (`inter=17408`) | `256+1` / top-8 | `256+1` / top-8 | **`512 + 1` / top-10 (`inter=1024`)** |
| Vocabulary Size | `248,320` (Padded) | `248,320` | `248,320` | **`248,320`** (201 语种) |
| Context Length | `262,144` → `1M` | `262,144` → `1M` | `262,144` → `1M` | **`262,144` → `1,010,000`** |

*(注：`Qwen3.5-Plus` 为阿里云 Model Studio 托管版，原生支持 1M 上下文与自适应内置工具；`Qwen3.6-27B` 与 `Qwen3.6-35B-A3B` 保持 `qwen3_5` / `qwen3_5_moe` 架构配置不变，重点升级后训练与编码代理表现。)*

---

## 2. 模型架构

Qwen3.5 在 [Qwen3-Next](/llms/models/qwen/qwen3-next/) 的 3:1 GDN 混合骨干上引入四项关键进化：

1. **统一原生视觉-语言入口（`Qwen3_5MoeForConditionalGeneration`）**：配备原生 ViT 视觉编码器，图像与视频 Token 自预训练初期即与文本 Token 混排输入同一混合骨干（Early Fusion）。得益于纯端到端共享表征，397B 不仅比肩纯文本旗舰，而且全面超越前代外挂式视觉模型 `Qwen3-VL`（`README.md`）。
2. **Interleaved MRoPE（交错多维旋转位置编码）**：在每 4 层的全注意力（`full_attention_interval=4`, `partial_rotary_factor=0.25`）仅有的 **64 维**旋转子空间内，将时间-高度-宽度三维坐标按 `mrope_section = [11, 11, 10]`（2×11 + 2×11 + 2×10 = 64 维，**交错分配** `mrope_interleaved: true`）均分给不同频率波段，避免传统 MRoPE 将高度与宽度集中分配在偏低频段而削弱长视频跨帧对齐能力。
3. **GDN 宽度扩容 &amp; `attn_output_gate`**：相比 `Qwen3-Next`（`32` V heads），`Qwen3.5-397B` 将 Gated DeltaNet 的 Value 头扩倍至 **`64` 个**（16 QK / 64 V，`d_h=128`），强化线性记忆容量；全注意力层全面开启 `attn_output_gate = True` 与 Zero-Centered RMSNorm；同时将 MoE 专家数设为 **`512 + 1`**，单个专家中间维从 `512` 翻倍到 `1024`。
4. **多步 Multi-Token Prediction (MTP)**：`config.json` 显示 `mtp_num_hidden_layers = 1` 且共享主嵌入层，训练阶段同步以多步 MTP 提升序列密度与推理解码效率。

---

## 3. 参数量与状态显存核算

依据 `Qwen/Qwen3.5-397B-A17B/config.json` 核算语言主干：

| 模块 | 配置与核算依据 | 参数量 / 显存占用 |
| :--- | :--- | :---: |
| Embedding + LM Head | `248,320 × 4,096 × 2` (`tie=false`) | **`2.034 B`** |
| MoE FFN 全部 (60L) | `60 × (512×3×4096×1024 + 3×4096×1024 + 4096×1024)` | **`387.43 B`** |
| **单 Token 激活 MoE (10+1)** | `60 × (11 × 3×4096×1024 + 4096×1024)` | **`8.43 B`** |
| Attention (45L GDN + 15L Attn) + ViT + MTP | 含视觉编码器与多步 MTP 头 | **~`7.5 B`**（整机 **397 B** / 激活 **17 B**） |
| **Full-Attn BF16 KV Cache / Token** | `15` 个全注意力层 × `2` KV × `256` 维 × `2 B` | **`30.0 KiB / token`** |
| **GDN 恒定状态显存 (FP32)** | `45L × 64 V_heads × 128 × 128 × 4 B` | **`180.00 MiB / 并发序列`** |

对比仅前代的纯全注意力 `Qwen3-235B-A22B`（`188.0 KiB/tok`）：`Qwen3.5-397B` 总参数增大 **69%**，而随上下文增长的 KV Cache 反而**削减了 84%**。

---

## 4. 预训练

- **248,320 扩编多语种词表**：词表由 Qwen3 的 `151,936` 大幅扩张至 **`248,320`**（支持 **`201` 种语言与方言**），显著提升多语种与代码/多模态 Token 压缩率。
- **接近 100% 文本吞吐的多模态联合预训练**：通过均衡图文负载切分，实现近乎 100% 文本等价吞吐效率的图文交错与视频早期融合预训练；具体总预训练 Token 数与分阶段数据配比官方在当前发布卡片中 **`未公开`**。

---

## 5. 后训练（百万级 Agent 环境异步 RL）

- **百万环境异步强化学习**：将后训练重心从单纯数学竞赛扩展至涵盖真实浏览、终端编码、GUI 操作与多模态工具交互的**百万级规模 Agent 环境（Million-Agent Environments）**，结合渐进式难度课程任务分布，驱动模型完成多步复杂工具调用规划与自修复。
- **默认 Thinking 推理能力**：`Qwen3.5-397B` 原生具备思考/非思考推理能力，在 `BFCL-V4`、`HLE-Verified`、`AIME26` (`91.3`) 等基准全面追平或接近同期头部闭源系统（`README.md` 评测表）；具体 RL 损失系数与奖励权重细节 **`未公开`**。

---

## 6. AI Infra

- **多模态与文本吞吐对齐训练栈**：针对 ViT 编码器与 3:1 GDN 骨干的计算异质性做流水解耦，达成接近纯文本预训练的硬件利用效率（`README.md`）。
- **异步 RL 环境编排与混合推理部署**：通过异步框架将海量并发 Agent 沙盒执行与策略更新解耦；推理侧完整适配 vLLM/SGLang 对 `qwen3_5_moe` 混合状态的 Paged KV + 递归状态联合缓存管理及 MTP 投机解码。
