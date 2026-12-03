---
title: "Qwen（通义千问）家族架构与工程演进综述"
description: "从 Qwen1–2.5 Dense/GQA 到 Qwen3 QK-Norm、Qwen3-Next 3:1 GDN 混合、Qwen3.5 原生多模态及 Qwen3.8-Flash-Next / Qwen4 架构演进全景"
sidebar:
  order: 6
---

> **资料检索日期**：`2026-12-03`  
> **研究范围**：系统梳理 2023 年底至 2026 年 11 月 Qwen 全系列关键迭代。

![Qwen 全家族技术演进全景](/llms/diagrams/qwen/qwen-evolution.svg)

*图 1：Qwen（通义千问）七代架构演进时间线、激活稀疏率跃迁与 3:1 GDN 混合架构对 KV Cache 的根本性消减。资料来源：Qwen2.5/Qwen3/Qwen3-Coder-Next/Qwen3.8-Next 论文与各代 HF `config.json`（检索日期 `2026-12-03`）。*

---

## 1. 全代际关键参数对比全景表

| 模型版本 | 发布日期 | 总参数 | 单 Token 激活 | 核心架构特征 | 词表 | Context | BF16 KV / Tok |
| :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: |
| [Qwen2.5-72B](/llms/models/qwen/qwen-early-to-2-5/) | 2024-09 | `72.71 B` | `72.71 B` | Dense GQA-8 + QKV-Bias + ABF/YaRN/DCA | `152,064` | `128K` | `320.0 KiB` |
| [QwQ-32B](/llms/models/qwen/qwen-early-to-2-5/) | 2025-03 | `32.76 B` | `32.76 B` | Dense GQA-5 + 多阶段长 CoT RL 推理 | `152,064` | `128K` | `256.0 KiB` |
| [Qwen3-235B-A22B](/llms/models/qwen/qwen3/) | 2025-05 | `235.09 B` | `22.19 B` | 去 QKV-Bias + QK-Norm + 128E 无共享 MoE + 思考融合 | `151,936` | `128K` | `188.0 KiB` |
| [Qwen3-Next-80B-A3B](/llms/models/qwen/qwen3-next/) | 2025-09 | `~80 B` | `~3 B` | **3:1 GDN + Gated Attn** + 512+1 高稀疏 + Zero-RMSNorm | `151,936` | `256K→1M` | **`24.0 KiB`** (+72 MiB/seq FP32) |
| [Qwen3.5-397B-A17B](/llms/models/qwen/qwen3-5/) | 2026-02 | `~397 B` | `~17 B` | **原生早期融合多模态** + Interleaved MRoPE + 201 语种 | `248,320` | `256K→1M` | `30.0 KiB` (+180 MiB/seq FP32) |
| [Qwen3.8-2.4T-A95B](/llms/models/qwen/qwen3-8-and-qwen4/) | 2026-11 | `2.4 T` | `95 B` | 92L / `d=8192` Max 级首次开源 + `preserve_thinking` | `248,320` | `256K→1M` | `92.0 KiB` (+552 MiB/seq FP32) |
| [Qwen3.8-Flash-Next](/llms/models/qwen/qwen3-8-and-qwen4/) | 2026-08 报告 / 11 权重 | `125B`+`51B` (+`4B` MTP) | `6 B` | **QSA 微块稀疏** + **GR 门控残差** + 离线 N-gram + Muon | `248,320` | `256K→1M` | `24.0 KiB` (+108 MiB/seq FP32; QSA) |
| [Qwen4-Max](/llms/models/qwen/qwen3-8-and-qwen4/) | 2026-11 | `2.4 T` | `~71 B` | 闭源旗舰（继承 `qwen4_exp` 验证设计，内部 `未公开`） | `未公开` | **1M** | `未公开` |

---

## 2. Qwen 技术体系的四大核心主线

1. **序列混合与 KV 架构（与 DeepSeek MLA 截然不同的路线）**：
   DeepSeek 走“全部层保留 Softmax + 低秩压维度（MLA）+ 块稀疏（CSA2）”的路线；而 Qwen 从 `Qwen3-Next` 起坚定走向 **3:1 Gated DeltaNet + Gated Attention** 异构混合——直接用常数状态的线性递归取代 75% 层的 KV Cache，再在 `Qwen3.8-Flash-Next` 中为余下 25% 全局层引入微块压缩索引的 **QSA**（相比 DeepSeek `CSA2` 的跨层索引复用，Qwen 证明混合架构下层间相似度低，层内 `r=4` 微块压缩才是最优解）。
2. **归一化、门控与残差安定之道**：从 `Qwen2.5` 的 QKV-Bias，到 `Qwen3` 删去 Bias 并全面上马 **QK-Norm**，再到 `Qwen3-Next` 引入 **Zero-Centered RMSNorm** (`1+w`) 与注意力输出门控，最终在 `Qwen3.8-Flash-Next` 凝练为取消 $H_{\text{res}}$ 的 **Gated Residual (GR)**——直接以门控缩放取代外挂限幅，实现不靠 `qk-clip` / `SwiGLU-clip` 即可在 $4\times$ 学习率高压下零尖峰收敛。
3. **MoE 拓扑与存算解耦**：从 `1.5/2.5`（含共享专家）→ `Qwen3`（128 专家取消共享专家 + Global-Batch Balance）→ `Qwen3-Next/3.5/3.8`（扩展至 512 路由专家 + 恢复 1 共享专家，将激活比压至 `3%–4%`）→ `Flash-Next`（把词表知识剥离至 Host 预取的 **51B Layer-2 N-gram 表**，思想与 DeepSeek-V4.1 的 Engram 殊途同归）。
4. **优化器与后训练生态闭环**：预训练由 18T (Qwen2.5) → 36T (Qwen3) 扩充并转向 **Polar Express Muon + Canzona + 取消 Batch Warmup** 提效 9 倍训练 FLOPs；后训练经 `QwQ-32B`（纯推理 RL）、`Qwen3`（双模式融合 + Strong-to-Weak OPD）演进到 `Qwen3-Coder-Next / Qwen3.5 / Qwen3.8` 的 **MegaFlow / 800K 可执行沙盒与多脚手架格式泛化训练**。
