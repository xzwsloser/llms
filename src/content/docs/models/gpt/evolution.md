---
title: "GPT 家族演进总结"
description: "从 GPT-1 至 GPT-6.2 与开源 gpt-oss：四次范式跃迁、公开与闭源谱系对照及工程启示"
sidebar:
  order: 6
---

> **资料检索日期**：`2026-12-03`  
> **总览范围**：`GPT-1` (`2018-06`) → `GPT-2` (`2019-02`) → `GPT-3` (`2020-05`) → `InstructGPT` (`2022-03`) → `GPT-4` (`2023-03`) → `GPT-4o` (`2024-05`) → `o1` (`2024-12`) → `GPT-4.5` (`2025-02`) → `o3/o4-mini` (`2025-04`) → `gpt-oss` (`2025-08`) → `GPT-5` (`2025-08`) → `GPT-5.6` (`2026-07`) → `GPT-6 Astra` (`2026-09`) → `GPT-6.2` (`2026-11`)。

[![OpenAI GPT 系列技术演进全景图](/llms/diagrams/gpt/gpt-evolution.svg)](/llms/diagrams/gpt/gpt-evolution.svg)

图 1。GPT 各代公开技术节点与训练方法。来源为本文所列 OpenAI 论文、模型卡及官方发布。（资料检索日期 2026-12-03）。

---

## 一、八年四次范式跃迁

回顾 2018 至 2026 年 OpenAI 的技术路线，GPT 家族几乎定义了现代大语言模型发展的每一次主范式转折：

1. **第一次跃迁 — 大规模无监督预训练 Scaling（GPT-1 → GPT-3）**：
   - 验证了单纯堆叠 Decoder-Only Transformer（配合 GPT-2 的 **Pre-LN**、Byte BPE 与 GPT-3 的 `175B` 容量）就能从海量无标注文本中涌现出无需梯度更新的 **In-Context Learning** 能力。
   - 同时 GPT-3 率先采用**交替稠密 / 局部带状稀疏注意力**，这一思路在五年后再次现身于 `gpt-oss` 的交替 `SWA-128 / Full` 设计中。
2. **第二次跃迁 — RLHF 行为对齐与全模态统一（InstructGPT → GPT-4 → GPT-4o）**：
   - InstructGPT 以 `1.3B` 对齐模型击败 `175B` 原生基座，证实对齐目标（SFT + Bradley-Terry RM + PPO-ptx）与预训练规模同等关键；
   - GPT-4 构建起 $1/10000$ 算力外推大模型 Loss 的 **Predictable Scaling** 工程底座；
   - GPT-4o 打破 Whisper+LLM+TTS 级联瓶颈，用单一神经网络原生统一文本、图像与毫秒级语音，并将词表扩容至 `o200k_base` 极大提升跨语种效率。
3. **第三次跃迁 — 测试时计算强化学习与工具协同（o1 → o3 / o4-mini → gpt-oss）**：
   - 将计算投入重点由单一预训练扩展出“大规模 CoT 强化学习 + 测试时推理深度”双缩放曲线；
   - `o3` 将网络搜索、Python 解释器、图像裁切缩放直接内化进思考过程；`Deliberative Alignment` 让模型用思维链现场检索并遵守安全准则；
   - `gpt-oss-120b/20b`（`Apache 2.0`）则打破自 GPT-3 以来长达五年的完全闭源局面，向社区公开展示 OpenAI 在 **GQA 交替 SWA-128、Attention Sinks、Clamped SwiGLU、原生 MXFP4 MoE** 与 **Harmony + Variable Effort RL** 上的工程品味。
4. **第四次跃迁 — 快慢系统融合与 Critical 级安全基础设施（GPT-5 → GPT-5.6 → GPT-6.2）**：
   - `GPT-5` 用在线实时路由器将 `gpt-5-main` 与 `gpt-5-thinking` 合二为一，同时提出 `Safe-Completions` 取代僵化的二元拒答；
   - `GPT-5.6`（`Sol / Terra / Luna`）演进至细粒度算力与成本分级，而 `GPT-6 Astra` / `6.1 Sol` / `6.2` 则在网络漏洞发现（**Cybersecurity Critical**）与 **AI Self-Improvement（6.2 Astra High）** 领域倒逼行业建立了包括行为监测、反蒸馏防护、授权访问与 CoT 可审计性在内的全栈运行时治理系统。

---

## 二、全谱系代表模型核心规格对照（区分开源与闭源边界）

| 模型版本 | 发布日期 | 开源状态 | 架构与激活参数 | 上下文长度 | 核心标志性创新 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **GPT-1** | `2018-06` | 开源 | `117M` Dense (`12L, H=768`) | `512` | 无监督生成式预训练 + 下游微调 |
| **GPT-2 (XL)** | `2019-02` | 开源 | `1.54B` Dense (`48L, H=1600`) | `1,024` | Pre-LN 稳定化、Byte-level BPE |
| **GPT-3 (175B)** | `2020-05` | 闭源 | `175B` 交替 Dense/Sparse (`96L`) | `2,048` | `300B` tokens、In-Context Learning |
| **InstructGPT** | `2022-03` | 闭源 | `175B`（对比 `1.3B`/`6B`） | `2,048` | SFT + RM + `PPO-ptx` 三步 RLHF |
| **GPT-4** | `2023-03` | 闭源 | `未公开` | `8K` / `32K` | 可预测 Scaling、Vision、RBRM |
| **GPT-4o** | `2024-05` | 闭源 | `未公开` | `128K` | 端到端全模态（Text/Vision/Audio）、`o200k` |
| **OpenAI o1** | `2024-12` | 闭源 | `未公开` | `200K` | 隐藏 CoT 大规模 RL、Deliberative Alignment |
| **GPT-4.5** | `2025-02` | 闭源 | `未公开` | `128K` | 延续无监督预训练 Scaling、低事实幻觉 |
| **o3 / o4-mini** | `2025-04` | 闭源 | `未公开` | `200K` | CoT 内原生态多工具调用与“以图思考” |
| **gpt-oss-120b** | `2025-08` | **Apache 2.0** | `116.83B / 5.13B` Act MoE (`36L, 128E Top-4`) | `131,072` | 交替 SWA-128 + Sink + Clamped SwiGLU + MXFP4 (`60.8GiB`) |
| **gpt-oss-20b** | `2025-08` | **Apache 2.0** | `20.91B / 3.61B` Act MoE (`24L, 32E Top-4`) | `131,072` | `12.8GiB` 端侧部署、o3 同源 CoT RL |
| **GPT-5** | `2025-08` | 闭源 | `未公开` | `未公开`全详情 | `main` + `thinking` + 在线路由器、`Safe-Completions` |
| **GPT-5.3-Codex** | `2026-02` | 闭源 | `未公开` | `未公开`全详情 | 可打断 Steerable 编码智能体、网安 High 预设防护 |
| **GPT-5.6 (`Sol/Terra/Luna`)** | `2026-07` | 闭源 | `未公开` | `未公开`全详情 | 三档分级命名体系 + 推理算力滑动条 |
| **GPT-6 Astra / 6.2** | `2026-09~11` | 闭源 | `未公开` | `未公开`全详情 | **Cyber Critical** + **AI Self-Imp High (`6.2 Astra`)** + 抗蒸馏 |

---

## 三、架构与算法演进脉络深度对比

1. **开源与闭源的信息拼图方法论**：
   - 在 `GPT-4` 至 `GPT-6.2` 长周期闭源期间，外界无法核实诸如“GPT-4 究竟有几个 MoE 专家”之类的传闻（本库全部严格标为 `未公开`）；
   - 然而 `gpt-oss`（2025-08）开源代码（`openai/gpt-oss/gpt_oss/torch/model.py`）与技术报告为我们提供了一枚罕见的“高精度透视镜”——它直接证实了 OpenAI 极其青睐 **“50% 窄窗注意力（SWA-128）+ 50% YaRN 全注意力”** 与 **“极低延迟 4-bit MXFP4 MoE”** 的实用主义工程取舍，而非一味追求学术界的复杂新注意力算子，这也与同时期中国前沿实验室（DeepSeek MLA/DSA、Qwen3.8 GDN+Full、Kimi KDA）形成鲜明的技术路线分化。
2. **安全与对齐的螺旋上升**：
   - 行业早期安全对齐往往表现为“外挂过滤词 + RLHF 硬拒答”（易越狱、误杀多）；
   - OpenAI 在两年内连续完成了 **RBRM → Deliberative Alignment（思考内自审规则）→ Safe-Completions（约束下最大化实用）→ Agentic Guardrails + Misalignment Monitoring（行为审计与反监控规避）** 四代演进，最终支撑 `GPT-6` 在具备 High/Critical 级科研、生物与网安实力后仍保持可控在线服务。
