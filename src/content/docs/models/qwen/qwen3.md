---
title: "Qwen3 技术深度解析"
description: "0.6B–235B-A22B 全谱系解析：QK-Norm 去 Bias、无共享专家 MoE、36T tokens/119 语种、Thinking Budget 与四阶段 Strong-to-Weak 蒸馏"
sidebar:
  order: 2
---

> **资料检索日期**：`2026-12-03`  
> **研究与核验状态**：已对照 `Qwen3 Technical Report` (arXiv:2505.09388)、`Qwen3-235B-A22B` 与 `Qwen3-32B` 官方 `config.json`、`README.md` 及 `calc_params.py` 核验。

## 官方资料与源码索引

| 资料类型 | 说明 | 链接 |
| :--- | :--- | :--- |
| 官方技术报告 | *Qwen3 Technical Report* (arXiv:2505.09388, 2025-05-14) | [arXiv:2505.09388](https://arxiv.org/abs/2505.09388) |
| 官方 GitHub / HF 集合 | `QwenLM/Qwen3` &amp; `Qwen/Qwen3-235B-A22B` / `Qwen3-32B` | [GitHub: Qwen3](https://github.com/QwenLM/Qwen3) · [HF: Qwen3-235B-A22B](https://huggingface.co/Qwen/Qwen3-235B-A22B) |
| 核心配置文件 | `config.json`（已下载至 `research/qwen/qwen3-235b-a22b/`） | [HF: 235B config.json](https://huggingface.co/Qwen/Qwen3-235B-A22B/blob/main/config.json) |

---

## 1. 模型概览（全系列 6 Dense + 2 MoE，Apache 2.0）

| 参数项 | Qwen3-32B (Dense 旗舰) | Qwen3-30B-A3B (MoE) | **Qwen3-235B-A22B (旗舰)** | 来源依据 |
| :--- | :---: | :---: | :---: | :--- |
| 发布时间 | 2025-04 / 报告 2025-05 | 2025-04 / 报告 2025-05 | **2025-04 / 报告 2025-05** | [arXiv:2505.09388](https://arxiv.org/abs/2505.09388) |
| 总参数量 (`calc_params.py`) | `32.762 B` | `30.5 B` | **`235.094 B`** | `calc_params.py` / Table 2 |
| 单 Token 激活参数 | `32.762 B` | `3.3 B` | **`22.191 B`** | `calc_params.py` |
| 模型层数 (`L`) | `64` | `48` | **`94`**（全 MoE 层） | `config.json`, Table 1–2 |
| Hidden Size (`d`) | `5120` | `2048` | **`4096`** | `config.json` |
| FFN / MoE Intermediate Size | `25,600` (Dense) | `768` (MoE) | **`1,536`** (MoE) | `config.json` |
| Attention Heads (`Q / KV`) | `64 / 8` (GQA) | `32 / 4` (GQA) | **`64 / 4`** (`16:1` GQA, `d_h=128`) | `config.json` |
| Experts (`路由 / Top-K`) | — | `128 / top-8`（**无共享专家**） | **`128 / top-8`（无共享专家）** | §2, `config.json` |
| Context Length | 预训 `32K`（支持 `128K`） | 预训 `32K`（支持 `128K`） | 预训 `32K`（`max_pos=40960`, 推理 `128K`） | §3.2, `config.json` |
| Vocabulary Size | `151,936`（常规 `151,669`） | `151,936` | **`151,936`** | §2, `config.json` |
| 预训练 Token 数 | **`36 T`**（119 语种） | **`36 T`**（119 语种） | **`36 T`**（119 语种） | §3.1 |
| BF16 KV Cache / Token | `256.00 KiB` | — | **`188.00 KiB`** (`192,512 B`) | `calc_params.py` |

*(同系列另含 `0.6B/1.7B/4B` 绑权重版与 `8B/14B` 非绑权重 Dense 版，Table 1。)*

---

## 2. 模型架构（§2）

![Qwen3 架构与四阶段后训练/蒸馏体系](/llms/diagrams/qwen/qwen3-thinking-arch.svg)

*图 1：Qwen3 核心架构变化（QK-Norm、无共享专家 MoE、Global-Batch 负载均衡）及四阶段混合思考后训练与 Strong-to-Weak 蒸馏路径。资料来源：arXiv:2505.09388 §2–§4（检索日期 `2026-12-03`）。*

### 2.1 三项关键架构调整（对比 Qwen2.5）

1. **移除 QKV-Bias + 引入 QK-Norm（`Dehghani et al., 2023`）**：放弃了 Qwen2/2.5 在注意力投影中保留的偏置项，改为对每个 Query 头和 Key 头在施加 RoPE ($\theta = 10^6$) 之前分别执行独立的 **per-head RMSNorm**：

$$
\begin{aligned}
\widetilde{\mathbf{q}}_{t,h}
  &= \operatorname{RoPE}_t\!\left(\operatorname{RMSNorm}(\mathbf{q}_{t,h};\boldsymbol\gamma_q)\right),\\
\widetilde{\mathbf{k}}_{t,g}
  &= \operatorname{RoPE}_t\!\left(\operatorname{RMSNorm}(\mathbf{k}_{t,g};\boldsymbol\gamma_k)\right).
\end{aligned}
$$

其中 $t$ 是 token 位置，$h$ 与 $g$ 分别为查询头和 KV 头，RoPE 的相位据 $t$ 选取。依据 [Qwen3 §2](https://arxiv.org/abs/2505.09388)（检索日期 2026-12-04）。

   这从根本上防止深层网络（如 `94` 层的 235B）注意力 logits 在 36T tokens 训练中失控增长。
2. **GQA 压缩率倍增**：`235B` 将 KV 头进一步压缩至 **`4` 个**（64 Q / 4 KV，即 16:1 GQA），在维持极深层数（94 层）的同时把 KV Cache 压在 `188 KiB/token`（甚至显著低于 80 层的 Qwen2.5-72B 所需 `320 KiB/token`）。
3. **Qwen3-MoE 取消 Shared Experts + Global-Batch Load Balancing**：
   - 与 `Qwen2.5-MoE` 和 `DeepSeekMoE` 保留独立常驻共享专家的做法不同，Qwen3-MoE 经过实验**明确去掉了 Shared Experts**，全部使用 `128` 个同构细粒度路由专家（每次 `top-8` 且启用 `norm_topk_prob=True`）。
   - 采用 **Global-Batch Load Balancing Loss**（`Qiu et al., 2025`，将专家分布统计窗口从单个微批/单个序列扩大到整批全局统计），使专家可以专注域级知识而不必被迫在每一条微批样本内强行均分。

---

## 3. 参数量与模型规模

运行 `calc_params.py` 对官方 `Qwen3-235B-A22B` 与 `Qwen3-32B` 的精确拆解：

| 模块 | Qwen3-32B (`64L, d=5120`) | Qwen3-235B-A22B (`94L, d=4096`) |
| :--- | :---: | :---: |
| Embedding + LM Head (`151936 × d`) | `1.556 B` | `1.245 B` |
| Attention 全部（含 QK-Norm） | `6.040 B` | `6.702 B` |
| Dense FFN / MoE FFN 全部 | `25.166 B` (Dense) | **`227.146 B`** (`94 × 128 × 3×4096×1536` + Gate) |
| **MoE 激活 FFN (94L top-8)** | `25.166 B` | **`14.243 B`** |
| **总参数 / 单 Token 激活** | **`32.762 B` / `32.762 B`** | **`235.094 B` / `22.191 B`** |

- **效率实证结论（§3.3）**：在同等 36T 语料下，Qwen3 MoE 基座仅用 **`1/5` 激活参数**即打平同代 Dense 基座，仅用 **`1/10` 激活参数**比肩前代 `Qwen2.5-72B` 稠密基座；Dense 系列亦实现跨档越级——`Qwen3-32B` 追平 `Qwen2.5-72B`。

---

## 4. 预训练（36T Tokens、多模态 PDF 抽取与实例级配比 §3.1–§3.2）

1. **语料规模翻倍与 119 语种**：总计 **`36 T`** tokens（较 Qwen2.5 翻倍），语言覆盖从 `29` 种猛增至 **`119` 种语言与方言**。
2. **多模态数据管线 + 全领域合成**：大规模使用 **`Qwen2.5-VL`** 识别海量 PDF 文档并用 `Qwen2.5` 提纯文本，新增**数万亿 tokens**高质文档语料；再用 `Qwen2.5 / Qwen2.5-Math / Qwen2.5-Coder` 合成教科书、问答、代码等数万亿级结构化语料。
3. **实例级数据配比（Instance-level Mixing）**：用自研多语种标注系统对超 30T tokens 在教育价值、学科领域、安全性等维度打标签，直接在**细粒度实例级别**通过小代理模型做配比寻优，而非粗糙的数据源级调节。
4. **三阶段预训练（§3.2）**：
   - **S1（General Stage, >30T tokens, `4K`）**：夯实通用知识与 119 语种基础；
   - **S2（Reasoning Stage, ~5T tokens, `4K`）**：大幅拉高 STEM、编程、推理与合成数据权重并加快 LR 衰减；
   - **S3（Long Context Stage, 数千亿 tokens, `32K`）**：`75%` 为 `16K–32K` 长文本 + `25%` 为 `4K–16K`，RoPE 基频经 ABF 提至 `10^6`，推理搭配 YaRN + DCA 实现 $4\times$ 外推（`128K`）。

---

## 5. 后训练：双模式融合与 Strong-to-Weak 蒸馏（§4）

### 5.1 旗舰模型的四阶段流水线（§4.1–§4.4）

1. **Stage 1: Long-CoT Cold Start（冷启动 SFT）**：经“查询过滤（由 `QwQ-32B` + 人工剔除易猜/多解/伪推理题）”与“样本过滤（排除错答/重复/混杂）”，注入高质量思维链格式。
2. **Stage 2: Reasoning RL**：在严格筛选出的 **`3,995` 个可验证高难题查询-答案对**上运行大 Batch 策略内 GRPO 探索，专注数学与代码深度推理上限。
3. **Stage 3: Thinking Mode Fusion（思考/非思考统一融合）**：将 Stage 2 产出的强推理数据与传统非思考指令数据按比例混合，通过 `/think` 与 `/no_think` 聊天模板标签让**单一模型无缝切换双模式**，同时自然习得 **Thinking Budget**（达到指定思维 token 上限时自动注入截断提示并直接归纳答案）。
4. **Stage 4: General RL**：在 20+ 领域使用三类混合奖励——规则验证器、带参考答案的模型裁判（`Qwen2.5-72B-Instruct` 评分）、无参考答案人类偏好 RM。

### 5.2 Strong-to-Weak Distillation（§4.5）

对于中小型号（`0.6B/1.7B/4B/8B/14B` Dense 与 `30B-A3B` MoE），阿里系统对比了直接跑 RL 与从旗舰教师蒸馏的效果：
1. **Off-policy Distillation**：先合并教师双模式输出做基础微调；
2. **On-policy Distillation (OPD)**：让学生自主在 `/think` 与 `/no_think` 模式下生成响应序列，对齐 `Qwen3-32B` 或 `Qwen3-235B-A22B` 教师模型的 logits（最小化 KL 散度）。
- **核心结论**：`Strong-to-Weak` 蒸馏不仅效果大幅反超纯小模型 RL，且**仅耗费约 `1/10` GPU 小时**即保留了原汁原味的思考预算可控性。

---

## 6. AI Infra

- **推理控制面与模板**：依托 ChatML 扩展的 `/think` 与 `/no_think` 硬/软切换标记及 `reasoning_parser` 实现双模式同权重热切，省去早期独立维护聊天版与推理版双份部署集群的显存与路由代价（§1）。
- **235B 4-KV 头友好调度**：`num_key_value_heads = 4` 支持 `TP=4` 时每卡恰好分得 `1` 份完整 KV 头（无需跨卡复制 KV Cache）；在 `2507` 后续更新版中更细化推出纯非思考/纯长思考专用优化变体。
