---
title: "GLM-130B 至 GLM-4（0414）：双向填空、DeepNorm、GQA-2 与长上下文对齐"
description: "梳理智谱 GLM 家族从 GLM-130B 双向自回归填空、ChatGLM-6B/2/3 到 GLM-4-9B/32B-0414 的架构重构、训练稳定性工程与 All Tools 工具智能体演进。"
sidebar:
  order: 1
---

> **资料检索日期**：`2026-12-03`  
> **官方定位与代码区分**：本报告基于 `GLM-130B` (`arXiv:2210.02414`)、`GLM-4` (`arXiv:2406.12793`) 官方技术报告，以及 Hugging Face 官方仓库 [`THUDM/glm-4-9b`](https://huggingface.co/THUDM/glm-4-9b) 与 [`THUDM/GLM-4-32B-0414`](https://huggingface.co/THUDM/GLM-4-32B-0414) 的 `config.json` 编写；参数量均由 `research/scripts/calc_params.py` 结合官方配置精确核算。

![GLM 家族架构与训练范式代际演进图](/llms/diagrams/glm/glm-evolution.svg)

图 1。GLM 早期架构位于图的左侧。来源为 GLM-130B 与 GLM-4 技术报告。（资料检索日期 2026-12-03）。

---

## 1. 家族代际概览与历史坐标

2022 年至 2025 年初，智谱 AI（Zhipu AI / THUDM）完成了从早期 **双向前缀填空骨干（GLM Backbone）** 到 **纯自回归高性价比长上下文架构（GLM-4 系列）** 的关键转型：

1. **GLM-130B（2022-08，arXiv:2210.02414）**：立足于 96 台 `DGX-A100 (8×40GB)` 集群的硬件边界，提出基于 `DeepNorm`、`Embedding Gradient Shrink (EGS)` 与 `INT4` 免后训练量化的 130B 中英双语开源基座；
2. **ChatGLM-6B / ChatGLM2-6B / ChatGLM3-6B（2023）**：从 `ChatGLM-6B`（`2K` 上下文、`DeepNorm`）演化到 `ChatGLM2-6B`（引入 `MQA`、`FlashAttention`、`SwiGLU`、`32K` 上下文），再到 `ChatGLM3-6B` 原生支持 Function Call 与 Code Interpreter；
3. **GLM-4-9B（2024-06，arXiv:2406.12793）**：完全转向极简高效自回归工程规范，引入 **仅保留 QKV Bias**、**RMSNorm + SwiGLU**、**GQA-2 (`32Q / 2KV`)** 与 `150K`（精确词表 `151,552`）融合 BPE 词表，提供 `128K` 与 `1M` 长上下文版本；
4. **GLM-4-32B-0414 / GLM-Z1-32B（2025-04）**：参数扩至 `32.565B`（61 层、`H=6144`、`48Q / 2KV`），引入 **50% Partial RoPE** 并移除全部注意力 Bias（`attention_bias=false`），同时衍生出聚焦长思维链推理的 `GLM-Z1-32B`。

### 1.1 代表性模型配置对比表

| 模型版本 | GLM-130B | ChatGLM2-6B / 3-6B | GLM-4-9B (128K / 1M) | GLM-4-32B-0414 |
| :--- | :--- | :--- | :--- | :--- |
| **发布时间** | 2022-08 | 2023-06 / 2023-10 | 2024-06 | 2025-04 |
| **模型类型** | 双向填空 Dense (`[MASK]`/`[gMASK]`) | Prefix/Causal Dense | Causal Dense (`GlmForCausalLM`) | Causal Dense (`Glm4ForCausalLM`) |
| **总参数量（精确核算）** | ~130B (`12,288` 隐维，70 层) | ~6.2B | `9.400B` | `32.565B` |
| **层数 $L$ / 隐维 $H$** | $L=70$（流水线头尾减层），$H=12288$ | $L=28$，$H=4096$ | $L=40$，$H=4096$ | $L=61$，$H=6144$ |
| **FFN 中间层维 $d_{\mathrm{ffn}}$** | GeLU GLU | SwiGLU ($13696$) | SwiGLU (`13696`, $\approx 3.34H$) | SwiGLU (`23040`, $3.75H$) |
| **Attention 结构** | MHA | MQA (`32Q / 2KV`) | GQA (`32Q / 2KV`, $d_h=128$) | GQA (`48Q / 2KV`, $d_h=128$) |
| **QKV Bias / Norm** | `DeepNorm` + Bias | `RMSNorm` + QKV Bias | `RMSNorm` + QKV Bias | `RMSNorm` + 无 Bias |
| **位置编码 (RoPE)** | 1D RoPE | 1D RoPE | 2D / 扩展 RoPE (`base=10000`) | 50% Partial RoPE (`base=10000`) |
| **Context Length** | `2,048` | `32,768` (`32K`) | `8K` 预训练 → `128K` / `1M` | `32,768` (`32K`) |
| **Vocab Size** | `150,000` (双语 BPE) | `65,024` | `151,552` (`tiktoken` 融合) | `151,552` |
| **KV Cache (BF16)** | MHA（高） | `MQA` 极低 | `40.00 KiB / token` | `61.00 KiB / token` |
| **预训练 Token 数** | `400B`（中英各半 + 5% MIP） | 未完整披露 / 1.4T+ | `~10T` | 未公开精确值（10T+ 延续） |

---

## 2. 核心架构演进深度解析

### 2.1 GLM-130B：双向自回归填空、DeepNorm 与 EGS

与同时代 `GPT-3`、`OPT-175B`、`BLOOM-176B` 全部采用单向 Causal LM 不同，`GLM-130B`（arXiv:2210.02414 §2.1）使用 **General Language Model (GLM)** 的 **Autoregressive Blank Infilling** 作为预训练骨干：

- **双掩码混合目标（95% 语料）**：
  - **`[MASK]`（30% 样本）**：按泊松分布 $\lambda=3$ 随机抽取连续短文本跨度（总占比约 15%），类似于 BERT/T5 风格理解任务；
  - **`[gMASK]`（70% 样本）**：保留前段完整上下文，在序列尾部替换随机长跨度，退化为 PrefixLM 风格长文本生成。未掩蔽的上下文区域内部采用 **双向可见注意力**，待填充片段内部及片段间则采用因果掩码与随机排列自回归预测。
- **DeepNorm 取代 Pre-LN / Sandwich-LN（§2.1, §3）**：团队实验对比发现 Pre-LN 在百亿参数上虽稳定但下游指标偏弱，而传统 Post-LN 与 Sandwich-LN 在 130B FP16 下早期即崩溃。因此 `GLM-130B` 引入 **DeepNorm**：

$$
\operatorname{DeepNorm}(\mathbf{x})=\operatorname{LayerNorm}\bigl(\alpha\mathbf{x}+F(\mathbf{x})\bigr),\qquad \alpha=\sqrt{2N}.
$$

这里 $F$ 是单个注意力或前馈子层，$N$ 是 Transformer 层数。模型同时对注意力与前馈网络中的关键投影权重（`ffn`、`v_proj`、`out_proj`）施加 $(2N)^{-1/2}$ 的 Xavier 正态初始化缩放，把残差主干与分支方差严格锁在有界区间内（$N=70$）。
- **Embedding Gradient Shrink (EGS，§3 Eq.)**：百亿模型使用 `FP16` 混合精度（`Apex O2`）极易在早期因词嵌入层梯度比其余层高出数个数量级而引发整网 NaN 坍塌。`GLM-130B` 在前向图中插入无感知梯度缩放（$\lambda_{\mathrm{EGS}}=0.1$）：

$$
\begin{aligned}
\mathbf{E}_{\mathrm{out}}
  &= \lambda_{\mathrm{EGS}}\mathbf{E}+(1-\lambda_{\mathrm{EGS}})\operatorname{sg}(\mathbf{E}),\\
\frac{\partial\mathcal{L}}{\partial\mathbf{E}}
  &= \lambda_{\mathrm{EGS}}\frac{\partial\mathcal{L}}{\partial\mathbf{E}_{\mathrm{out}}}.
\end{aligned}
$$

式中 $\operatorname{sg}$ 表示停止梯度，第二行表示经该嵌入支路反传的梯度。该技巧以几乎为零的计算延迟消除了早期训练震荡，最终使 `GLM-130B` 稳定跑完 `400B` tokens 并在免量化微调的情况下直接支持 **INT4 推理**（部署门槛低至 `4×RTX 3090` 或 `8×RTX 2080 Ti`）。

### 2.2 GLM-4-9B 与 GLM-4-32B：GQA-2、SwiGLU 参数重平衡与 Partial RoPE

到了 `GLM-4`（arXiv:2406.12793 §2 Architecture），智谱正式收敛至业界主流的自回归高效架构，并针对中文词元密度与推理带宽做了系统优化：

1. **Extreme GQA-2 与 FFN 容量重分配**：
   - 将 MHA 替换为 **极端 16:1 / 24:1 压缩率的 GQA (`n_kv=2`)**：在 `GLM-4-9B` 中为 `32Q / 2KV`，单 token BF16 KV Cache 仅需 $40\cdot2\cdot2\cdot128\cdot2\,\mathrm{B}=40\,\mathrm{KiB}$；在 `GLM-4-32B-0414` 中为 `48Q / 2KV`，即便 61 层也仅需 `61.00 KiB / token`。
   - 由于极端 GQA 大幅削减了 Key/Value 投影矩阵参数（$W_K, W_V$ 仅占 $W_Q$ 的 $1/24$ 至 $1/16$），为了维持层内总容量，`GLM-4` 将 SwiGLU 的 `intermediate_size` 从标准的 $8H/3 \approx 2.67H$ 提高至 **$10H/3$ 级别**（`9B` 为 `13696 = 3.34H`，`32B` 为 `23040 = 3.75H`）。
2. **No Bias Except QKV → Zero Bias**：
   - `GLM-4-9B` 保留 `attention_bias=true`（仅在 Q/K/V 线性层保留偏置，移除 `O_proj` 与 FFN 偏置），论文指出该设计可带来轻微的长度外推改善；
   - `GLM-4-32B-0414` 进一步设置 `attention_bias=false`，与 `GLM-4` 后续推理模型保持彻底无偏置的高吞吐 Kernel 兼容性，同时配合 **`partial_rotary_factor=0.5`**（仅对每头 128 维中的前 64 维施加 RoPE，后 64 维保留纯内容匹配），这成为后来 `GLM-4.5/5` 解耦内容与位置维度的设计前身。
3. **150K 融合多语言词表（arXiv:2406.12793 §2）**：基于 `tiktoken` 的 `cl100k_base` 扩展学习中文与多语言子词，构建 `150,000`（物理填充为 `151,552`）词表，显著提升中文文本的 Token 压缩率并缩短同等语义的训练序列步数。

---

## 3. 参数量与计算拆解（基于 `config.json` 实测核算）

以 `GLM-4-9B`（$H=4096, L=40, V=151552$）和 `GLM-4-32B-0414`（$H=6144, L=61, V=151552$）为例，由 `calc_params.py` 精确展开：

| 模块 | `GLM-4-9B` (`THUDM/glm-4-9b`) | `GLM-4-32B-0414` (`THUDM/GLM-4-32B-0414`) |
| :--- | :--- | :--- |
| **Input Embedding** ($V \times H$) | `0.621B` (`620,756,992`) | `0.931B` (`931,135,488`) |
| **LM Head**（非共享权重） | `0.621B` (`620,756,992`) | `0.931B` (`931,135,488`) |
| **Attention 总计** | `1.426B`（每层 `35.66M`） | `4.797B`（每层 `78.64M`） |
| **Dense SwiGLU MLP 总计** | `6.732B`（每层 `168.30M`） | `25.905B`（每层 `424.67M`） |
| **Norms 汇总** | `0.33M` | `0.76M` |
| **总参数 / 激活参数** | **`9.400B` / `9.400B`** | **`32.565B` / `32.565B`** |
| **BF16 KV Cache 消耗** | `40.00 KiB / tok`（`128K` 需 `~5.0 GiB`） | `61.00 KiB / tok`（`32K` 需 `~1.9 GiB`） |

---

## 4. 预训练、长上下文对齐与 All Tools 演进

### 4.1 预训练：从 MIP 多任务注入到 10T 高质量退火重加权

- **GLM-130B（400B tokens）**：首创将 **Multi-Task Instruction Pre-Training (MIP, 5% token)** 直接混入自监督预训练，混合 74 个指令微调数据集提升零样本泛化同时保留无条件生成能力。预训练采用 `3D 并行 (TP=4, PP=8, DP=24)` + DeepSpeed `PipeDream-Flush`，全局 Batch Size 达 `4,224`，`HFU = 43.3% / MFU = 32.5%`。
- **GLM-4（~10T tokens）**：覆盖网页、维基、书籍、代码与论文，经过精确去重与模糊去重、质量过滤与按教育价值（书籍/百科）重加权采样，基础预训练窗口为 `8,192`。

### 4.2 长上下文扩展与多阶段后训练（LongAlign / ChatGLM-RLHF / All Tools）

`GLM-4` 技术报告（§2 Alignment & Techniques）系统的提出了多项面向实际工程落地的对齐方法论：

1. **LongAlign（128K & 1M）**：通过位置编码基频外推 + 长文档连续预训练 + 长上下文指令微调配方（平衡长短样本批次分布，防止梯度偏向短序列），使 `GLM-4-9B-Chat-1M` 在百万长度下保持精准检索与指令遵循。
2. **ChatGLM-RLHF（PPO + DPO）& Self-Contrast**：重点修复响应拒答率过高、安全性漏洞、中英文混杂（Language Mixing）与多轮连贯性问题；`Self-Contrast` 通过目标模型自我采样构建大规模高质量负样本，降低昂贵人类偏好标注成本。
3. **AgentTuning & GLM-4 All Tools**：构造包含真实环境交互轨迹的 `AgentInstruct` 数据集，赋予模型自主拆解意图、依次调用 **Web Browser**、**Python 解释器**、**CogView 文生图** 及外部自定义 API 的能力，奠定了后续 `GLM-4.5` 到 `GLM-5` 系列以 **Agentic Engineering** 为核心的演进基调。

---

## 5. 关键文献与官方资源索引

- **GLM-130B Technical Report (arXiv:2210.02414)**: https://arxiv.org/abs/2210.02414
- **GLM-4 Technical Report (arXiv:2406.12793)**: https://arxiv.org/abs/2406.12793
- **官方开源仓库**: https://github.com/THUDM/GLM-4 | https://github.com/THUDM/GLM-130B
- **HF 模型与配置**: [`THUDM/glm-4-9b`](https://huggingface.co/THUDM/glm-4-9b) | [`THUDM/GLM-4-32B-0414`](https://huggingface.co/THUDM/GLM-4-32B-0414)
