---
title: "gpt-oss (120B / 20B)"
description: "从 OpenAI Model Card 与参考源码推导 gpt-oss 的交替注意力、稀疏 MoE、参数量、KV Cache 与 MXFP4 部署成本。"
sidebar: { order: 4 }
---

资料检索日期：**2026-12-03**。本文以 OpenAI Model Card、两份官方模型配置与模型卡为准，区分 OpenAI 官方推理参考实现和 Hugging Face Transformers 适配实现。

## 一、模型概览

| 项目 | gpt-oss-120b | gpt-oss-20b |
| --- | ---: | ---: |
| 发布时间 / 权重协议 | 2025-08-05 / Apache 2.0 | 2025-08-05 / Apache 2.0 |
| 架构 | 自回归 MoE Transformer | 自回归 MoE Transformer |
| 总参数 | 116.83B | 20.91B |
| 单 token 激活参数（含 Unembedding） | 5.13B | 3.61B |
| 单 token 激活参数（含 Embedding 和 Unembedding） | 5.71B | 4.19B |
| 层数 | 36 | 24 |
| 隐藏宽度 / 专家中间宽度 | $H=2880$ / $I=2880$ | $H=2880$ / $I=2880$ |
| GQA | 64 Q / 8 KV，$d_h=64$ | 64 Q / 8 KV，$d_h=64$ |
| 每层专家与路由 | 128 专家，Top-4 | 32 专家，Top-4 |
| 注意力 / 上下文 | SWA-128 与全局因果注意力交替，YaRN 至 131,072 | SWA-128 与全局因果注意力交替，YaRN 至 131,072 |
| 分词器 / 词表 | `o200k_harmony` / 201,088 | `o200k_harmony` / 201,088 |
| 发布权重精度 | MoE 专家矩阵采用 MXFP4 | MoE 专家矩阵采用 MXFP4 |

依据：OpenAI 发布公告、两份 `config.json` 和 `README.md`、Model Card §2、表 1 和 §2.3。B 和 M 分别表示十亿和百万参数。

## 二、模型架构

[![gpt-oss 架构图](/llms/diagrams/gpt/gpt-oss-arch.svg)](/llms/diagrams/gpt/gpt-oss-arch.svg)

*图 1. gpt-oss 主干、交替注意力与 Sink、Clamped-SwiGLU 和 MXFP4 MoE。点击放大。来源：两份模型配置、OpenAI Model Card §2.1–2.2、官方 `torch/model.py` 与 `triton/moe.py`（2026-12-03）。*

### 主干与归一化

令 $B$ 为批大小，$L$ 为序列长度，$T=BL$。输入 token ID 形状为 $[B,L]$，Embedding 生成 $[B,L,2880]$ 的残差流。每层先做 Attention，再做 MoE，各自使用独立的 Pre-RMSNorm 与残差加法。末层之后还有一次 RMSNorm，接独立、无偏置、与 Embedding 不共享权重的 Unembedding，完整 logits 形状为 $[B,L,201088]$。RMSNorm 在浮点计算均方后乘可学习缩放向量，公式为

$$
\operatorname{RMSNorm}(\mathbf{x})=\boldsymbol{\gamma}\odot\frac{\mathbf{x}}{\sqrt{H^{-1}\sum_{i=1}^{H}x_i^2+10^{-5}}},\qquad \mathbf{x},\boldsymbol{\gamma}\in\mathbb{R}^{H}.
$$

依据：OpenAI 官方 `model.py` 的 `RMSNorm.forward`、`TransformerBlock.forward`、`Transformer` 与配置的 `tie_word_embeddings`。

### GQA、SWA 与 YaRN

`AttentionBlock` 的带偏置融合 QKV 投影输出 $[B,L,5120]$，按 $4096+512+512$ 拆开。Q 可排列为 $[B,L,8,8,64]$，K、V 为 $[B,L,8,64]$，每组 8 个 Q 头共享一对 KV 头。各 Q 头做缩放点积后，拼接得到 $[B,L,4096]$，再经带偏置输出投影回到 $[B,L,2880]$。这里用批维表示逻辑形状，官方 PyTorch 参考实现的 `sdpa` 入口直接使用单序列形状。

从 0 编号时，偶数层使用 `sliding_window=128`，位置 $i$ 可看见 $\max(0,i-127)$ 至 $i$，合计最多 128 个真实 token，包含当前位置。奇数层用全局因果掩码，可看见 $0$ 至 $i$。**所有层**均对 Q、K 应用 YaRN RoPE。官方实现以 `initial_context_length=4096`、`factor=32`、`rope_theta=150000` 为参数，在每头 32 个频率分量上混合插值和外推，旋转余弦与正弦都乘以浓度因子。对频率下标 $j$，令 $m_j$ 为在源码 `low`（由 beta=32 决定）至 `high`（由 alpha=1 决定）间从 1 线性下降至 0 的掩码，则

$$
\omega_j=150{,}000^{-2j/64}\left(m_j+\frac{1-m_j}{32}\right),\qquad c=1+0.1\ln 32.
$$

配置上下文上限是 $4096\times32=131072$。全局层可在该范围内直接访问历史，滑窗层的直接可见范围保持 128。依据：Model Card §2.2，官方 `model.py` 的 `AttentionBlock`、`sdpa`、`RotaryEmbedding._compute_concentration_and_inv_freq`。

### Attention Sink 与 off-by-one abstention

每层每个 Q 头有一个可学习标量 $s_h$，即 `self.sinks`，对所有查询位置共享。对该头的可见位置集合 $J_i$，令 $a_{h,i,j}=\mathbf{q}_{h,i}^{\top}\mathbf{k}_{g(h),j}/\sqrt{d_h}$，其中 $g(h)$ 为 GQA 对应的 KV 组。输出为

$$
\mathbf{o}_{h,i}=\sum_{j\in J_i}\frac{\exp(a_{h,i,j})}{\exp(s_h)+\sum_{j'\in J_i}\exp(a_{h,i,j'})}\mathbf{v}_{g(h),j}.
$$

源码在掩码处理之后拼接一个 Sink logit，做 Softmax，再丢弃该列，等价于添加一个 value 为零的虚拟位置。Sink 吸收较大概率时，真实 token 权重之和可趋近于零，形成 off-by-one attention 的可学习 abstention。单个真实 token 可见时也可以压低该 token 的权重。实现无需给 Sink 分配 KV Cache 槽位。依据：Model Card §2.2，官方 `model.py::sdpa`，HF `modeling_gpt_oss.py::eager_attention_forward`。

### Top-4 MoE 与 Clamped-SwiGLU

`MLPBlock` 对归一化后的 $\mathbf{u}_t\in\mathbb{R}^{H}$ 用带偏置线性 Router 生成 $[T,E]$ 分数。仅在选中的 4 个分数上做 Softmax，专家索引与权重均为 $[T,4]$。对每个选中专家，第一层以带偏置投影给出 $[T,4,5760]$，偶数列与奇数列分别取 gate 和 up。截断和激活后形状为 $[T,4,2880]$，第二层带偏置投影恢复隐藏宽度，生成 $[T,4,H]$ 的专家输出。

$$
\begin{aligned}
\mathbf{r}_t &= \mathbf{W}_r\mathbf{u}_t+\mathbf{b}_r,\qquad
\mathcal{S}_t=\operatorname{TopK}(\mathbf{r}_t,4),\\
p_{t,e}&=\frac{\exp(r_{t,e})}{\sum_{j\in\mathcal{S}_t}\exp(r_{t,j})},
\qquad e\in\mathcal{S}_t,\\
\widetilde{\mathbf{g}} &=\min(\mathbf{g},7),\qquad
\widetilde{\mathbf{v}}=\operatorname{clip}(\mathbf{v},-7,7),\\
\operatorname{SwiGLU}(\mathbf{g},\mathbf{v})
 &=\widetilde{\mathbf{g}}\odot\sigma(1.702\widetilde{\mathbf{g}})
      \odot(\widetilde{\mathbf{v}}+\mathbf{1}),\\
\mathbf{y}_t &=\mathbf{x}_t+\sum_{e\in\mathcal{S}_t}p_{t,e}
  \bigl[\mathbf{W}_{2,e}\operatorname{SwiGLU}(\mathbf{g}_{t,e},\mathbf{v}_{t,e})
    +\mathbf{b}_{2,e}\bigr].
\end{aligned}
$$

记 $\mathbf{x}_t$ 为残差输入，$\mathbf{u}_t$ 为归一化后输入，$\mathbf{g}_{t,e}$、$\mathbf{v}_{t,e}$ 为专家的 gate、up 投影向量。截断和激活逐元素执行。gate 分支只截上界，up 分支双侧截断；固定的 $+1$ 在激活内部，外部还有一条块级残差。每层输出只有 4 个被选专家的加权和与残差，架构没有始终执行的 Shared Expert。依据：Model Card §2.2，官方 `model.py::swiglu` 与 `MLPBlock.forward`。

### Transformers 适配与 Harmony 输入

OpenAI 的 `openai/gpt-oss` 提供 PyTorch 与 Triton 参考路径。HF Transformers 的 `GptOssAttention` 使用分立的 `q_proj`、`k_proj`、`v_proj` 和 `cache.update`，由 `GptOssModel.forward` 根据 `layer_types` 选择两种掩码；`GptOssTopKRouter` 和 `GptOssExperts` 复现选后 Softmax 与交错 Clamped-SwiGLU，权重布局与官方 PyTorch 参考实现有转置差别。HF eager 注意力复现拼接 Sink 的计算，分发给其他后端时传入 `s_aux`。

Harmony 是训练和推理共用的 token 序列协议。基于 o200k BPE 扩展的 `o200k_harmony` 编码消息边界、作者、接收者和通道；部署时可通过 Transformers 的聊天模板或 `openai-harmony` 序列化输入并解析结果。依据：Model Card §2.3、§2.5.1，HF `modeling_gpt_oss.py` 上述类及两份 README 的 Transformers 示例。

## 三、参数量、KV Cache 与计算复杂度核算

### 参数量

设 $D$ 为层数，$E$ 为每层专家数，$V=201088$。权重和可学习偏置均计数；逐 token 激活口径把所有 Router 参数计入，并在每层只计四个专家。下表把 RMSNorm 独立列出。

| 计数项 | 公式 | 精确值 |
| --- | --- | ---: |
| Embedding / Unembedding，各自 | $VH$ | 579,133,440（约 0.579B） |
| 每层 QKV | $(H+1)5120$ | 14,750,720 |
| 每层注意力输出 | $(4096+1)H$ | 11,799,360 |
| 每层 Sink | $64$ | 64 |
| 每层 Attention 小计 | $A=(H+1)5120+(4096+1)H+64$ | 26,550,144（约 26.55M） |
| 单专家（含两级投影偏置） | $P=(H+1)2I+(I+1)H$ | 24,891,840（约 24.89M） |
| 每层 Router | $R=E(H+1)$ | 368,768 / 92,192 |
| RMSNorm | $(2D+1)H$ | 210,240 / 141,120 |

$$
\begin{aligned}
N_{\mathrm{total}}&=2VH+D(A+R+EP)+(2D+1)H,\\
N_{\mathrm{active}}&=VH+D(A+R+4P)+(2D+1)H.
\end{aligned}
$$

| 核算项 | 120B（36 层、128 专家） | 20B（24 层、32 专家） |
| --- | ---: | ---: |
| 所有 Attention | 955,805,184 | 637,203,456 |
| 所有专家与 Router | 114,714,874,368 | 19,119,145,728 |
| 每层仅计 4 专家时的专家与 Router 合计 | 3,597,700,608 | 2,391,829,248 |
| 两套词矩阵 | 1,158,266,880 | 1,158,266,880 |
| 总参数 | 116,829,156,672（116.83B） | 20,914,757,184（20.91B） |
| 激活参数（含 Unembedding） | 5,132,849,472（5.13B） | 3,608,307,264（3.61B） |
| 激活口径再加入 Embedding 整表 | 5,711,982,912（5.71B） | 4,187,440,704（4.19B） |

Embedding 运行时是按 token 查一行；最后一行是参数统计口径。两模型的 Router 比例很小，却都为每个 token 计算全部专家的分数。依据：官方 `model.py` 的 `AttentionBlock`、`MLPBlock`、`Transformer` 与两份配置，舍入结果对应 Model Card 表 1。

### BF16 KV Cache

每层每 token 的 K、V 各有 $8\times64$ 个 BF16 元素，每元素 2 字节，合计 $2\times8\times64\times2=2048$ 字节，即 2 KiB。对一条已有 $n$ 个 token 的序列，假设后端对 SWA 层按窗口保留至多 128 个位置，KV 张量的有效载荷是

$$
M_{\mathrm{KV}}(n)=2\,\mathrm{KiB}\left(D_{\mathrm{full}}n + D_{\mathrm{swa}}\min(n,128)\right).
$$

| 模型 | 全局层线性增长 | 滑窗层封顶 | 131,072 token 时两项合计 |
| --- | ---: | ---: | ---: |
| 120B | 18 层，36.00 KiB/tok | 18 层，4.50 MiB | 4.5 GiB + 4.50 MiB |
| 20B | 12 层，24.00 KiB/tok | 12 层，3.00 MiB | 3.0 GiB + 3.00 MiB |

等长批量乘 $B$，变长批量逐条相加。页表、预分配、对齐、临时缓冲和复制开销由后端决定。此推导基于模型配置、官方窗口掩码与 HF 的 Cache 接口；PyTorch 参考 `TokenGenerator` 逐步重跑序列，滑窗 KV 腾退由支持该功能的部署后端实现。

### 计算与 checkpoint

设 $W=128$、$Q_h=64$、$k=4$。若 kernel 跳过窗口外元素，prefill 的 QK 与权重乘 V 的总阶数为 $\mathcal{O}(BQ_hd_h[D_{\mathrm{full}}L^2+D_{\mathrm{swa}}L\min(L,W)])$。带缓存的单步 decode 对应 $\mathcal{O}(BQ_hd_h[D_{\mathrm{full}}n+D_{\mathrm{swa}}\min(n,W)])$。GQA 缩小 KV 存储，但每个 Q 头仍产生自己的得分。官方 PyTorch `sdpa` 先创建方阵再加掩码，其滑窗层也执行二次量级的得分计算。每个 token 每层的主要线性 MAC 分别是 Attention 投影的 $H(5120+4096)$、Router 的 $HE$ 和专家的 $3kHI$；产出全词表 logits 的位置另付 $HV$ MAC。以乘加计 2 FLOPs 时，这些矩阵乘法的 MAC 数乘 2。

专家矩阵采用 MXFP4，每 32 个 4-bit 元素共享一个 8-bit scale，平均 $4+8/32=4.25$ bits/param。单计专家矩阵时，$3HIDE$ 个元素以此速率存储，约占 56.73 GiB / 9.46 GiB；偏置、Attention、Router、词矩阵与其余张量另计。Model Card 表 1 给出实际 checkpoint 为 **60.8 GiB / 12.8 GiB**。OpenAI 的部署目标分别是单张 80 GB GPU 与 16 GB 内存设备，运行中的 KV、激活和工作区另占预算。

## 四、预训练

OpenAI Model Card §2.4 披露两模型使用万亿量级 token 的纯文本数据，重点覆盖 STEM、编程与通用知识。预训练复用 GPT-4o 的 CBRN 内容过滤，知识截止时间为 2024 年 6 月。完整数据来源与配比、精确训练 token 数、优化器超参、训练批量和学习率日程均**未公开**。

预训练使用 NVIDIA H100、PyTorch、针对专家计算优化的 Triton kernel 以及 FlashAttention。120B 训练运行耗时约 **210 万 H100 GPU 小时**，20B 的用量接近其十分之一。GPU 小时汇总设备用量，实际历时取决于并行规模。依据：Model Card §2.4。

## 五、后训练与安全性

Model Card §2.5 披露采用与 OpenAI o3 类似的 CoT 强化学习技术开展大规模推理后训练，覆盖编程、数学、科学与工具使用，训练规模、具体 RL 算法和奖励配方**未公开**。Variable Effort Reasoning 由 System 消息配置 `low`、`medium` 或 `high`，提高档位会增加平均 CoT 长度与生成开销。模型经训练可发起 browser、Python 和开发者 functions 调用，并把工具响应接回同一轮生成；浏览环境、Python notebook 和自定义函数由宿主执行。

Harmony 的角色优先级为 System > Developer > User > Assistant > Tool，`analysis`、`commentary`、`final` 分别承载推理、工具调用或中间消息、用户最终答复的路由语义。多轮时依照官方指南处理历史推理轨迹。工具权限由宿主独立执行，通道标签负责消息解析。依据：Model Card §2.5.1–2.5.3 与 Harmony 官方指南。

Preparedness Framework 报告中，120B 默认模型在所测的三个类别均未达到 High 指示阈值。OpenAI 另对 120B 进行了生化与网络安全类别的对抗微调压力测试；其安全咨询小组认定，测试中的微调模型仍未达到对应类别的 High 阈值。结论限定于报告中的模型、评测与阈值。关于 CoT，报告引述既有实验：直接施压模型避开所谓「坏想法」可诱发隐藏推理，违规行为仍可能保留。为保留可监控性，两款 gpt-oss 都**没有对 CoT 施加直接优化压力**；其 CoT 仍可能包含幻觉，报告没有据此确立监控的可靠性。依据：Model Card §4 的 *Hallucinated chains of thought* 与 §5.1。

## 六、AI Infra 与工程实现

- **量化与训练衔接。** Model Card §2.1 与两份 README 明确披露在 MoE 权重采用 MXFP4 量化的条件下做后训练，并以发布量化格式做评测。可将这一策略描述为后训练阶段纳入原生量化约束；具体 QAT 的起始步、fake quant、梯度估计和 scale 更新策略均**未公开**。`quantize_mx4` 展示的是权重下转与打包接口。HF 配置显式排除 Attention、Router、Embedding、LM Head；4.25 bits/param 对应专家矩阵的值与 scale。
- **Triton MoE。** `moe.py::quantize_mx4` 沿 `axis=1` 下转 BF16 权重，分别整理 FP4 值和 scale 布局。`moe` 先计算 Router logits，再由 `routing` 生成 gather/scatter 索引与门控权重。第一条 `matmul_ogs` 按专家分组聚合输入，可融合交错 SwiGLU，减少中间张量读写；第二条用 MXFP4 scale 解释权重，按 scatter 索引与 `gammas` 写回加权输出。该 Triton 入口使用 `simulated_ep=1`；官方 PyTorch `MLPBlock` 的多 rank 路径按专家中间维度切分，再对第二投影的部分和执行 AllReduce，合并后加偏置。
- **FlashAttention 与滑窗。** 分块在线 Softmax 降低完整分数矩阵的显存流量；窗口感知 kernel 还可跳过 SWA 的窗口外块，滑窗 KV Cache 则优化 decode 的驻留内存。FlashAttention-3 是 Hopper 上可考察的后端，适配 gpt-oss 时需同时核对 Sink、因果滑窗和 GQA 支持。Model Card §2.4 只确认训练使用 FlashAttention 算法，具体版本**未公开**。
- **单卡与端侧。** 120B 的 60.8 GiB 与 20B 的 12.8 GiB 是发布 checkpoint 体积。达到 80 GB 单卡或 16 GB 端侧目标的关键是保留紧凑权重，并按设备选择上下文长度和并发数。官方 `Transformer.from_checkpoint` 的 PyTorch 参考路径上转 MXFP4 后再切分，部署容量需按选用的实际后端核算。依据：Model Card 表 1、§2.1，两份 README 与官方 `model.py::Transformer.from_checkpoint`。

### 原始资料

- OpenAI，发布公告与许可证。[Introducing gpt-oss](https://openai.com/index/introducing-gpt-oss/) · [Apache 2.0 LICENSE](https://github.com/openai/gpt-oss/blob/main/LICENSE)
- OpenAI，架构、训练与安全评测，本地 `research/gpt/papers/gpt-oss.txt`。[gpt-oss-120b & gpt-oss-20b Model Card](https://arxiv.org/abs/2508.10925)
- OpenAI，gpt-oss-120b 模型发布资料。[README](https://huggingface.co/openai/gpt-oss-120b/blob/main/README.md) · [config.json](https://huggingface.co/openai/gpt-oss-120b/blob/main/config.json)
- OpenAI，gpt-oss-20b 模型发布资料。[README](https://huggingface.co/openai/gpt-oss-20b/blob/main/README.md) · [config.json](https://huggingface.co/openai/gpt-oss-20b/blob/main/config.json)
- OpenAI，官方 PyTorch 与 Triton 实现，本地 `research/gpt/model.py` 和 `research/gpt/moe.py`。[torch/model.py](https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/model.py) · [triton/moe.py](https://github.com/openai/gpt-oss/blob/main/gpt_oss/triton/moe.py)
- Hugging Face，Transformers 适配，本地 `research/gpt/modeling_gpt_oss.py`。[modeling_gpt_oss.py](https://github.com/huggingface/transformers/blob/main/src/transformers/models/gpt_oss/modeling_gpt_oss.py)
- OpenAI，消息协议与编解码。[Harmony response format](https://cookbook.openai.com/articles/openai-harmony) · [openai/harmony](https://github.com/openai/harmony)
- YaRN、MX 格式与 Hopper 注意力内核。[YaRN](https://arxiv.org/abs/2309.00071) · [OCP Microscaling Formats 1.0](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf) · [FlashAttention-3](https://arxiv.org/abs/2407.08608)
