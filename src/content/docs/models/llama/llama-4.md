---
title: "Llama 4 (Scout / Maverick / Behemoth) 与 2026 Muse 转向"
description: "Early Fusion 原生多模态、iRoPE (3:1 Chunk-8192 + NoPE 温度缩放)、Top-1+Shared MoE、40T Codistillation 及 Muse Glimmer-30B 源码级解析"
sidebar:
  order: 3
---

> **资料检索日期**：`2026-12-03`  
> **溯源范围**：Meta AI 官方发布（`2025-04-05`）、HF `meta-llama/Llama-4-{Scout,Maverick}` Model Card、HF `transformers` `configuration_llama4.py` &amp; `modeling_llama4.py`，以及 `meta-models/Muse-Glimmer-30B`（`2026-08`）官方 `config.json` 与模型卡。

## 一、模型概览

| 指标 / 规格 | Llama 4 Scout (17B-16E) | Llama 4 Maverick (17B-128E) | Llama 4 Behemoth *(教师/未发布)* | Muse Glimmer-30B *(2026.08 开源延展)* |
| :--- | :--- | :--- | :--- | :--- |
| **发布时间** | `2025-04-05` | `2025-04-05` | 预览于 `2025-04`（最终未公开发布） | `2026-08` (**Apache 2.0** · Meta MSL) |
| **模型类型** | 原生多模态 MoE | 原生多模态交错 MoE / Dense | 原生多模态超大 MoE | 蒸馏端侧原生多模态 Dense (从闭源 `Muse Spark` 蒸馏) |
| **总参数量** | `107.770B` (纯文本) / `~109B` (含 ViT) | `400.712B` (纯文本) / `~402B` (含 ViT) | `~2T`（官方披露约 2 万亿） | `27.854B` (纯文本) / **`29.6B`** (含 `1.8B` ViT-G/14) |
| **激活参数量** | **`17.173B`** (文本) / `17B` | **`17.185B`** (文本) / `17B` | **`288B`** | `29.6B` (Dense 100%) |
| **层数 (`L`)** | `48`（**全 MoE**） | `48`（**24 MoE + 24 Dense 交替**） | `未公开`完整 config | `52`（`39 SWA-2048 + 13 Full NoPE`） |
| **Hidden Size (`H`)** | `5,120` | `5,120` | `未公开` | `6,656` |
| **FFN / Expert Intermediate** | `I_exp = 8,192` | `I_exp = 8,192` / `I_dense = 16,384` | `未公开` | `I = 19,968` |
| **Experts (`E` / Active)** | **`16` 选 `1` + `1` 共享专家** | **`128` 选 `1` + `1` 共享专家** | `16` 选 `k` (`未公开`) | Dense (无 MoE) |
| **Attention (`n_q` / `n_kv`, `d_h`)** | `40` / `8`, `128` (GQA 5:1) | `40` / `8`, `128` (GQA 5:1) | `未公开` | **`32` / `2`, `128` (GQA 16:1 + Gated Attn)** |
| **Context Length** | **`10,485,760` (`10M`)** | `1,048,576` (`1M`) | `未公开` | `131,072+` |
| **Vocabulary Size** | `202,048` | `202,048` | `未公开` | `202,048` (`200K BPE + 2048 special`) |
| **预训练 Token / 算力** | `~40T` (`5.0M` H100-hrs) | `~22T` (`2.38M` H100-hrs) | `未公开` | 基于 `Muse Spark` 蒸馏（详情 `未公开`） |

[![Llama 4 原生多模态与 iRoPE-MoE 架构图](/llms/diagrams/llama/llama-4-irope-moe.svg)](/llms/diagrams/llama/llama-4-irope-moe.svg)

图 1。Llama 4 的视觉输入融合、局部分块与全局注意力，以及专家分支。来源为 [Meta 官方发布](https://ai.meta.com/blog/llama-4-multimodal-intelligence/)、公开配置与 Transformers 的 `modeling_llama4.py`。（资料检索日期 2026-12-03）。

---

## 二、模型架构解析（基于 `modeling_llama4.py` 与 `config.json`）

### 2.1 Early Fusion 原生多模态前端

不同于 Llama 3.2 冻结语言主干、后插 Cross-Attention 的做法，Llama 4 从 Layer 0 起即对图像和文本执行 **Early Fusion（早期联合融合）**：
- **MetaCLIP ViT 视觉塔**（`Llama4VisionConfig`）：`34` 层 ViT（`H_v=1408, I_v=5632, 16 Heads, patch_size=14, image_size=336/448`），通过 `pixel_shuffle_ratio=0.5` 将 2×2 邻域空间网格压缩 4 倍以降低视觉 Token 冗余，再经 `Vision Adapter`（`4096→4096`）和 `MultiModal Projector` 线性投影至主干维度 `5,120`，穿插于 `<|begin_of_image|>`（`200080`）与 `<|image|>`（`200092`）之间直接流经所有 48 层骨干。

### 2.2 iRoPE 混合注意力：3:1 Chunk-8192 RoPE + 全局 NoPE 温度缩放

这是 Llama 4 Scout 得以将上下文推至史无前例的 **`10M` Tokens** 且不丢失超长距召回的关键架构创新（核验自 `configuration_llama4.py` L169–191 与 `modeling_llama4.py` L321–371）：

1. **4 层一循环（`no_rope_layer_interval = 4`）**：
   - **前 3 层（Chunked Attention + RoPE + QK-Norm）**：将长序列切分为无重叠、大小固定为 **`attention_chunk_size = 8,192`** tokens 的局部注意力块，在块内施加 $\theta = 500,000$ 的标准 RoPE。因最远相对距离永久不超过 8K，彻底规避超长序列下的 RoPE 高频角度外推衰减，并将计算复杂度压缩至线性 $O(L \cdot 8192)$；
   - **第 4 层（Full Global Attention + NoPE）**：将 `no_rope_layers[l] = 0`，彻底去掉位置旋转编码，允许任意历史 Token 全局直连聚合跨块长程依赖。
   - **QK-Norm 分化**：`Scout` 在所有 RoPE 层启用无参数权重 RMSNorm（`Llama4TextWeightlessRMSNorm`）归一化 $Q$ 与 $K$（`use_qk_norm = true`）以压制 `10M` 长上下文数值爆表；而 `Maverick`（`1M`）出于吞吐均衡默认将 `use_qk_norm` 设为 `false`。
2. **推理期 Query 动态温度缩放（Attention Temperature Tuning, `arXiv:2501.19399`）**：
   - 移除 RoPE 虽能泛化外推，但随上下文 $p$ 暴增至百万级，NoPE 层的 Softmax 分母变大导致注意力权重熵扁平化（稀释关键记忆）。为此 `modeling_llama4.py` L363–370 对所有 NoPE 层 Query 在每个位置 $p$ 施加递增的对数增益：

$$
s(p) = 1.0 + \text{attn\_scale} \cdot \ln\!\left(1 + \left\lfloor \frac{p + 1}{\text{floor\_scale}} \right\rfloor\right) = 1.0 + 0.1 \cdot \ln\!\left(1 + \left\lfloor \frac{p + 1}{8192} \right\rfloor\right), \qquad Q'_p = s(p) \cdot Q_p
$$

当 $p \approx 10^7$ 时，$s(p) \approx 1 + 0.1 \times \ln(1221) \approx 1.71$，使模型无需在训练阶段穷举 10M 长度即可实现超远距离锐利聚焦。

### 2.3 Top-1 + Shared Expert 细粒度 MoE 与交替稠密层

核验自 `modeling_llama4.py` L145–177（`Llama4Router` &amp; `Llama4TextMoe`）：
- **极简 Top-1 + 1 Shared Expert**：每个 Token 在路由器线性映射后选出仅 **`1` 个路由专家**（`k=1`），取 Top-1 logits 做 **`sigmoid`**（而非标准 Softmax）加权，再与固定激活的 **`1` 个共享专家**（`Llama4TextMLP`, `I_exp = 8192`）残差相加！这意味着每次前向仅需激活 `2 × 8192 = 16,384` 等效 FFN 宽度（与 Llama-3-17B Dense 相当）；
- **Pre-scaled Experts**：源码中 Token 在送入 `Llama4TextExperts` 做 `bmm` 前**先乘以 `router_scores` 再做专家计算**（即 `routed_in = routed_in * router_scores`），避免传统路由后加权的某些通信调度依赖；
- **Scout vs Maverick 排布分化**：
  - `Scout`（`17B-16E`）：**全部 48 层**均采用 MoE（`16` 个路由专家 + `1` 个共享专家）；
  - `Maverick`（`17B-128E`）：`interleave_moe_layer_step = 2`，每两层**交错排布 `1` 层 MoE（128E Top-1 + 1S）与 `1` 层标准 Dense MLP（`I_dense=16,384`）**，全模型共 `24 MoE + 24 Dense`，兼顾超大容量知识存储与单步延迟收敛。

---

## 三、参数量与 KV Cache 核算

基于 HF `config.json` 精确核算文本骨干（`H=5120, L=48, n_q=40, n_kv=8, d_h=128, V=202048`）：

1. **Embedding &amp; LM Head**：$2 \times 202048 \times 5120 = 2.069\text{B}$；
2. **单层 Attention（无 Bias）**：$H(n_q d_h) + 2H(n_{kv} d_h) + (n_q d_h)H = 5120\times 5120 \times 2 + 2\times 5120 \times 1024 = 62.91\text{M}$；
3. **FFN / MoE 层参数量**：
   - `1` 个 `I=8192` SwiGLU 专家：$3 \times 5120 \times 8192 = 125.83\text{M}$；
   - **Scout 单 MoE 层（16+1 专家 + 路由器）**：$17 \times 125.83\text{M} + 0.08\text{M} = 2.139\text{B}$（激活部分 `2 × 125.83M = 251.66M`）；
   - **Maverick 单 MoE 层（128+1 专家）**：$129 \times 125.83\text{M} + 0.66\text{M} = 16.233\text{B}$（激活 `251.66M`）；**单 Dense 层（`I=16384`）**：$251.66\text{M}$。
4. **整模总量与 KV Cache 校验**：
   - **Scout 文本骨干**：总计 **`107.770B`**，激活 **`17.173B`**（加上 MetaCLIP 视觉塔与投影层约官方标称 `109B`）；
   - **Maverick 文本骨干**：总计 **`400.712B`**（`24×16.233B + 24×0.252B + ...`），激活 **`17.185B`**（含视觉塔约 `402B`）；
   - **全模 BF16 KV Cache**：`48L × 2 × 8 × 128 × 2B = 192.00 KiB/token`（若后端按 8K 分块回收局部层历史块，则仅 12 个全局 NoPE 层线性增长 **`48.00 KiB/token`**，其余 36 个 8K 局部层封顶 **`1,152 MiB/seq`**；若 48 层全量保留，则在 `10,485,760` 上下文上限下精确为 **`1.875 TiB`（约 `2.06 TB`）**，必须依赖 FP8/INT4 KV 量化与分块淘汰调度）。

---

## 四、预训练、Codistillation 与后训练三部曲

1. **大规模多模态预训练（Scout `~40T` / Maverick `~22T`）**：
   - 基于包含约 `200` 种语言的文本、图像与视频帧联合训练，知识截断日期为 `2024-08`；
   - **MetaP 超参数迁移**：针对不同宽度/专家容量自动缩放各层学习率与初始化尺度，并全程引入 **原生 FP8 混合精度训练**（Maverick 在原生 FP8 下达到 **`390 TFLOPS/GPU`**，`2.38M H100-hours` 即完成 `22T` tokens）。
   - **Behemoth 协同蒸馏（Codistillation）**：与传统先训完大教师再离线蒸馏不同，Meta 官方博客披露 `Maverick` 在训练中引入与超大型教师 `Behemoth`（`288B` 激活/`~2T` 总参）的在线协同蒸馏损失函数，大幅摊销从头重训或独立蒸馏庞大教师的边际成本。
2. **颠覆性后训练三部曲（Lightweight SFT → Online RL → Lightweight DPO）**：
   - **核心教训**：Meta 发现在 Llama 3 上大行其道的重度 SFT 反而会过度限制模型推理探索空间（Exploration Bottleneck）。因此 Llama 4 先利用历史 Llama 模型做“自动难度裁判”，**直接丢弃超过 `50%` 的简单样本**，仅对极少高难指令执行 **Lightweight SFT**；
   - **持续在线强化学习（Continuous Online RL）**：随模型在线训练动态筛选当前处于“Medium-to-Hard”边际难度区的 Prompt，同步交替提升推理与多模态编码表现；
   - **Lightweight DPO 收尾**：用极轻量级 DPO 修正极少数语气与边角格式偏差。

---

## 五、2026 年战略转向：Meta Superintelligence Labs 与 `Muse Glimmer-30B`

`2025–2026` 间，原计划开源的超大型教师 `Llama 4 Behemoth` 因大规模 MoE 与分块长窗进一步缩放遇到显存/通信收益瓶颈及团队重组最终**未公开发布**。Meta 将前沿推理与全能个人智能体战略全面迁入新成立的 **Meta Superintelligence Labs（MSL）** 与 **`Muse`** 家族：

- **闭源推理线**：`Muse Spark` / `Muse Wonder` 等承担前沿长程智能体、推理力度可控与安全虚拟机工具执行任务（架构与参数规模 **`未公开`**）；
- **开源端侧回馈 — `Muse Glimmer-30B`（`2026-08` · Apache 2.0）**：面向 24GB 显存端侧设备从 `Muse Spark` 蒸馏而来的 `29.6B` 模型（`27.854B` 带 **Gated Attention** 文本基座 + `~1.8B` `50L ViT-G/14`），核心配置经 `research/llama/muse-glimmer-30b/config.json` 核验如下：
  - **极简 GQA 16:1 + 3:1 SWA-2048/Full NoPE**：`52` 层按 `[Local, Local, Local, Global]` 周期排布（`39` 层 `sliding_window=2048` + RoPE $\theta=500\text{K}$；`13` 层全局 `Full NoPE`），GQA 采用 `32Q / 2KV`（`d_h=128`），使全局长序列 KV 增长压低至仅 **`13.00 KiB/token`**（SWA 部分封顶仅 `78.00 MiB`）！
  - **DFlash 块扩散投机加速（`arXiv:2602.06036`）**：原生附带 `5` 层块扩散草稿网络（单步一次生成 `16` 个 Token 块由主模型并行核验），配合 4-bit `K-Quant-17GB` 量化，在单张 **RTX 5090** 上实测从 `74.9 tok/s` 暴涨 `3.1×` 至 **`233.4 tok/s`**（Mac M5 Max 达 `50.2 tok/s`）。

---

## 原始参考资料

- **Meta Llama 4 官方博客**：https://ai.meta.com/blog/llama-4-multimodal-intelligence/ (`2025-04-05`)
- **Hugging Face Model Cards**：[`Llama-4-Scout-17B-16E-Instruct`](https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct) · [`Llama-4-Maverick-17B-128E-Instruct`](https://huggingface.co/meta-llama/Llama-4-Maverick-17B-128E-Instruct)
- **HF Transformers 实现**：[`configuration_llama4.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama4/configuration_llama4.py) · [`modeling_llama4.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama4/modeling_llama4.py)
- **Muse Glimmer-30B (Meta MSL, Apache 2.0)**：https://huggingface.co/meta-models/Muse-Glimmer-30B
- **Attention Temperature Tuning 论文**：https://arxiv.org/abs/2501.19399
- **DFlash Speculative Decoding**：https://arxiv.org/abs/2602.06036
- **资料检索日期**：`2026-12-03`
