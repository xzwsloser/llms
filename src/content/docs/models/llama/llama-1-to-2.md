---
title: "LLaMA-1 至 Llama 2 (开源标准件与 GQA/RLHF 奠基)"
description: "RMSNorm + SwiGLU + RoPE 开源标准件确立、Llama 2 GQA 8× KV 压缩及 Rejection Sampling + Ghost Attention RLHF"
sidebar:
  order: 1
---

> **资料检索日期**：`2026-12-03`  
> **溯源范围**：LLaMA-1 论文（`arXiv:2302.13971`）、Llama 2 论文（`arXiv:2307.09288`）、Meta 官方 `meta-llama/llama` 与 HF `transformers` `modeling_llama.py`。

## 一、模型概览

| 指标 / 规格 | LLaMA-1-7B | LLaMA-1-65B | Llama-2-7B | Llama-2-70B |
| :--- | :--- | :--- | :--- | :--- |
| **发布时间** | `2023-02` | `2023-02` | `2023-07` | `2023-07` |
| **模型类型** | Dense Decoder-Only | Dense Decoder-Only | Dense Decoder-Only | Dense Decoder-Only |
| **总参数量（精确校验）** | `6.738B` (`7B`) | `65.286B` (`65B`) | `6.738B` (`7B`) | `68.977B` (`70B`) |
| **激活参数量** | `6.738B` (Dense 100%) | `65.286B` (Dense 100%) | `6.738B` (Dense 100%) | `68.977B` (Dense 100%) |
| **模型层数 (`L`)** | `32` | `80` | `32` | `80` |
| **Hidden Size (`H`)** | `4,096` | `8,192` | `4,096` | `8,192` |
| **FFN Intermediate (`I`)** | `11,008` | `22,016` | `11,008` | `28,672` |
| **Attention Heads (`n_q` / `n_kv`)** | `32` / `32` (MHA) | `64` / `64` (MHA) | `32` / `32` (MHA) | **`64` / `8` (GQA 8:1)** |
| **Head Dimension (`d_h`)** | `128` | `128` | `128` | `128` |
| **Context Length** | `2,048` | `2,048` | `4,096` | `4,096` |
| **Vocabulary Size** | `32,000` (BPE) | `32,000` (BPE) | `32,000` (BPE) | `32,000` (BPE) |
| **预训练 Token 数** | `1.0T` | `1.4T` | `2.0T` | `2.0T` |
| **训练精度与集群** | `BF16/FP16` (`2,048 × A100-80GB`) | `BF16` (`2,048 × A100-80GB`) | `BF16` (RSC / `A100-80GB`) | `BF16` (`1.72M GPU-hrs` A100) |

---

## 二、模型架构

LLaMA-1 并非率先发明某个孤立算子，而是首次将学术界分散验证的最优结构件收敛为**“开源大模型黄金标准三件套”**——**Pre-RMSNorm + SwiGLU + RoPE**，后续国内外几乎所有现代大模型均沿用此骨架（详见 [Transformer 基础组件专题](/llms/topics/architecture/transformer-fundamentals/)）。

### 2.1 三大核心组件（`LlamaModel`）

1. **Pre-RMSNorm（源自 Zhang &amp; Sennrich, 2019）**：去掉均值中心化偏置，仅用均方根缩放输入激活 $\mathbf{X}\in\mathbb{R}^{B\times T\times H}$，在保留训练稳定性的同时节省约 `10%~15%` 归一化内核访存时间。
2. **SwiGLU 无偏置前馈层（源自 Shazeer, 2020）**：将传统两矩阵 FFN 替换为三矩阵门控结构，隐藏维按 $\frac{2}{3} \cdot 4H$ 对齐并凑整至硬件友好倍数（如 7B 取 `11,008`、65B 取 `22,016`，Llama-2-70B 增至 `28,672`）：

   $$
   \operatorname{FFN}(\mathbf{X})
   =\bigl[\operatorname{SiLU}(\mathbf{X}\mathbf{W}_{\mathrm{gate}})
          \odot(\mathbf{X}\mathbf{W}_{\mathrm{up}})\bigr]\mathbf{W}_{\mathrm{down}}.
   $$

3. **RoPE（旋转位置编码，基础基频 $\theta=10{,}000$）**：将相对位置差编码在复平面的正交旋转角度之中，使注意力内积自然呈现相对位置依赖，为 Llama 3/4 的长上下文扩展预留了数理接口。

### 2.2 Llama 2 的架构核心跃迁：大规模启用 GQA（34B / 70B）

- **动机**：LLaMA-1-65B 使用 `64` 头全 MHA，单 token KV Cache 达 **`2,560 KiB`**（在 4K 序列下仅单样本 KV 就需要 `10.0 GiB`），推理彻底卡死在 HBM 带宽墙。
- **GQA（Grouped-Query Attention，Ainslie et al., 2023）**：Llama-2-70B（及未公开发布的 34B）首次在超大规模千亿/准千亿级预训练中用 `n_kv = 8` 组 Key/Value 头共享服务 `n_q = 64` 个 Query 头（8:1 压缩比）：
  - 注意力张量变换：`Q` 保留 `[B, 64, L, 128]`，`K/V` 压缩至 `[B, 8, L, 128]`；计算前经 `repeat_kv(..., n_rep=8)` 在寄存器内零显存增量广播；
  - 将单 token BF16 KV Cache 从 `2,560 KiB` 骤降 `8×` 至 **`320 KiB/token`**，使得大型集群多并发 Serving 吞吐提升数倍且困惑度几乎无损。

---

## 三、参数量、KV Cache 与复杂度核算

以 **LLaMA-1-65B** 与 **Llama-2-70B** 对比为例（`H=8192, L=80, V=32000, n_q=64, d_h=128`）：

1. **Embedding &amp; Unembedding（均不共享权重 `tie_word_embeddings=false`）**：

   $$
   P_{\mathrm{emb+head}}=2VH=2\cdot32{,}000\cdot8{,}192=524{,}288{,}000.
   $$

2. **单层 Attention（无 Bias）**：
   - `LLaMA-1-65B (MHA, n_kv=64)`：$4H^2\approx268.44\times10^6$；
   - `Llama-2-70B (GQA-8, n_kv=8)`：$2H^2+2Hn_{\mathrm{kv}}d_h=2.25H^2\approx150.99\times10^6$。
3. **单层 SwiGLU FFN**：
   - `LLaMA-1-65B (I=22016)`：$3HI\approx541.07\times10^6$；
   - `Llama-2-70B (I=28672)`：$3HI\approx704.64\times10^6$（GQA 省下的 Attention 参数被加宽 FFN 补偿回总规模）。
4. **整模总量与 KV Cache 校验**：令 $P_{\mathrm{attn}}^{(1)}$ 为单层注意力参数量，$I$ 为 FFN 中间宽度。每层两次 RMSNorm 共 $2H$ 个参数，末层还有 $H$ 个参数。

   $$
   P_{\mathrm{total}}=P_{\mathrm{emb+head}}
     +L\bigl(P_{\mathrm{attn}}^{(1)}+3HI+2H\bigr)+H.
   $$

   - **LLaMA-1-65B**：约 65.286B 参数，BF16 KV Cache 为 **`2,560 KiB/token`**。
   - **Llama-2-70B**：约 68.977B 参数，BF16 KV Cache 为 **`320 KiB/token`**（减少 87.5%）。

---

## 四、预训练：从“算力最优”迈向“推理最优”

### 4.1 推理最优视角与 LLaMA-1 数据配方（1.4T Tokens）

LLaMA-1 挑战了 Chinchilla“以单次训练损失最小为终点”的教条，证明在推理阶段算力摊销下，**把较小模型（如 7B）长期过度训练至 `1T~1.4T` Tokens（约 140× 参数量）在部署总成本下远优于一次性训出一个 Chinchilla 最优的巨大模型**。

LLaMA-1 严格全部采用**可公开验证数据**（Touvron et al., 2023 `arXiv:2302.13971` Table 1）：

| 数据源 | 采样权重 | 训练 Epochs (1.4T 视角) | 核心清洗方法 |
| :--- | :--- | :--- | :--- |
| **English CommonCrawl** | `67.0%` | `1.10` | CCNet 管线行级去重、fastText 语种识别、Wiki 引用分类过滤 |
| **C4** | `15.0%` | `1.06` | C4 标准启发式清洗与去重 |
| **GitHub** | `4.5%` | `0.64` | Google BigQuery 开源许可代码、按行长与字母比例过滤、文件精确去重 |
| **Wikipedia** | `4.5%` | `2.45` | 20 种拉丁/西里尔语种去超链接与模板 |
| **Gutenberg &amp; Books3** | `4.5%` | `2.23` | 书级 90% 重叠度模糊去重 |
| **ArXiv** | `2.5%` | `1.06` | 移除综述/宏/参考文献只保留 LaTeX 正文 |
| **StackExchange** | `2.0%` | `1.03` | 28 个最大站高赞问答去 HTML |

### 4.2 Llama 2（2.0T Tokens）的语料扩张

Llama 2（`arXiv:2307.09288` §2.1）将数据总量扩展 `40%` 至 `2.0T` tokens，彻底移除潜在 Meta 隐私敏感站点、大幅上采样事实可靠域知识，并将上下文长度由 `2,048` 翻倍至 `4,096`。所有模型统一采用 AdamW（$\beta_1=0.9, \beta_2=0.95, \lambda_{\mathrm{wd}}=0.1,\ c_{\mathrm{clip}}=1.0$）、`4M tokens` Global Batch Size 与 Cosine LR Decay（衰减至峰值 10%）。

---

## 五、后训练：Llama 2-Chat 五轮迭代对齐框架

Llama 2-Chat（`arXiv:2307.09288` §3）罕见全面公开了工业级对齐迭代细节：

1. **高质量少样本 SFT**：仅精选 **`27,540` 条高质量人工标注对话**（淘汰数百万低质开源指令，证实“少而精”的 SFT 远胜海量低质微调）。
2. **双奖励模型（Helpfulness RM + Safety RM）**：累计采集超 `1,000,000` 对人类二元偏好对比（含 4 档偏好强度 margin，损失函数引入动态边界阈值 $m(\rho)$，其中 $\rho$ 是偏好强度评分，$y_c$ 和 $y_r$ 分别为胜选和落选回答。论文用不同的 margin 区分偏好强度）：

   $$
   \mathcal{L}_{\mathrm{ranking}}
   =-\log\sigma\bigl(r_\theta(x,y_c)-r_\theta(x,y_r)-m(\rho)\bigr).
   $$

3. **迭代式 Rejection Sampling → RLHF (PPO)**：
   - 第 1~4 轮（`RLHF v1–v4`）：先在 Prompt 上采样 $K$ 个候选由 RM 挑出最高分执行微调（Rejection Sampling Fine-Tuning），快速推高分布均值并拓宽探索空间；
   - 第 5 轮（`RLHF v5`）：将 Rejection Sampling 与在线 PPO 并行联合更新策略，利用更强的动态奖励信号压榨最后极限。
4. **Ghost Attention (GAtt)**：针对多轮对话长流程后模型极易遗忘初始 System Prompt（如“一直用 Emoji 回复 / 扮演某角色”）的痛点，在生成合成多轮轨迹时**在每一轮用户话语前拼接 System 指令后再采样，训练 Loss 时却把中间层冗余的 System Prompt 掩码掉仅保留第 0 轮系统词与各轮模型输出监督**，从而教会模型在超多轮后依然死守初始人设。

---

## 六、AI Infra 与工程实现

- **Custom PyTorch + Megatron 风格并行**：`LLaMA-1-65B` 在 `2,048` 张 A100-80GB 上耗时 `21 天` 完成 `1.4T` tokens 训练（激活重计算 + TP/SP 序列并行重叠）；`Llama-2-70B` 总耗时 `1.72M GPU-hours`，吞吐约 `380 tokens/s/GPU`。
- **高效 Attention 实现**：引入 `xFormers` / **FlashAttention** 内存高效自注意力算子避免 $\mathcal{O}(T^2)$ 矩阵落入 HBM，使得在 80GB A100 上扩展至 `4,096` 上下文成为可能。

---

## 原始参考资料

- **LLaMA-1 论文**：*LLaMA: Open and Efficient Foundation Language Models* (`arXiv:2302.13971`) — https://arxiv.org/abs/2302.13971
- **Llama 2 论文**：*Llama 2: Open Foundation and Fine-Tuned Chat Models* (`arXiv:2307.09288`) — https://arxiv.org/abs/2307.09288
- **Meta 官方仓库**：https://github.com/meta-llama/llama
- **HF Transformers 实现**：[`modeling_llama.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py)
- **资料检索日期**：`2026-12-03`
