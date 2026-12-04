---
title: "GPT-1 至 GPT-3.5 / InstructGPT"
description: "Decoder-Only 预训练范式、Pre-LN 稳定化、In-Context Learning 与 InstructGPT 三阶段 RLHF 奠基"
sidebar:
  order: 1
---

> **资料检索日期**：`2026-12-03`  
> **定位说明**：OpenAI 早期生成式预训练语言模型，逐步确立了“大规模自回归预训练 + 人类反馈强化学习（RLHF）”的现代 LLM 基本范式。其中 GPT-1/2 完全开源，GPT-3/InstructGPT 公开核心结构超参与参数量但未开放权重与完整语料配方。

## 一、模型概览

| 指标 / 规格 | GPT-1 (2018-06) | GPT-2 (2019-02, XL) | GPT-3 (2020-05, 175B) | InstructGPT (2022-03, 175B) |
| :--- | :--- | :--- | :--- | :--- |
| **发布时间** | `2018-06` | `2019-02` | `2020-05` | `2022-03` |
| **模型类型** | Dense Decoder-Only | Dense Decoder-Only | 交替 Dense / Sparse Decoder-Only | Dense / Sparse Decoder-Only + RLHF |
| **总参数量** | `117M` | `1.542B` (官方标称 `1.5B`) | `175B` (`174.6B`) | `175B`（另有 `1.3B` / `6B` 对照） |
| **激活参数量** | `117M` (Dense 100%) | `1.542B` (Dense 100%) | `175B` (Dense MLP 100%) | `175B` (Dense 100%) |
| **模型层数 (`L`)** | `12` | `48` | `96` | `96`（沿用 GPT-3 基座） |
| **Hidden Size (`H`)** | `768` | `1600` | `12288` | `12288` |
| **FFN Intermediate (`I`)** | `3072` (`4H`) | `6400` (`4H`) | `49152` (`4H`) | `49152` (`4H`) |
| **Attention Heads (`n_q` / `n_kv`)** | `12` / `12` (MHA) | `25` / `25` (MHA) | `96` / `96` (MHA) | `96` / `96` (MHA) |
| **Head Dimension (`d_h`)** | `64` | `64` | `128` | `128` |
| **Normalization** | Post-LN (`LayerNorm`) | **Pre-LN** (`LayerNorm` + Final LN) | Pre-LN (`LayerNorm`) | Pre-LN (`LayerNorm`) |
| **Position Encoding** | 可学习绝对位置编码 | 可学习绝对位置编码 | 可学习绝对位置编码 | 可学习绝对位置编码 |
| **Context Length** | `512` | `1024` | `2048` | `2048` |
| **Vocabulary Size** | `40,478` (BPE) | `50,257` (Byte-level BPE) | `50,257` (Byte-level BPE) | `50,257` (Byte-level BPE) |
| **预训练 Token 数** | `~1B` 词级近似 (BooksCorpus) | `40 GB` WebText | `300B` Tokens | 基于 GPT-3 300B 基座微调 |
| **训练精度** | `FP32` | `FP32` / 混合精度 | `FP16` | `FP16` |
| **权重与代码开源** | 代码/权重公开 | 代码/权重全公开 | **仅论文/API，权重未公开** | **仅论文/API，权重未公开** |

---

## 二、模型架构

OpenAI 在 GPT-1 至 GPT-3.5 阶段奠定了当今几乎所有自回归大语言模型的骨架。输入序列 $x=(x_1,\dots,x_T)$ 首先经过词嵌入矩阵 $W_E \in \mathbb{R}^{V \times H}$ 与可学习绝对位置嵌入矩阵 $W_P \in \mathbb{R}^{T_{\max} \times H}$ 相加，进入 $L$ 层堆叠的 Decoder-Only Transformer Block，最终通过最终层归一化与共享或独立的 LM Head 投影至词表 Logits。

### 2.1 核心架构演进：Post-LN → Pre-LN 与交替局部带状注意力

1. **GPT-1 的 Post-LN 与任务微调范式**：沿用原始 Transformer Decoder 结构（仅保留因果掩码自注意力与 GELU FFN），残差块按 $x_{l+1} = \mathrm{LN}(x_l + \mathrm{Sublayer}(x_l))$ 排布。预训练阶段使用无监督下一词预测目标，下游通过加入 `<start>` / `<extract>` / `<delim>` 特有定界符与线性分类头执行全参微调。
2. **GPT-2 的两大持久工程贡献**：
   - **Pre-LN（前置层归一化）**：将 LayerNorm 移至每个子层输入端，并在最后一个 Transformer Block 之后增加一层额外的 LayerNorm，同时对残差分支权重按 $1/\sqrt{N}$（$N = 2L$ 为残差层数）缩放初始化，彻底缓解深层网络梯度消失与训练初期不稳定。
   - **Byte-level BPE 分词**：不再依赖语言特定分词器，而是直接以 UTF-8 字节为基本字母表构建 `50,257` 词表（256 字节底座 + 50,000 次合并 + 1 个 `<|endoftext|>` 符号），使模型天然零样本覆盖任意 UTF-8 文本与特殊符号而不出现 `<unk>`。
3. **GPT-3 的尺度跃迁与交替稀疏注意力**：
   - 在架构上直接复用 GPT-2 的 Pre-LN + GELU FFN + 可学习位置编码主干，将层数扩展至 `96` 层、隐藏维度 `12288`、每头维度 `128`。
   - **交替稠密 / 局部带状稀疏注意力（Alternating Dense & Locally Banded Sparse Attention）**（Brown et al., 2020 §2.1，借鉴 Sparse Transformer）：GPT-3 并未全部使用全局二次复杂度注意力，而是在相邻层间交替使用标准因果全注意力（Dense）与类似 Sparse Transformer 的局部带状稀疏注意力（Locally Banded Sparse Attention），为后期 OpenAI 在 `gpt-oss` 中沿用“交替滑窗 / 全局注意力”埋下直接技术伏笔。

### 2.2 模块张量流与公式

在标准的 Pre-LN GPT-2/3 单层内，给定输入张量 $X^{(l)} \in \mathbb{R}^{B \times T \times H}$：

$$
\begin{aligned}
U^{(l)} &= X^{(l)} + \mathrm{MHA}_\mathrm{causal}\bigl(\mathrm{LN}_1(X^{(l)})\bigr),\\
A^{(l)} &= \mathrm{GELU}\bigl(\mathrm{LN}_2(U^{(l)})W_1 + b_1\bigr),\\
X^{(l+1)} &= U^{(l)} + A^{(l)}W_2 + b_2.
\end{aligned}
$$

其中 $W_1 \in \mathbb{R}^{H \times 4H}$，$W_2 \in \mathbb{R}^{4H \times H}$，传统标准 MLP 仍使用双矩阵 `GELU(xW_1)` 而非后来流行的三矩阵门控 `SwiGLU`。输出 Logits 通过共享的权重绑定（Weight Tying）映射产生：$Z = \mathrm{LN}_f(X^{(L)}) W_E^\top \in \mathbb{R}^{B \times T \times V}$。

---

## 三、参数量、KV Cache 与计算复杂度推导

以 **GPT-3 175B** 为典型核算样本（$L = 96, H = 12288, I = 4H = 49152, n_q = n_{\mathrm{kv}} = 96, d_h = 128, V = 50257, T_{\max} = 2048$）：

1. **Embedding（含 Weight Tying 与可学习位置编码）**：

   $$
   P_{\mathrm{emb}} = (V+T_{\max})H = (50{,}257+2{,}048)\cdot12{,}288 = 642{,}723{,}840.
   $$

2. **单层 Attention（MHA，$W_Q, W_K, W_V, W_O$ 均含 Bias）**：

   $$
   P_{\mathrm{attn}}^{(1)} = 4H^2+4H \approx 0.604\times10^9.
   $$

3. **单层标准 GELU FFN（$I = 4H$）**：

   $$
   P_{\mathrm{ffn}}^{(1)} = 2HI+(I+H) = 8H^2+5H \approx 1.208\times10^9.
   $$

4. **96 层总参数校验**：

   $$
   \begin{aligned}
   P_{\mathrm{total}}
     &= P_{\mathrm{emb}} + L\bigl(P_{\mathrm{attn}}^{(1)}+P_{\mathrm{ffn}}^{(1)}+4H\bigr)+2H\\
     &= 174{,}604{,}259{,}328 \approx 174.6\times10^9.
   \end{aligned}
   $$

   按上述组件核算约 174.6B，与 GPT-3 论文表 2.1 的 175B 取整口径一致。两次子层 LayerNorm 共计每块 $4H$，输出 LayerNorm 计 $2H$。

5. **推理期 KV Cache 占用（FP16 基准，按 Full Attention 统计）**：由于采用标准 **96 头 MHA** 且无 GQA/MQA，单 token KV Cache 高达：

   $$
   \begin{aligned}
   M_{\mathrm{KV}}^{(\mathrm{tok})}
     &= 2 L n_{\mathrm{kv}}d_h \cdot 2\,\mathrm{B}\\
     &= 4{,}718{,}592\,\mathrm{B} = 4.50\,\mathrm{MiB}.
   \end{aligned}
   $$

   即在仅 `2048` 上下文窗口下，单条序列就需要约 `9.0 GiB` KV Cache，这直接揭示了为何后续大模型必须引入 MQA/GQA、MLA 与滑动窗口混合设计。

---

## 四、预训练

1. **GPT-2（WebText，40 GB）**：抓取 Reddit 上至少获得 3 个 Karma 评分的外链网页并去重，验证了零样本下单纯增加高质量网页语料规模与模型容量的持续收益。
2. **GPT-3（300B Tokens 混合配方）**（Brown et al., 2020 Table 2.2）：尽管 Common Crawl 原始规模超 410B 词符，OpenAI 发现高质量语料重采样远胜于均匀采样：

| 数据源 | 原始词符数 | 采样权重 | 训练中 Epoch 数 |
| :--- | :--- | :--- | :--- |
| **Common Crawl (filtered)** | `410B` | `60%` | `0.44` |
| **WebText2** | `19B` | `22%` | `2.9` |
| **Books1** | `12B` | `8%` | `1.9` |
| **Books2** | `55B` | `8%` | `0.43` |
| **Wikipedia** | `3B` | `3%` | `3.4` |

- **数据清洗**：以 WebText 为正例训练线性分类器对 Common Crawl 评分，结合随机 Pareto 采样保留高分文档，并做文档级 MinHash-LSH 模糊去重（Fuzzy Deduplication）。
- **超参细节**：`300B` tokens、Adam（$\beta_1=0.9, \beta_2=0.95, \epsilon=10^{-8}$）、Cosine Decay 至 `10%` 峰值学习率（175B 模型峰值 $\eta = 6 \times 10^{-5}$）、Batch Size 从 `32K` tokens 线性爬坡至 `3.2M` tokens，总预训练算力约为 $3.14 \times 10^{23}$ FLOPs。
- **核心发现**：175B 参数解锁了显著的 **In-Context Learning（上下文学习）** 能力——模型无需任何梯度更新，仅靠 Prompt 中少量示例即可完成新任务。

---

## 五、后训练与对齐：InstructGPT 三阶段 RLHF

未经指令微调的 GPT-3 只是一台“补全概率机器”，经常偏离用户意图、编造事实或输出有害内容。OpenAI 在 **InstructGPT**（Ouyang et al., 2022 `arXiv:2203.02155`）及后续 **ChatGPT (`gpt-3.5-turbo`)** 中系统确立了现代对齐管线（技术细节见 [经典对齐算法专题](/llms/topics/posttraining/rlhf-ppo-dpo/)）：

1. **阶段 1 — SFT（有监督微调）**：约 `13K` 条人工编写的示范 Prompt-Response 对微调 GPT-3 基座（16 epochs，cosine decay，最终发现少量过拟合对后续 RM/RL 反而有利）。
2. **阶段 2 — Reward Model（RM）**：采用 `6B` 参数模型去掉 unembedding 层加标量头，基于同一 Prompt 下 `K = 4 ~ 9` 个候选。记 $\mathcal{P}_x$ 为同一提示的全部 $\binom{K}{2}$ 个有序偏好对，胜者为 $y_w$、负者为 $y_l$。InstructGPT §3.2 式 (1) 的比较组均值可等价写成显式求和：

   $$
   \mathcal{L}_{\mathrm{RM}}(\theta)
     = -\mathbb{E}_{x,\mathcal{P}_x}\!\left[
       \frac{1}{\binom{K}{2}}\sum_{(y_w,y_l)\in\mathcal{P}_x}
       \log\sigma\bigl(r_\theta(x,y_w)-r_\theta(x,y_l)\bigr)
       \right].
   $$

3. **阶段 3 — PPO-ptx 强化学习**：以 KL 散度约束防止策略偏离 SFT 基座导致“奖励黑客（Reward Hacking）”，同时按比例 $\gamma$ 混入预训练语言建模梯度防止通用 NLP 能力退化（Alignment Tax）：

   $$
   \begin{aligned}
   \mathcal{J}_{\mathrm{PPO\text{-}ptx}}(\phi)
     &= \mathbb{E}_{(x,y)\sim\mathcal{D}_{\pi_\phi}}
        \!\left[r_\theta(x,y)-\beta\log
        \frac{\pi_\phi(y\mid x)}{\pi_{\mathrm{SFT}}(y\mid x)}\right]\\
     &\quad+\gamma\,\mathbb{E}_{x\sim\mathcal{D}_{\mathrm{pretrain}}}
        \bigl[\log\pi_\phi(x)\bigr].
   \end{aligned}
   $$

**核心实证结论**：在盲测人类偏好评估中，**`1.3B` 参数的 InstructGPT（RLHF）显著击败了未对齐的 `175B` GPT-3（135× 参数差异）**；同时 `PPO-ptx` 在保留 SQuAD / TriviaQA 等基准性能的前提下将真实性（TruthfulQA）提升近一倍。

---

## 六、AI Infra 与工程实现

- **分布式硬件环境**：GPT-3 / InstructGPT 训练运行在微软与 OpenAI 共建的 **10,000 卡 NVIDIA V100 AI 超级计算机**上，首次将万卡集群流水线与张量模型并行（Megatron 风格切分 MLP 列/行权重 + Attention 头切分）推向工业级千亿参数规模。
- **稀疏内联与混合精度**：通过 FP16 主计算 + FP32 主权重副本优化显存，GPT-3 交替稀疏层减少长序列注意力矩阵乘法 FLOPs，但尚未启用后期普遍采用 FlashAttention 与 BF16/FP8 低精度格式。

---

## 原始参考资料

- **GPT-1 论文**：*Improving Language Understanding by Generative Pre-Training* (Radford et al., 2018) — https://cdn.openai.com/research-covers/language-unsupervised/language_understanding_paper.pdf
- **GPT-2 论文与官方代码**：*Language Models are Unsupervised Multitask Learners* (Radford et al., 2019) · https://github.com/openai/gpt-2
- **GPT-3 论文**：*Language Models are Few-Shot Learners* (`arXiv:2005.14165`) — https://arxiv.org/abs/2005.14165
- **InstructGPT 论文**：*Training language models to follow instructions with human feedback* (`arXiv:2203.02155`) — https://arxiv.org/abs/2203.02155
- **资料检索日期**：`2026-12-03`
