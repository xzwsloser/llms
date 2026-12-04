---
title: "Qwen3.8 与 Qwen4-Max 技术深度解析"
description: "Qwen3.8-2.4T-A95B 首次开源 Max 级权重、Qwen3.8-Flash-Next (arXiv:2608.30320) 的 GR/QSA/51B 离线 N-gram/Muon+Canzona，及闭源旗舰 Qwen4-Max"
sidebar:
  order: 5
---

> **资料检索日期**：`2026-12-03`  
> **研究与核验状态**：`Qwen3.8-2.4T-A95B` 与 `Qwen3.8-Flash-Next` 已对照官方 `config.json`、`README.md` 及技术报告 `arXiv:2608.30320` 完整核验；`Qwen4-Max`（2026-11-16 发布）为闭源 API 模型，严格仅记录官方公开参数，未披露内部配置一律标注 **`未公开`**。

## 官方资料与源码索引

| 资料类型 | 说明 | 链接 |
| :--- | :--- | :--- |
| Qwen3.8-Next 架构技术报告 | *On the Design of Qwen3.8-Next Architecture* (`arXiv:2608.30320`, 2026-08-31) | [arXiv:2608.30320](https://arxiv.org/abs/2608.30320) |
| FlashQLA 线性注意力核仓库 | TileLang 加速 GDN 核（比 FLA Triton 前向快 `2–3×`） | [GitHub: FlashQLA](https://github.com/QwenLM/FlashQLA) |
| Qwen3.8 开源模型与配置 | `Qwen/Qwen3.8-2.4T-A95B` &amp; `Qwen/Qwen3.8-Flash-Next` (`qwen4_exp`) | [HF: Qwen3.8-2.4T](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B) · [HF: Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) |
| Qwen4-Max 官方发布参考 | 阿里官方发布新闻与模型平台（闭源 API，2026-11-16） | [Qwen Portal](https://qwen.ai/) · [QwenCloud](https://www.qwencloud.com) |

---

## 1. 模型概览：开源双星 + 闭源 Qwen4-Max

2026 年下半年，Qwen 沿着三条战线演进：1）将 [Qwen3.5](/llms/models/qwen/qwen3-5/) 架构直接放大至 2.4 万亿参数的 **`Qwen3.8-2.4T-A95B`**（首次开源 Qwen-Max 级别权重）；2）以 **`Qwen3.8-Flash-Next`**（`model_type = qwen4_exp`）公开验证作为 **Qwen4 底层架构原型**的四大创新；3）于 2026-11-16 发布闭源旗舰 **`Qwen4-Max`**。

| 参数项 | Qwen3.8-2.4T-A95B (`Qwen3.8-Max`) | **Qwen3.8-Flash-Next (`qwen4_exp`)** | **Qwen4-Max**（闭源） |
| :--- | :---: | :---: | :---: |
| 发布时间 | 2026-11（开源 Max 权重） | 2026-08（报告）/ 11（权重） | **2026-11-16** |
| 开源状态 | 开源权重（`qwen3.8-max` 协议） | 开源权重（`qwen-community-1.0`） | **闭源 API / 托管服务** |
| 总参数量 | **2.4 T**（精准核算 MoE 2.376T） | **125 B** 骨干 + **51 B** N-gram + 4B MTP | **2.4 T**（官方公开） |
| 单 Token 激活参数 | **95 B** | **6 B** | **~71 B**（官方公开） |
| 层数 (`L`) &amp; 隐维 (`d`) | `92 L` (`69 GDN + 23 Full`), `d = 8192` | `48 L` (`36 GDN + 12 QSA`), `d = 2560` | `未公开` |
| 注意力机制 | `3:1` GDN (`16/128`) + Swish-Gated Attn | `3:1` GDN (`16/48`) + **QSA 微块稀疏 (`r=4`)** | 升级版 Qwen4 稀疏 MoE（细节 `未公开`） |
| 残差与外部记忆 | Zero-Centered RMSNorm | **Gated Residual (GR, 4 分支)** + **L2 N-gram (51B)** | `未公开` |
| MoE 专家配置 | `512` 路由 + `1` 共享，top-10，`inter=2048` | `512` 路由 + `1` 共享，top-10，`inter=640` | `未公开` |
| Context Length | `262,144`（API Max 版原生 **1M**） | `262,144` → 可扩展 **1M** | **原生 1M** |
| 模态能力 | 开源文本版；Max 托管版含视觉 | 原生多模态（ViT + MRoPE） | **原生多模态（图/视/文输入→文输出）** |

---

## 2. Qwen3.8-Flash-Next（`qwen4_exp`）四大核心架构创新（`arXiv:2608.30320`）

![Qwen3.8-Flash-Next QSA、GR 与离线 N-gram 架构图](/llms/diagrams/qwen/qwen3-8-next-qsa.svg)

*图 1：Qwen3.8-Flash-Next（`qwen4_exp`）的三大支柱——Gated Residual 四分支门控读取与 H_res 消去、QSA 微块压缩索引器、Layer-2 离线 N-gram 查表及 Muon+Canzona 协同优化。资料来源：arXiv:2608.30320 §2–§3、`config.json`（检索日期 `2026-12-03`）。 论文原图：[图 1，Flash-Next 总体架构及图 2–3，GDN 与 QSA](https://arxiv.org/html/2608.30320v1)。*

### 2.1 Qwen Sparse Attention (QSA §2.1.2)：微块压缩的轻量索引器

针对 DeepSeek DSA 索引器本身仍保留 $\mathcal{O}(n^2)$ 复杂度（$n$ 为序列长度）以及 Cross-layer IndexShare 在混合架构（相邻全注意力层间隔 3 层 GDN 导致相似度低，Fig. 5a）上表现不佳的问题，QSA 在层内对索引器执行**微块级序列压缩**：
1. **压缩顺序铁律（先池化再 RoPE，式 12–14）**：先对非重叠微块（`indexer_compress_ratio` $r = 4$）做平均池化并做 RMSNorm 得 $\widehat{\mathbf{k}}_b$，再以块起始位置 $p_b = b\cdot r$ 施加 64 维 Partial RoPE（避免不同旋转相位的 Token 在平均池化中相互抵消）：

   $$
   \begin{aligned}
   \widehat{\mathbf{q}}_{i}^{h}
    &= \operatorname{RMSNorm}(W_Q^h\mathbf{x}_i),\qquad
      \mathbf{k}_i=W_K\mathbf{x}_i,\\
   \widehat{\mathbf{k}}_b
    &= \operatorname{RMSNorm}\!\left(
     \frac{1}{r}\sum_{j=p_b}^{p_b+r-1}\mathbf{k}_j\right),\\
   \mathbf{q}_i^h &= \operatorname{PRoPE}(\widehat{\mathbf{q}}_i^h,i),\\
   \bar{\mathbf{k}}_b &= \operatorname{PRoPE}(\widehat{\mathbf{k}}_b,p_b).
   \end{aligned}
   $$

2. **块因果打分与 Top-512 展开（式 15–16）**：采用 4 头 Query / 1 共享 Key 的 MQA 索引器（$d^I = 128$），仅对完整观测块（$p_b + r - 1 \le i$）计算 $\sum_{h=1}^4 \operatorname{ReLU}(\langle \mathbf{q}_i^h, \bar{\mathbf{k}}_b \rangle)$，按预算 `K = 2048` 在有效候选中选择至多 $\lceil K/r\rceil=512$ 个微块，展开并截到 $K$；当前尾部未满块始终可见（式 (15)–(16) 及其后说明）。多步 MTP 直接复用主干 Top-K 索引。
3. **1M 实测加速与精度反超**：在 `1M` 上下文核级实测中，QSA 相对 FlashInfer Paged GQA 取得 **Prefill 7.6× / Decode 4.9×** 加速（§2.1.2 Fig. 6），且平均基准分由 `75.9` **反升至 `76.8`**（MRCR-512K 由 `30.66 → 40.53`）。

### 2.2 Gated Residual (GR §2.2)：精简版超连接兼替代 Pre-Norm

Qwen3.8-Flash-Next 对标 DeepSeek `mHC` 与 Kimi `AttnRes` 后发现：在 4 分支流（$n_r = 4$）上，**细粒度逐元素门控读取才是核心，而 $n_r \times n_r$ 的残差流互混矩阵 $H_{\text{res}}$ 不仅毫无增益，还迫使每层多读取一整遍残差流且引入额外的双随机约束风险**。GR 设计如下（式 30–34）：
1. **独立组归一化与低秩门控读取（秩为 $d/8=320$）**：

   $$
   \begin{aligned}
   \widehat{\mathbf{R}}_i &= \operatorname{RMSNorm}(\mathbf{R}_i;\boldsymbol\gamma_i),\\
   \mathbf{v} &= \operatorname{vec}(\widehat{\mathbf{R}}),\\
   \mathbf{G} &= \operatorname{unvec}\!\left(
    \sigma\!\left(W_u\operatorname{SiLU}(W_d\mathbf{v}/n_r)\right)\right)
    \in \mathbb{R}^{n_r\times d},\\
   \mathbf{x} &= \frac{1}{n_r}\sum_{i=1}^{n_r}\mathbf{G}_i\odot\widehat{\mathbf{R}}_i .
   \end{aligned}
   $$

   因读取操作本身已含组 RMSNorm 与门控缩放，**子层入口原有的 Pre-Norm 被直接移除**。
2. **仅标量写回，取消 $H_{\text{res}}$**：$\mathbf{R}'_i = \mathbf{R}_i + s_i \mathbf{y}$，其中 $\mathbf{s}=2\sigma(W_w\mathbf{v}/n_r)\in\mathbb{R}^{n_r}$，$\mathbf{y}$ 为子层输出。
3. **跨层路径机制剖析（§2.2 Fig. 7）**：由于无分支混洗，可精确追踪贡献占比 $\pi_{uv}$——实测 `4` 条流自发分化为 **`1` 条超长程高速通道**（平均跨越 `10.9` 层，把 Layer 0 GDN/MLP 特征直送深层全注意力汇聚）+ **`3` 条局部通道**（中位跨度 `1.2–3.5` 层）。推理期整条残差流安全量化为 **FP8** 传输而无损。

上述索引与残差公式依据 [Qwen3.8-Next §2.1.2、§2.2](https://arxiv.org/html/2608.30320)（检索日期 2026-12-04）。

### 2.3 Off-Accelerator N-gram Embedding（51B，§2.3）

在 **Layer 2**（`ple_layer_ids = [2]`，利用第 0–1 层算力完全掩盖 Host 内存异步预取延迟）挂载 1 层 Bigram+Trigram 哈希表（8 头/阶，`ngram_vocab_size_base = 20,000,000 × 2560` 维 $\approx 51.2\text{B}$ 参数）。论文揭露关键现象（Table 8–9）：**扩大 N-gram 词表虽让训练 Loss 单调下降，但英语通用能力很快饱和，仅中文知识（C-Eval/CMMLU）随词表增至 `200V` 持续攀升**；固定总参预算下牺牲专家数换 N-gram 反而有害，N-gram 只适合作为离线主机内存的“零算力外挂增容”。

---

## 3. 参数量与 Qwen3.8-2.4T / Flash-Next 规模对比

| 权重模块 | Qwen3.8-2.4T-A95B (`92L, d=8192`) | Qwen3.8-Flash-Next (`48L, d=2560`) |
| :--- | :---: | :---: |
| Embedding + LM Head (`V=248320`) | `4.068 B` | `1.271 B` |
| MoE FFN 全部 (`512+1` 专家) | **`2,375.84 B`** (`inter=2048`) | `121.09 B` (`inter=640`) |
| **单 Token 激活 MoE (10+1)** | **`51.32 B`** | `2.66 B` |
| 骨干总参 / 外部记忆 / MTP | **2.4 T** / 无 / 有 | **125 B** / **51 B N-gram** / **4 B MTP** |
| **单 Token 激活参数** | **95 B** | **6 B** |
| **Full-Attn BF16 KV / Token** | `92.0 KiB/tok` (`23L×4KV×256`) | `24.0 KiB/tok` + QSA Top-2048 稀疏读取 |
| **GDN 恒定 FP32 状态** | `552.00 MiB/seq` (`69L×128V`) | `108.00 MiB/seq` (`36L×48V`) |

---

## 4. 预训练与稳定优化工程（§3）

1. **成本跃迁（§1 Table 11）**：`Qwen3.8-Flash-Next-Base` 凭借上述四项设计，仅以 **`1/3` 激活参数、`1/3` 训练 Token 量与约 `1/9` 训练 FLOPs**，在 14 项预训练基准中的 8 项直接击败 `Qwen3.7-Plus-Base` (397B-A17B)。
2. **Muon + Split Fused Params + 放弃 Batch Warmup（§3.1–§3.2）**：
   - 采用极小极大最优的 **Polar Express 8 步 Newton-Schulz** 系数；所有 Megatron 融合投影（QKV、GDN 输入、SwiGLU gate/up）在正交化前必须按独立算子/头拆分再分别执行 NS 迭代，最后收进同一 **CUDA Graph**；MoE Router、GR 低秩投影、向量门控、Embedding/Head 保留 AdamW（N-gram 用无 WD 的 Adam）。
   - **颠覆 Batch-Size Warmup**：拟合新缩放律并对比 4T 预算运行发现，Muon 容忍大 Batch 与高学习率，渐进式增大 Batch 不仅多花 **`18.8%`** 优化步数，且早期高梯度噪声导致最终 Loss 更差（`Fig. 8b`），故生产训练直接满 Batch 起步。
3. **无任何显式限幅的零尖峰稳定（§3.3）**：在 $4\times$ 最优学习率高压测试下，`AdamW` 每 10K 步炸出 `183` 次 Loss Spike，而 **`Muon + GR` 录得 `0` 次 Spike 且全程不触发梯度裁剪**；全尺寸正式训练在**不依赖 `qk-clip` 或 `SwiGLU-clip`** 的前提下实现平滑零突变收敛。

---

## 5. 后训练与 Qwen4-Max 现状

- **`Qwen3.8-2.4T-A95B`（Qwen3.8-Max）**：支持可调 `reasoning_effort` 与跨消息历史思考保留（`preserve_thinking`），在 `PaperBench` (`93.0`)、`Terminal Bench 2.1` (`86.6`)、`FrontierSWE` (`73.5`)、`WideSearch` (`81.9`) 上对齐前沿闭源模型。
- **`Qwen3.8-Flash-Next` CPT 与对齐**：在 `256K` 序列上分两阶段注入 QSA（Stage 1 2B tokens 稠密 MaxPool KL 蒸馏 → Stage 2 200B tokens 融合核稀疏训练），后训练在 `DeepSWE 1.1` (`58.7`)、`SWE-bench Multilingual` (`81.0`) 以 6B 激活参数超越 `Qwen3.7-Plus` 与 `DeepSeek-V4-Flash-0731`。
- **`Qwen4-Max`（2026-11-16 发布）**：阿里云推出的闭源生产旗舰，确认具备 **2.4 T 总参数、~71 B 激活参数、原生 1M 上下文、全模态理解（图/音视频输入→文本输出）**，在 Work360 等复杂企业代理基准下较 Qwen3.8-Max 进一步压缩推理 Token 消耗与调用成本（`\$1.50 / \$4.50` per 1M tokens）。其余具体层配比、训练语料及后训练内部细节官方尚未开源披露，均标注 **`未公开`**。

---

## 6. AI Infra：Canzona 与 FlashQLA

- **Canzona 动态负载均衡系统（§3.1）**：因 Muon 的 NS 计算复杂度按 $\max(A,B)\min(A,B)^2$ 呈立方增长，传统按参数量均分 ZeRO-1 桶会产生严重长尾掉队。**Canzona** 以估计 NS 浮点量做 $\alpha$-均衡静态不切分装箱，并通过异步 Micro-Group All-to-All 在 TP 间快速重建完整矩阵后再下发计算，彻底保留 Megatron Reduce-Scatter 通信重叠。
- **FlashQLA（TileLang）**：针对 GDN 编写的融合线性注意力内核库，在 NVIDIA GPU 上取得相比开源 FLA Triton 基线 **前向 `2–3×`、反向 `~2×`** 实测加速（§2.1.1）。
