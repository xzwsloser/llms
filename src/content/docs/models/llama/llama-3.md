---
title: "Llama 3 至 Llama 3.3 (15T Dense 巅峰与 405B 4D 并行)"
description: "128K Tiktoken 词表、15T 语料与三阶段 128K 长上下文退火、DPO 后训练体系及万六卡 H100 4D 并行工程"
sidebar:
  order: 2
---

> **资料检索日期**：`2026-12-03`  
> **溯源范围**：*The Llama 3 Herd of Models*（`arXiv:2407.21783`）、Llama 3.1/3.2/3.3 官方发布说明与 HF `meta-llama` / `transformers` `modeling_llama.py`。

## 一、模型概览

| 指标 / 规格 | Llama-3.1-8B | Llama-3.1-70B / 3.3-70B | Llama-3.1-405B | Llama-3.2 (1B/3B &amp; 11B/90B-Vision) |
| :--- | :--- | :--- | :--- | :--- |
| **发布时间** | `2024-04 / 07` | `2024-04 / 07 / 12` | `2024-07-23` | `2024-09` |
| **模型类型** | Dense Decoder-Only | Dense Decoder-Only | 旗舰 Dense Decoder-Only | 端侧剪枝蒸馏 Dense &amp; 跨注意力多模态 |
| **总参数量（校验）** | `8.030B` (`8B`) | `70.554B` (`70B`) | **`405.853B`** (`405B`) | `1.23B` / `3.21B` · `11B` / `90B` |
| **模型层数 (`L`)** | `32` | `80` | **`126`** | `16` / `28`（文本基座） |
| **Hidden Size (`H`)** | `4,096` | `8,192` | **`16,384`** | `2,048` / `3,072` |
| **FFN Intermediate (`I`)** | `14,336` | `28,672` | **`53,248`** | `8,192` / `8,192` |
| **Attention (`n_q` / `n_kv`, `d_h`)** | `32` / `8`, `128` (GQA) | `64` / `8`, `128` (GQA) | **`128` / `8`, `128` (GQA 16:1)** | `32/8` (`64`), `24/8` (`128`) |
| **Context Length** | `8K` → **`128K`** (Llama 3.1) | `8K` → **`128K`** | **`128,000`** | `128,000` |
| **Vocabulary Size** | `128,256` (`tiktoken`) | `128,256` (`tiktoken`) | `128,256` (`tiktoken`) | `128,256` (`tiktoken`, 1B/3B Weight Tying) |
| **预训练 Token 数** | `15T` | `15T` | **`15.6T`**（含退火） | 基于 8B/70B 剪枝与知识蒸馏 |
| **训练精度与集群** | `BF16` (H100) | `BF16` (H100) | **`BF16` + 推理解析 `FP8` (`16,384 × H100`)** | 支持 SpinQuant / QAT INT4 |

> **关键工程演进**：`Llama 3.3-70B`（`2024-12`）在不改变任何架构参数的情况下，纯粹依赖改进的后训练（在线强化与高质量对齐）便在诸多推理与编码基准上打平甚至逼近此前 `405B` 旗舰。

---

## 二、模型架构与长上下文设计

Llama 3 团队在 `arXiv:2407.21783` §3.2 明确指出：**特意放弃激进的 MoE 或非主流注意力变体，转而采用极简且极度稳定的标准 Dense Transformer**，以最大限度降低在 `16,384` 张 H100 上冲刺 `3.8 × 10^25 FLOPs` 时的集群故障风险与数值不稳定性。

Llama 3 的语言主干、视觉适配和训练阶段见 [The Llama 3 Herd of Models，论文图 1](https://arxiv.org/pdf/2407.21783)（检索日期 2026-12-03）。

1. **全系标配 GQA-8 与 `128K` Tiktoken 词表**：
   - 将所有尺寸（从 `8B` 到 `405B`）统一切换至 **8-head GQA**；其中 `405B` 的 Q/KV 压缩比高达 **`128 : 8 = 16 : 1`**；
   - 词表从 Llama 2 的 `32,000` 扩增 4 倍至 **`128,256`**（复用 `100K` OpenAI `tiktoken` + 新增 `28K` 多语言词元），将英文压缩率由 `3.17` 提升至 `3.94 chars/token`，不仅减少 `~20%` 序列长度与计算量，而且在多语言词元上避免退化成零碎字节流。
2. **Document-Masking 防跨文档注意污染**：
   - 长序列拼包（Packing）时使用块对角注意力掩码，**严格屏蔽同一序列内部不同拼接文档之间的交叉 Attention**；虽然在通用 `8K` 下收益微小，但在后期长上下文检索与多任务稳定训练中发挥核心隔离作用。
3. **RoPE 基频跃迁与 3.1 分段波长缩放**：
   - 将基础基频由 `10,000` 直接抬高 50 倍至 **`500,000`**（依据 Xiong et al. 2023 验证支持 32K+）；
   - 在扩窗至 **`128K`** 时，`Llama 3.1` 在 HF `rope_type="llama3"` 中引入三段频率混合策略：高频波段（波长 `< L_orig / 4`）完全不缩放保持局部精确分辨率；低频波段（波长 `> L_orig`）直接按比例除以 `factor=8`；中频波段在两阈值之间线性平滑过渡。
4. **Llama 3.2 多模态分支（Adapter Cross-Attention）**：
   - 与 Llama 4 不同，Llama 3.2-11B/90B Vision 采用的是**外挂跨注意力（Cross-Attention Adapter）**方案：冻结文本语言模型主干权重，在每 4 层插入一组可训练视觉 Cross-Attention 层对齐单独训练的 ViT 图像特征，确保纯文本能力零损失但深度跨模态融通受限。

---

## 三、参数量与 KV Cache 核算

以 **Llama-3.1-405B** 为典型核算样本（$L = 126, H = 16384, I = 53248, n_q = 128, n_{\mathrm{kv}} = 8, d_h = 128, V = 128256$）：

1. **Embedding &amp; Unembedding（独立参数）**：

   $$
   P_{\mathrm{emb+head}}=2VH=2\cdot128{,}256\cdot16{,}384=4{,}202{,}692{,}608.
   $$

2. **单层 Attention（GQA 16:1，无 Bias）**：

   $$
   \begin{aligned}
   P_{\mathrm{attn}}^{(1)}
     &=2Hn_qd_h+2Hn_{\mathrm{kv}}d_h\\
     &=\tfrac{17}{8}H^2\approx570.43\times10^6.
   \end{aligned}
   $$

3. **单层 SwiGLU FFN**：

   $$
   P_{\mathrm{ffn}}^{(1)}=3HI=2{,}617{,}245{,}696.
   $$

4. **126 层总量校验**：

   $$
   \begin{aligned}
   P_{\mathrm{total}}
    &=P_{\mathrm{emb+head}}+L\bigl(P_{\mathrm{attn}}^{(1)}+P_{\mathrm{ffn}}^{(1)}+2H\bigr)+H\\
    &=405{,}853{,}388{,}800\approx405.853\times10^9.
   \end{aligned}
   $$

5. **BF16 KV Cache 对比（单序列，131,072 token）**：
   - **Llama-3.1-8B**：`32L × 2 × 8 × 128 × 2B = 128.00 KiB/token`（128K 下约 `16 GiB`）；
   - **Llama-3.1-70B**：`80L × 2 × 8 × 128 × 2B = 320.00 KiB/token`（128K 下约 `40 GiB`）；
   - **Llama-3.1-405B**：`126L × 2 × 8 × 128 × 2B = 504.00 KiB/token`（128K 满序列单条请求即占 **`63 GiB`**——尽管比 MHA 省 16 倍，依然逼近单张 80GB H100 上限，这也直接逼迫 Meta 在下一代 **Llama 4** 上转向 MoE + 3:1 Chunked/NoPE）。

---

## 四、预训练：15T 语料配比、多阶段长窗与退火定律

### 4.1 `15T` 多语言语料配比（`arXiv:2407.21783` §3.1）

Llama 3 首次系统揭示了“数据质量分类器 + Scaling Law 定配比 + 退火（Annealing）”三位一体范式：
- **清洗管线**：URL PII 过滤 → HTML 去噪保留公式/代码块结构 → **三级去重**（URL 级 + 文档级 MinHash + 行级高频计数剔除）→ **DistilRoberta / Llama-2 模型质量打分器**（筛选“推理密集与百科质感”高分文本）；
- **最终配比**：通用知识（`~50%`）、数学与逻辑推理（`~25%`）、代码（`~17%`）、多语言语料（`~8%`）。

### 4.2 三阶段预训练与超长上下文延伸（`§3.4`）

1. **阶段 1 — 大规模 `8K` 主预训练**：
   - `405B` 在 Cosine 学习率调度（峰值 $8 \times 10^{-5}$、2000 步 Warmup，8000 步线性把 Batch Size 从 `4M` → `8M` → `16M` tokens）上消耗绝大多数 `15T` tokens，利用 **Scaling Laws 在 100M~10B 代理模型上外推预测 `405B` 精确 Loss（误差 $< 1\%$）**。
2. **阶段 2 — 六步渐变式 `8K → 128K` 长上下文扩展（`800B` tokens）**：
   - 将 `max_seq_len` 分 6 阶逐步由 `8K` 拉升至 `128K`，验证“短窗口高频退化评估 + 长距离 Needle-in-a-Haystack 100% 召回率”，全程保持长短文本混合防止短文性能倒退。
3. **阶段 3 — 高质退火（Annealing，最后 `40M tokens`）**：
   - 学习率线性退火至 `0`，同时暴力重采样高价值代码、数学（含 GSM8K/MATH 风格推导文本）与精选高质量知识，**单阶段即可白嫖数个百分点的数学与编码增益**——甚至被用来“免费评估新合成数据集质量”（在小模型上做 40B token 退火即可线性反映其在 405B 上的净增益）。

---

## 五、后训练：舍弃 PPO，确立 SFT + Rejection Sampling + DPO 循环

与 Llama 2-Chat 依赖复杂 4 模型在线 PPO 不同，Llama 3（`arXiv:2407.21783` §4）全面转向**六轮迭代式“Rejection Sampling (RS) + SFT + DPO”闭环**：

1. **为何放弃 PPO 而选择 DPO**：作者实测指出在 `405B` 尺度下，**DPO 不仅无需训练和常驻价值网络（Critic）及显存极重的在线 Rollout 集群，还拥有更强的训练稳定性与更快收尾速度**，且在长指令遵循、多轮工具与编码评估上优于同期内部 PPO 基线（注：彼时 2024 年中 GRPO/RLVR 推理长 CoT 范式尚未全面爆发）。
2. **六轮迭代闭环流水线**：
   - 先训一个 **Reward Model**（沿用 Llama 2 Margin 损失，加入更严格的推理错误与多语言偏好判别）；
   - **Rejection Sampling**：用当前最强 SFT 模型对每个 Prompt 采样 `K = 10~30` 条候选，由 RM + 规则验证器（代码单测、数学答案比对）筛选最高分作为下一轮精调集，结合合成数据（代码自测试纠错、推理反向验证）再执行全参 SFT；
   - **DPO 精细对齐**：用最新 SFT Checkpoint 生成偏好对 $(y_w, y_l)$（并剔除“仅格式/废话差异”的虚假长回答偏置），叠加极小权重的 NLL 辅助损失稳定生成熵；此外利用 **Model Averaging（对不同超参/数据配方训出的多组 Checkpoint 做指数加权参数平均）**进一步白捡泛化收益。

---

## 六、AI Infra：万六卡 H100 与 4D 并行巅峰工程

`Llama 3.1 405B` 在 **`16,384` 张 NVIDIA H100-80GB（Grand Teton 平台，RoCEv2 400Gbps RDMA 网络 + Tectonic 分布式存储）**上持续运行了 `54 天`，有效训练时间占比 **超过 `90%`**：

1. **4D 并行黄金配比（`[TP=8, CP=1/16, PP=16, DP=128]`）**：
   - **TP = 8**：死锁单机 NVLink 8 卡内部，消除跨机张量通信延迟；
   - **CP = 1 → 16**（长上下文阶段）：采用 **Ring Attention** 将 `128K` 序列沿 Context 维度切至不同节点并利用异步 P2P 隐藏 KV 传输；
   - **PP = 16**：改良 **Interleaved 1F1B**（允许第一和最后 stage 少分几层平衡 Embedding 与 LM Head 显存压力）；
   - **FSDP (ZeRO-3 风格)**：在 128 个 DP 副本之间切分优化器状态、梯度并实现通信计算完全重叠，在 `405B` BF16 全量训练上实现 **`38%~43% MFU`（每卡实测约 400 TFLOPS BF16）**。
2. **大规模集群容错自动化**：在 `54` 天期间共遭遇 **`466` 次作业中断（其中 `419` 次为意外硬件/GPU HBM/NVLink/NIC 故障，约每 3 小时中断一次）**，Meta 依赖 **MAST 全局调度器 + PyTorch TorchSnapshot 异步几秒级检查点**，仅靠 `3` 名工程师运维即自动恢复 `95%` 故障节点。
3. **推理端原生 FP8 Row-wise 量化**：将权重与激活从 BF16 压缩至 FP8，使 `405B` 从需要两机 16 卡降至**单台 8×H100 节点即可高速服务**。

---

## 原始参考资料

- **Llama 3 论文**：*The Llama 3 Herd of Models* (`arXiv:2407.21783`) — https://arxiv.org/abs/2407.21783
- **Llama 3.2 / 3.3 发布**：https://ai.meta.com/blog/llama-3-2-connect-2024-vision-edge-mobile-devices/
- **HF Transformers 实现**：[`modeling_llama.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/llama/modeling_llama.py)
- **资料检索日期**：`2026-12-03`
