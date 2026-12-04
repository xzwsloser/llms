---
title: "MiniMax-M3 & M3.1-Flash：MiniMax Sparse Attention (MSA)、原生多模态与 DSpark 加速"
description: "深度解析 MiniMax-M3 与 M3.1-Flash (428B/23B) 的官方 config.json 与 MiniMax Sparse Attention (arXiv:2606.13392) 论文，拆解分组块级稀疏、Exp-Free TopK、KV-Outer 内核、swigluoai 与 DSpark 投机。"
sidebar:
  order: 4
---

> **资料检索日期**：`2026-12-03`  
> **官方定位与代码区分**：本报告基于官方论文 [`arXiv:2606.13392v2`](https://arxiv.org/abs/2606.13392) (`MiniMax Sparse Attention`)、官方开源内核仓库 [`MiniMax-AI/MSA`](https://github.com/MiniMax-AI/MSA) 与 Hugging Face 仓库 [`MiniMaxAI/MiniMax-M3`](https://huggingface.co/MiniMaxAI/MiniMax-M3) / [`MiniMaxAI/MiniMax-M3.1-Flash`](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash)（2026 年 11 月更新）的 `config.json` 与 Model Card 编写；部分未在 M3 单独披露的通用预训练总 Token 数与内部配比标注为 `未公开`。

![MiniMax-M3 / M3.1-Flash 核心机制：MiniMax Sparse Attention (MSA)](/llms/diagrams/minimax/minimax-m3-msa.svg)

图 1。MSA 的分块索引、Top-K 选择和稀疏注意力。来源为本文所引 MSA 论文、MiniMax-M3 模型卡及配置。（资料检索日期 2026-12-03）。

---

## 1. 模型概览：以块稀疏架构兼得 GQA 精度与百万级推理速度

在 `M2` 发现线注和固定 SWA 的结构短板之后，2026 年中至 11 月 MiniMax 推出了彻底整合 **原生多模态（Text + Image + Video 从第 1 步联合训练）** 与 **全层 MiniMax Sparse Attention (MSA)** 的旗舰底座 **`MiniMax-M3` (`~428B / 23B`)** 及其高速推理优化演进版 **`MiniMax-M3.1-Flash`**。得益于纯正基于标准 GQA 接口的块稀疏化设计，**M3 在 `1M` 上下文下将单 Token 算力压缩至 M2 的 `1/20`，实测获得 `9×` Prefill 与 `15×` Decode 加速**（`M3.1-Flash` 再结合 `QAT + DSpark` 实现线上提速 `3×` 与降本 `70%`）。

| 核心配置条目 | MiniMax-M3 (`minimax_m3_vl`) | MiniMax-M3.1-Flash (`2026-11`) |
| :--- | :--- | :--- |
| **Arch 类名** | `MiniMaxM3SparseForConditionalGeneration` | `MiniMaxM3SparseForConditionalGeneration` |
| **总参数 / 激活（官方 / 文本 cfg）** | **`~428B` / `~23B`**（文本 cfg `425.95B / 25.74B`） | 同底层 `~428B / ~23B` 底座 |
| **层数 $L$ (Dense + MoE)** | `60` (`3 Dense + 57 MoE`, `moe_layer_freq`) | `60` (`3 Dense + 57 MoE`) |
| **隐维 $H$ / Dense $d_{\mathrm{ffn}}$** | `6,144` / `12,288` | `6,144` / `12,288` |
| **Attention 基础配置** | GQA (`64Q / 4KV`, $d_h=128$) + **Per-Head QK-Norm** | 同左，配 `use_gemma_norm=true` (`Zero-Centered`) |
| **稀疏注意力 (MSA)** | **全 60 层 MSA**: `index_heads=4, d_idx=128, b=128, topk=16` | 同左（`sparse_attention_freq=[1]*60`） |
| **MoE 专家设计** | `128 Routed + 1 Shared`, `Top-4` ($d_m=d_s=3072$, `scale=2.0`) | 同左 |
| **激活与限幅 (`swigluoai`)** | `hidden_act="swigluoai"` ($\alpha=1.702, \text{limit}=7.0$) | 同左，原生 **`QAT` (`NVFP4 / MXFP8`)** |
| **RoPE 与上下文** | 50% Partial RoPE (`rotary_dim=64, θ=5,000,000`), **`1M`** | **`rope_theta = 10,000,000`**, **`1M`** |
| **投机解码 / 推理配置** | `num_mtp_modules = 7` | 升级内置 **DSpark** 草稿头；三态 `thinking` |
| **BF16 KV Cache / 预训练 Token** | `120.00 KiB / tok` (稀疏读 `≤2048` tok) / **`未公开`** | 同左 / **`未公开`** |

---

## 2. MiniMax Sparse Attention (MSA) 深度解析（`arXiv:2606.13392`）

奉行“奥卡姆剃刀”原则，**MSA** 没有改动底层的 GQA 存储格式与位置编码，而是给每个标准 GQA 层旁挂了一个极轻量的 **块级索引分支（Index Branch）**：

### 2.1 双分支数学计算与分组块选择（§3.1, Eq. 5–8）

1. **轻量 Index 分支（4 Heads × 128d，跨组共享单头 Key）**：
   对于输入 $\mathbf{X} \in \mathbb{R}^{N\times d}$，先线性映射出 $H_{\mathrm{kv}}=4$ 组 Query 与 **仅有 1 头的共享 Key**：

   $$
   \begin{aligned}
   \mathbf{Q}^{\mathrm{idx}}
     &=\operatorname{Reshape}(\mathbf{X}\mathbf{W}_q^{\mathrm{idx}})
       \in\mathbb{R}^{N\times H_{\mathrm{kv}}\times d_{\mathrm{idx}}},\\
   \mathbf{K}^{\mathrm{idx}}
     &=\mathbf{X}\mathbf{W}_k^{\mathrm{idx}}
       \in\mathbb{R}^{N\times d_{\mathrm{idx}}}.
   \end{aligned}
   $$

   将序列划为长度 $B_k=128$ 的块 $\mathcal{B}_1,\dots,\mathcal{B}_B$，由第 $i$ 个 Query 在第 $r$ 组对第 $b$ 块的因果可见位置取最大值。记 $b(i)$ 为当前位置所在块，$\mathcal{B}^{\mathrm{past}}_i=\{1,\dots,b(i)-1\}$，$k_i=\min(k-1,b(i)-1)$：

   $$
   \begin{aligned}
   M_{i,b}^{\mathrm{idx},(r)}
     &=\max_{\substack{j\in\mathcal{B}_b\\ j\le i}}
       \frac{(\mathbf{Q}^{\mathrm{idx}})_i^{(r)}(\mathbf{K}^{\mathrm{idx}})_j^{\top}}
            {\sqrt{d_{\mathrm{idx}}}},\\
   \mathcal{I}_i^{(r)}
     &=\{b(i)\}\cup
       \operatorname{TopK}_{b\in\mathcal{B}^{\mathrm{past}}_i}
       \bigl(M_{i,b}^{\mathrm{idx},(r)},k_i\bigr).
   \end{aligned}
   $$

   按论文 §3.2 的 Local Block 约定，局部块占用一个名额，无可见位置的块不进入候选。M3 中 $k=16$，每个 Query 最多读取 $16\cdot128=2{,}048$ 个可见 token（含当前位置），第 $r$ 组的 16 个 Query 头共享块集合。
2. **主分支精确注意与 `Gradient Detach + KL Loss`（§3.2）**：
   主分支仅聚合并计算 $\mathcal{I}_i^{(r)}$ 内的精确 Softmax 注意力（复杂度与序列长度 $N$ 脱钩，对每个 Query 的读取量上界为 $\mathcal{O}(k B_k)$）。训练时，**切断 Index 分支从主分支回传的梯度**，单独对选中的可见 Token 子集用稀疏 KL 散度将 索引分布对齐至组平均的主分支注意力分布，辅以 Indexer Warmup 和前 3 层特征差异开关（`M3` 前 3 层 `sparse_disable_index_value=[0,0,0,1,1,...]`）。

### 2.2 三项硬核 GPU Kernel 共设计（§4）

为什么很多稀疏注意力理论省 FLOPs、实测却不快？MSA 给出了完整的底层 GPU 破局答案：
1. **Exp-Free Top-K + 线程寄存器排序（§4.1）**：因块内取 Max 与 Top-K 选址均保持单调不变性，Indexer **完全跳过昂贵的 $\exp$ Softmax 计算**；面向 $k=16$ 小选中集，直接在单线程私有寄存器堆内完成 Top-K，杜绝跨线程 Shared Memory 争用；
2. **KV-Outer 稀疏布局 + 预调度 Tile 拼接（§4.2）**：热门 KV 块被大量 Query 集中访问，若按常规 Query-Outer 遍历会导致严重读放大与负载倾斜。MSA **反转外层循环为 KV-Outer**：先按 KV 块聚集所有选中它的离散 Query 并 **无缝拼接填满 Tensor Core MMA 阵**，依靠预先编排好的 Tile 分片与两阶段无原子锁归约，在 H800 上彻底跑满算力；
3. **前向融合 LSE 与实测极限加速度（§4.3, §5）**：在 109B MoE (3T tokens) 对照上，MSA 以完全持平 GQA 的下游精度，在 **`1M` 长度降低算力 `28.4×`**，取得 **`14.2×` 预填充加速与 `7.6×` 解码墙钟加速**！

---

## 3. 配置细节亮点与 M3.1-Flash 演进

- **`swigluoai` 与 `Zero-Centered Gemma Norm`**：`M3/M3.1-Flash` 在激活层配置 `swigluoai`（`alpha=1.702, limit=7.0`，源自 GPT-oss 风格的限幅带偏线性门激活家族）结合 `use_gemma_norm=true`（$(1+w)$ 参数化 RMSNorm），稳定 60 层与原生 ViT 共同训练；
- **`M3` (`7 MTP`) → `M3.1-Flash` (`DSpark` + `QAT` + `Adaptive Thinking`)**：支持 `enabled / adaptive / disabled` 三档思维控制，在 `M3.1-Flash` 实测 `BankerToolBench 76.2`、`DeepSWE v1.1 73.7`、`OSWorld V2 61.7`、`CyberGym 82.2`、`Automation-Bench 62.8`（榜首）。

---

## 4. 关键文献与官方索引

- **MiniMax Sparse Attention (arXiv:2606.13392)**: https://arxiv.org/abs/2606.13392
- **官方内核与权重**: https://github.com/MiniMax-AI/MSA | [`MiniMaxAI/MiniMax-M3`](https://huggingface.co/MiniMaxAI/MiniMax-M3) | [`MiniMaxAI/MiniMax-M3.1-Flash`](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash)
