---
title: "DeepSeek-V2 与早期模型演进（LLM 67B / MoE 16B / V2）"
description: "从 DeepSeek LLM 7B/67B 与 DeepSeekMoE 16B 到 DeepSeek-V2：首创 Multi-Head Latent Attention (MLA)、DeepSeekMoE 细粒度专家路由与 GRPO 对齐"
sidebar:
  order: 1
---

> **资料检索日期**：`2026-12-03`  
> **研究与核验状态**：已对照 arXiv:2405.04434（DeepSeek-V2）、DeepSeek-V2/V2-Lite/LLM-7B/LLM-67B/MoE-16B 官方 `config.json` 与 `calc_params.py` 数值核验。

## 官方资料与源码索引

| 资料类型 | 说明 | 链接 |
| :--- | :--- | :--- |
| DeepSeek-V2 官方技术报告 | *DeepSeek-V2: A Strong, Economical, and Efficient Mixture-of-Experts Language Model* (arXiv:2405.04434, 2024-05) | [arXiv:2405.04434](https://arxiv.org/abs/2405.04434) |
| DeepSeekMoE 奠基论文 | *DeepSeekMoE: Towards Ultimate Expert Specialization in MoE Language Models* (arXiv:2401.06066) | [arXiv:2401.06066](https://arxiv.org/abs/2401.06066) |
| DeepSeek LLM 奠基论文 | *DeepSeek LLM: Scaling Open-Source Language Models with Longtermism* (arXiv:2401.02954) | [arXiv:2401.02954](https://arxiv.org/abs/2401.02954) |
| 官方 GitHub / HF 权重 | `deepseek-ai/DeepSeek-V2`、`DeepSeek-V2-Lite`、`deepseek-moe-16b-base`、`deepseek-llm-67b-base` | [GitHub: DeepSeek-V2](https://github.com/deepseek-ai/DeepSeek-V2) · [HF: DeepSeek-V2](https://huggingface.co/deepseek-ai/DeepSeek-V2) |
| 核心配置文件 | `config.json`（已抓取至 `research/deepseek/deepseek-v2/`） | [HF: V2 config.json](https://huggingface.co/deepseek-ai/DeepSeek-V2/blob/main/config.json) |

---

## 1. 模型概览与早期代际参数对比

DeepSeek 在 2024 上半年用三步完成从标准稠密模型到“MLA + 细粒度 MoE”核心范式的建立：**DeepSeek LLM (7B/67B)** 验证 2T 语料长周期缩放律；**DeepSeekMoE 16B** 验证细粒度切分与共享专家分离；**DeepSeek-V2 (236B/21B)** 首次将 **Multi-Head Latent Attention (MLA)** 与 **DeepSeekMoE** 结合，在 H800 上相对 67B 稠密模型**节省 42.5% 训练成本、削减 93.3% KV Cache（官方标称含量化口径），并将最大生成吞吐提升至 5.76 倍（>50K tok/s）**（§1, §3.2.3）。

| 参数项 | DeepSeek-LLM 7B | DeepSeek-LLM 67B | DeepSeekMoE 16B | DeepSeek-V2-Lite | **DeepSeek-V2 (236B)** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 发布时间 | 2024-01 | 2024-01 | 2024-01 | 2024-05 | **2024-05** |
| 模型类型 | Dense (MHA) | Dense (GQA-8) | MoE (MHA) | MoE (MLA) | **MoE (MLA)** |
| 总参数量 (`calc_params.py`) | `6.910 B` | `67.425 B` | `16.376 B` | `15.706 B` | **`235.741 B`** |
| 激活参数量 (`calc_params.py`) | `6.910 B` | `67.425 B` | `2.829 B` | `2.661 B` | **`21.376 B`** |
| 层数 (`num_hidden_layers`) | `30` | `95` | `28` (1 Dense + 27 MoE) | `27` (1 Dense + 26 MoE) | **`60`** (1 Dense + 59 MoE) |
| Hidden Size (`d`) | `4096` | `8192` | `2048` | `2048` | **`5120`** |
| Dense FFN / MoE 专家维 | `11008` | `22016` | `10944` / `1408` | `10944` / `1408` | `12288` / **`1536`** |
| Attention Heads (`n_h / n_kv`) | `32 / 32` | `64 / 8` (GQA) | `16 / 16` | `16` (MLA) | **`128`** (MLA) |
| MLA 维度 (`d_c / d'_c / d_h^R`) | — | — | — | `512 / — / 64` | **`512 / 1536 / 64`** |
| Experts（共享 + 路由 / Top-K） | — | — | `2 + 64 / top-6` | `2 + 64 / top-6` | **`2 + 160 / top-6`** |
| Vocabulary Size | `102,400` | `102,400` | `102,400` | `102,400` | **`102,400`** |
| Context Length | `4K` | `4K` | `4K` | `4K` → `32K` (`163840`) | `4K` → **`128K`** (`163840`) |
| 预训练 Token 数 | `2 T` | `2 T` | `2 T` | `5.7 T` | **`8.1 T`** |
| BF16 KV Cache / Token | `480.00 KiB` | `380.00 KiB` | `224.00 KiB` | `30.38 KiB` | **`67.50 KiB`**（69,120 B） |

---

## 2. 模型架构

论文原图：[图 2，DeepSeek-V2 主干](https://arxiv.org/html/2405.04434v5#S1.F2) · [图 3，注意力机制对照](https://arxiv.org/html/2405.04434v5#S2.F3)（检索日期 2026-12-03）。

### 2.1 Multi-Head Latent Attention (MLA) 的诞生与核心推导（§2.1）

标准 MHA 需为长度 $L$ 的序列在每层缓存 $2 n_h d_h L$ 个元素，GQA/MQA 虽通过跨头共享 K/V 降低显存，但在 DeepSeek-V2 的消融实验中（Appendix D.1）精度明显落后于 MHA。MLA 通过**低秩键值联合压缩 + 解耦旋转位置编码（Decoupled RoPE）**实现“显存低如 GQA-2.25 组、效果强于完整 MHA”的突破（Table 1, §2.1.2–§2.1.3）：

1. **键值低秩联合压缩与矩阵吸收**：
   对于注意力输入 $\mathbf{h}_t \in \mathbb{R}^{5120}$，下投影矩阵 $W^{\mathrm{DKV}} \in \mathbb{R}^{512 \times 5120}$ 将其压缩为单个联合潜向量 $\mathbf{c}_t^{KV} \in \mathbb{R}^{512}$，推理时缓存 $\mathbf{c}_t^{KV}$ 作为内容分支，位置键单独缓存（同时训练期也压缩 Query 至 $\mathbf{c}_t^Q \in \mathbb{R}^{1536}$ 以节省激活显存）：

   $$
   \begin{aligned}
    \mathbf{c}_t^{\mathrm{KV}} &= W^{\mathrm{DKV}}\mathbf{h}_t,\\
    \mathbf{k}_{t,i}^{C} &= W_i^{\mathrm{UK}}\mathbf{c}_t^{\mathrm{KV}},\\
    \mathbf{v}_{t,i}^{C} &= W_i^{\mathrm{UV}}\mathbf{c}_t^{\mathrm{KV}}.
    \end{aligned}
   $$

   在自回归解码阶段，键变换可吸收进当前查询 $(W_i^{\mathrm{UK}})^\top\mathbf{q}_{t,i}^C$，值变换可移到潜向量的加权和之后，从而无需把 KV 展开回 `128 × 128 = 16384` 维。

2. **解耦 RoPE（Decoupled RoPE）解决位置矩阵不可交换问题（§2.1.3 式 14–19）**：
   若直接在 $\mathbf{k}_t^C$ 上施加 RoPE，位置旋转矩阵 $R_\Theta$ 会夹在 $W^Q$ 与 $W^{UK}$ 之间，破坏矩阵吸收的结合律。因此 V2 为位置信息开辟独立的低维通道 $d_h^R = 64$：多头 $\mathbf{q}_{t,i}^R \in \mathbb{R}^{64}$ 与**所有头共享的单个键** $\mathbf{k}_t^R \in \mathbb{R}^{64}$：

   $$
   \begin{aligned}
   \mathbf{q}_{t,i}^R &= \operatorname{RoPE}(W^{QR} \mathbf{c}_t^Q)_i \\
   \mathbf{k}_t^R &= \operatorname{RoPE}(W^{KR} \mathbf{h}_t) \\
   \mathbf{q}_{t,i} &= [\mathbf{q}_{t,i}^C;\, \mathbf{q}_{t,i}^R], \quad \mathbf{k}_{t,i} = [\mathbf{k}_{t,i}^C;\, \mathbf{k}_t^R]
   \end{aligned}
   $$

   由此每个 token 每层只需缓存 $(d_c + d_h^R) = 512 + 64 = 576$ 个元素（$= 4.5\, d_h$，等效 2.25 组 GQA 的缓存体量），且由于引入低秩瓶颈，在训练中还于压缩潜向量后加设了额外 RMSNorm 与缩放因子保障数值稳定（§3.1.2）。

### 2.2 DeepSeekMoE（2+160 专家与三大辅助负载均衡损失，§2.2）

- **细粒度切分 + 共享专家隔离（式 20–22）**：将 60 层中除 L0 稠密层外的所有 FFN 替换为 $N_s = 2$ 个常驻共享专家（捕捉跨语境共性知识）+ $N_r = 160$ 个细粒度路由专家（`moe_intermediate_size = 1536`），每次通过 **Softmax 门控**选出 $K_r = 6$ 个专家，激活缩放因子 `routed_scaling_factor = 16.0`：

  $$
  \mathbf{h}_t' = \mathbf{u}_t + \sum_{i=1}^{2} \operatorname{FFN}_i^{(s)}(\mathbf{u}_t) + \sum_{i=1}^{160} g_{i,t} \operatorname{FFN}_i^{(r)}(\mathbf{u}_t)
  $$

- **设备受限路由（Device-Limited Routing，§2.2.2）**：所有 160 路由专家均匀分布在 $D = 8$ 张卡（节点）上，强制每个 Token 最多路由到 $M = 3$ 个设备（`topk_group = 3`, `n_group = 8`），将 All-to-All 通信目的地上限锁定在 3 台设备内。
- **三路辅助负载均衡损失（§2.2.3）**：与后续 DeepSeek-V3 取消辅助损失不同，V2 仍依赖三项可微惩罚（$\alpha_1 = 0.003$ 专家均衡、$\alpha_2 = 0.05$ 设备均衡、$\alpha_3 = 0.02$ 接收通信量均衡），并在训练期辅以设备容量因子 $1.0$ 的 **Token-Dropping** 策略（同时保证 ~10% 序列永不丢弃，§2.2.4）。

---

## 3. 参数量与模型规模

运行 `research/scripts/calc_params.py research/deepseek/deepseek-v2/config.json` 得精确核验结果（BF16 精度假设）：

| 模块 | 计算维度 | 参数量 | 占主干比 |
| :--- | :--- | :---: | :---: |
| Embedding + LM Head | `2 × 102400 × 5120` | `1,048,576,000` (1.049 B) | `0.44%` |
| Attention (60L MLA) | `dc_q=1536, dc=512, nh=128, dh=128+64` | `8,953,651,200` (8.954 B) | `3.80%` |
| Dense FFN (L0, 1L) | `3 × 5120 × 12288` | `188,743,680` (0.189 B) | `0.08%` |
| MoE FFN (L1–59, 59L) | `59 × (162 × 3×5120×1536 + 5120×160)` | `225,549,844,480` (225.550 B) | `95.68%` |
| **总参数量** | 60 层完整模型 | **`235,741,434,880` (235.741 B)** | `100%` |
| **单 Token 激活参数** | 含完整 Embed+Head + 60L MLA + 1L Dense + 59L×(2+6) | **`21,375,800,320` (21.376 B)** | `9.07%` |
| **BF16 KV Cache / Token** | `60 × (512 + 64) × 2 B` | **`69,120 B` (`67.50 KiB`)** | 较 67B 降 `82.2%` |

*(注：官方报告称“KV cache 减少 93.3%”是在 `V2` 开启 6-bit 均值 KV 量化及与标准 MHA/GQA 对比基准下的部署口径，§3.2.3；纯 BF16 原始元素数对比 DeepSeek 67B 为 `69,120 B` vs `389,120 B`。）*

---

## 4. 预训练（8.1T 语料与 YaRN 扩展 §3.1）

- **数据规模与构成（§3.1.1）**：构建 `8.1 T` tokens 双语多源语料，其中**中文 Token 数量比英文多约 12%**；优化互联网数据清洗召回被误删语料，同时开展争议价值去偏滤除（Appendix E 说明了这导致 MMLU 道德子集因文化标准差异得分偏低）。Tokenizer 沿用 DeepSeek 67B 的 100K BBPE（精确 `vocab_size = 102,400`）。
- **优化与超参（§3.1.2）**：AdamW（$\beta_1=0.9, \beta_2=0.95, \text{wd}=0.1$）；Warmup-and-Step-Decay 学习率（前 2K 步升至峰值 `2.4e-4`，在约 `60%` 与 `90%` tokens 处各乘以 `0.316`）；Batch Size 在前 `225B` tokens 内从 `2,304` 线性升至 `9,216`；基础预训练序列长度 `4K`。
- **YaRN 长上下文扩展（§3.1.4）**：仅对携带位置编码的共享键 $\mathbf{k}_t^R$ 施加 YaRN（scale $s=40, \alpha=1, \beta=32$），并以 $\sqrt{t} = 0.0707\ln s + 1$ 调节 Attention 熵。在 `32K` 序列、576 条/批下继续训练 `1,000` 步即可在 `128K` NIAH 测试全绿通过。

---

## 5. 后训练（1.5M SFT + 两阶段 GRPO §4）

1. **SFT（§4.1）**：`1.5M` 条对话样本（`1.2M` 有用性 + `0.3M` 安全性），训练 `2 epochs`，学习率 `5e-6`。
2. **两阶段 GRPO RL（§4.2）**：首次在通用旗舰大模型中落地 **Group Relative Policy Optimization (GRPO)**：
   - **Stage 1（Reasoning Alignment）**：用编译器反馈和数学真值训练奖励模型 $RM_{\text{reasoning}}$，专攻代码与数学推理长程优化；
   - **Stage 2（Human Preference Alignment）**：组合 $c_1 RM_{\text{helpful}} + c_2 RM_{\text{safety}} + c_3 RM_{\text{rule}}$ 多奖励框架对齐人类偏好。

---

## 6. AI Infra（HAI-LLM 训练栈 §3.1.3 &amp; §4.2）

- **零张量并行（TP=1）分布式训练（§3.1.3）**：基于内部 **HAI-LLM** 框架，采用 **16-way Zero-Bubble Pipeline Parallelism + 8-way Expert Parallelism + ZeRO-1 Data Parallelism**；由于仅激活 21B 参数且对部分算子做重计算，彻底省去跨卡 Tensor Parallelism，消除 TP `AllReduce` 通信墙壁。
- **计算与通信重叠**：将 Shared Experts 的独立前向/反向计算与 Routed Experts 的 EP `All-to-All` 通信重叠；定制 CUDA Routing/Grouped Linear 算子，并以改进版 **FlashAttention-2** 加速 MLA。在 H800 集群上，每 1T tokens 训练耗时仅 **172.8K GPU 小时**（DeepSeek 67B 需 **300.6K GPU 小时**，节省 `42.5%`）。
- **RL 混合引擎与 CPU Offload（§4.2）**：采用训练与推理（**vLLM 大批生成**）异构并行的 Hybrid Engine，并实现细粒度 CPU/GPU 参数异步调度。推理侧配合 FP8 权重与均摊 6-bit KV 量化，在单机 8×H800 上实现 Prompt 吞吐超 `100K tok/s`、生成吞吐超 `50K tok/s`。
