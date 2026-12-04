---
title: "DeepSeek-V3 技术深度解析"
description: "671B/37B MoE 架构、MLA 矩阵吸收、Auxiliary-Loss-Free 路由、MTP、FP8 细粒度量化与 DualPipe 系统工程全解析"
sidebar:
  order: 2
---

> **资料检索日期**：`2026-12-03`  
> **研究与核验状态**：已对照 arXiv 技术报告、官方推理源码、`config.json` 与 Hugging Face 适配源码，经 Gemini 与 Codex CLI (`gpt-6.2-sol`) 协同推导与多轮技术审查修订。

## 官方资料与源码索引

| 资料类型 | 说明 | 链接 |
| :--- | :--- | :--- |
| 官方技术报告 | *DeepSeek-V3 Technical Report* (arXiv:2412.19437, v1 2024-12-27 / v2 2025-02-18) | [arXiv:2412.19437](https://arxiv.org/abs/2412.19437) |
| 官方 GitHub 仓库 | `deepseek-ai/DeepSeek-V3`（含 `inference/model.py`、`inference/kernel.py` 与 `README_WEIGHTS.md`） | [GitHub: DeepSeek-V3](https://github.com/deepseek-ai/DeepSeek-V3) |
| 模型权重与 Hugging Face 适配 | `deepseek-ai/DeepSeek-V3`（含 `modeling_deepseek.py`） | [HF: DeepSeek-V3](https://huggingface.co/deepseek-ai/DeepSeek-V3) |
| 官方配置文件 | `config.json`（完整 61 层超参数与 FP8 / YaRN 配置） | [HF: config.json](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/config.json) |
| 核心前置算法论文 | MLA & DeepSeek-V2 (`arXiv:2405.04434`) · DeepSeekMoE (`arXiv:2401.06066`) · Aux-Loss-Free (`arXiv:2408.15664`) · GRPO (`arXiv:2402.03300`) · YaRN (`arXiv:2309.00071`) | [DeepSeek-V2](https://arxiv.org/abs/2405.04434) · [DeepSeekMoE](https://arxiv.org/abs/2401.06066) · [Aux-Loss-Free](https://arxiv.org/abs/2408.15664) |

---

## 1. 模型概览

| 参数项 | 数值 / 配置 | 来源依据 |
| :--- | :--- | :--- |
| 发布时间 | 权重开源发布：2024-12-26；arXiv v1 提交：2024-12-27；arXiv v2：2025-02-18 | [arXiv:2412.19437](https://arxiv.org/abs/2412.19437) |
| 模型类型 | Sparse MoE Causal LM（MLA + DeepSeekMoE + 1-depth MTP） | `config.json` L2, §2 |
| 总参数量 | **671.03 B**（主体 61 层精确 `671,026,419,200`）；逻辑去重含 1 层 MTP 为 **682.64 B**（`682,636,487,424`）；HF 发布权重文件标称 **685 B**（671B 主模型 + 14B MTP） | `calc_params.py` & HF Model Card |
| 激活参数量 | **37 B**（论文标称）；按模块计入完整 Embedding 矩阵为 **37.55 B**（`37,552,297,472`）；官方权重说明另记 **36.7 B** | arXiv §1、`calc_params.py`、`README_WEIGHTS.md` |
| 模型层数 (`num_hidden_layers`) | 61（前 3 层 Dense MLP + 后 58 层 MoE）+ 1 层训练期 MTP | `config.json` L15, L31, L33 |
| Hidden Size (`hidden_size`) | `7168` | `config.json` L17 |
| FFN Intermediate Size | Dense 层：`18432`；MoE 单专家：`2048` | `config.json` L19, L23 |
| Attention Heads (`num_attention_heads`) | `128`（MLA 架构） | `config.json` L29 |
| KV Heads / MLA Latent 维度 | 配置 `num_key_value_heads = 128`；MLA 压缩缓存为 `kv_lora_rank = 512` + `qk_rope_head_dim = 64`（`q_lora_rank = 1536`） | `config.json` L20, L32, L34, L36 |
| Head Dimension | `qk_nope_head_dim = 128`，`qk_rope_head_dim = 64`，`v_head_dim = 128` | `config.json` L35–36, L65 |
| Expert 数量 | 256 路由专家（分 8 组 × 32）+ 1 共享专家 | `config.json` L25–27 |
| 每 Token 激活 Expert 数 | 8 个路由专家（限最多 4 组/节点）+ 1 个共享专家 | `config.json` L30, L60 |
| Context Length | 预训练 `4K` → YaRN 扩展 `32K` → `128K`（`max_position_embeddings = 163840`） | §4.2–4.3, `config.json` L21 |
| Vocabulary Size | `129280`（`tie_word_embeddings = false`） | `config.json` L59, L66 |
| 预训练 Token 数 | `14.8 T`（文档级 PSM 格式 FIM 应用率 `0.1`） | §4.1–4.2 |
| 训练精度 | FP8 细粒度混合精度（FP8 GEMM 均用 E4M3；1×128 激活 / 128×128 权重；Attention 后激活缓存用定制 E5M6；CUDA Core FP32 累加） | §3.3, `config.json` L37–45 |
| 训练资源与耗时 | 2048 × NVIDIA H800 GPU，正式训练总计 **2.788M GPU 小时**（按每 GPU 小时 2 USD 计约 557.6 万 USD，不含前期消融研究） | §1 Table 1, §3.1 |

---

## 2. 模型架构

### 2.1 端到端计算流水线（从 Token ID 到 Logits）

![DeepSeek-V3 端到端模型架构图](/llms/diagrams/deepseek/deepseek-v3-arch.svg)

*图 1：DeepSeek-V3 端到端架构与张量流（含 Layers 0–2 Dense、Layers 3–60 MoE 与深度 $D=1$ 的 MTP 模块）。资料来源：arXiv:2412.19437 Fig. 2–3、`config.json` 与 `official_model.py`（检索日期 `2026-12-03`）。 论文原图：[图 2，主干、MLA 与 DeepSeekMoE](https://arxiv.org/html/2412.19437v2#S2.F2) · [图 3，MTP 因果链](https://arxiv.org/html/2412.19437v2#S2.F3)。*

设批大小为 $B$、当前输入序列长度为 $L$、写入当前输入后的总有效 KV 长度为 $T = \text{start\_pos} + L$（历史已缓存长度为 $\text{start\_pos}$）、张量并行/分布式进程数为 $P = \text{world\_size}$、单卡本地头数为 $H_p = 128 / P$。对照官方推理代码 `deepseek-ai/DeepSeek-V3/inference/model.py`（下称 `official_model.py`）的 `Transformer.forward`（L773–798）与 `Block.forward`（L720–735），完整计算流如下：

1. **输入与词嵌入**：`tokens` `[B, L]` 经 `ParallelEmbedding`（`129280 × 7168`）查表；多卡下各 rank 对词表分片查表并将非本地索引置零后执行 `dist.all_reduce`，输出 $h_0 \in \mathbb{R}^{B \times L \times 7168}$（`official_model.py` L107–128, L785）。
2. **位置频率与因果掩码**：`precompute_freqs_cis`（L297–375）预计算 64 维解耦旋转位置的复数频率切片 `[L, 32]`；首次 prefill（$L > 1$）生成上三角 `-inf` 掩码 `[L, L]`，单步 decode（$L = 1$）设为 `None`（L786–789）。*工程注记*：官方示例实现仅生成 `[L, L]` 掩码，若需支持 `start_pos > 0` 的多 token 分块 prefill，须将掩码扩展为 `[L, T]`。
3. **Layers 0–2（前 3 层 Dense Transformer）**：依次执行 Pre-RMSNorm $\rightarrow$ `MLA` $\rightarrow$ 残差相加 $\rightarrow$ Pre-RMSNorm $\rightarrow$ `MLP`（SwiGLU，中间维 $18{,}432$）$\rightarrow$ 残差相加，隐状态保持 `[B, L, 7168]`（`Block.__init__` L715–718）。
4. **Layers 3–60（后 58 层 MoE Transformer）**：Attention 子层仍为 `MLA`，FFN 子层切换为 `DeepSeekMoE`（256 个 `inter_dim=2048` 的路由专家激活 Top-8 + 1 个共享专家），输出 $h_{61} \in \mathbb{R}^{B \times L \times 7168}$。
5. **最终归一化与 LM Head（区分官方推理、HF 适配与论文训练）**：
   - **官方参考推理**（`official_model.py` L792–797）：`h = self.norm(h)[:, -1]` 在投影前只保留本次输入的末位 token 得到 `[B, 7168]`，经 `ColumnParallelLinear` 投影并 `all_gather` 输出 `[B, 129280]`。
   - **Hugging Face 适配**（`modeling_deepseek.py` L1613–1628）：保留全序列隐状态输出 `[B, L, 129280]`，并在传入 `labels` 时执行移位交叉熵（`logits[..., :-1, :]` 对齐 `labels[..., 1:]`）；但注意其 `MoEGate.forward` L438 对 `noaux_tc` 设有 `assert not self.training`，未接入 MTP 模块。
   - **论文训练目标**（arXiv §2.2）：在全序列主自回归交叉熵之外，在主干末层另接 $D=1$ 的 MTP 模块以预测 $t_{i+2}$。

> **实现来源重要区分**：`official_model.py` 中 `ModelArgs`（L55–86）的默认参数（`dim=2048, n_layers=27`）仅为测试占位示例，部署 671B 模型时需加载完整配置；而 Hugging Face 仓库内的 `modeling_deepseek.py` 面向推理与加载适配，非 DeepSeek 内部训练框架 HAI-LLM。

---

### 2.2 核心模块深度解析

#### 2.2.1 Multi-Head Latent Attention (MLA) 与矩阵吸收

![MLA 压缩恢复与推理矩阵吸收流程图](/llms/diagrams/deepseek/mla-detail.svg)

*图 2：MLA 的 Query/KV 低秩压缩、解耦 RoPE 与推理阶段 `absorb` 计算流及逻辑 KV Cache 对比。资料来源：arXiv:2412.19437 §2.1.1 与 `official_model.py`（L412–497）（检索日期 `2026-12-03`）。*

1. **模块作用与设计动机**：标准 MHA 的 KV Cache 随层数与头数线性膨胀（128 头 × 128 维 × 2 需 `32,768` 元素/层/token），成为长上下文与大并发推理的显存带宽瓶颈；而单纯使用 GQA 会损失多头表达容量。MLA 的核心思想是**将 Key 与 Value 联合投影到低维潜在空间（Latent Space, $d_c = 512$）进行存储，并通过线性投影矩阵的结合律在推理时避免展开 KV**。
2. **为什么需要解耦 RoPE（Decoupled RoPE）**：若对压缩后的潜向量上投影键直接施加随位置 $j$ 变化的旋转矩阵 $R_j$，则内容分支点积会变为

   $$
   (\mathbf{c}_t^Q)^\top (W_h^{UQ})^\top R_t^\top R_j W_h^{UK} \mathbf{c}_j^{KV}
   $$

   由于相对位置旋转矩阵 $R_{j-t} = R_t^\top R_j$ 夹在 $W_h^{UQ}$ 与 $W_h^{UK}$ 之间，导致 $W_h^{UK}$ 无法跨时间步提前吸收到 $W_h^{UQ}$ 或 Query 中。因此 DeepSeek-V2/V3 将 Query 和 Key 拆分为**无位置编码的内容分支（`nope`, 128 维）**与**携带 RoPE 的位置分支（`rope`, 64 维）**。
3. **数学计算与矩阵吸收等价推导**（论文 §2.1.1 式 (1)–(11) & §4.2）：
   - **KV 联合压缩与解耦位置键**（输入 $\mathbf{h}_t \in \mathbb{R}^{7168}$）：

     $$
     \begin{aligned}
     \mathbf{c}_t^{KV} &= \operatorname{RMSNorm}(W^{DKV} \mathbf{h}_t) \in \mathbb{R}^{512} \\
     \mathbf{k}_t^R &= \operatorname{RoPE}(W^{KR}\mathbf{h}_t) \in \mathbb{R}^{64}
     \end{aligned}
     $$

     其中 $W^{DKV} \in \mathbb{R}^{512 \times 7168}$，$W^{KR} \in \mathbb{R}^{64 \times 7168}$（`k_pe` 跨所有 128 个头共享，即 MQA 式位置键）。
   - **Query 低秩压缩**（用于降低训练期激活显存）：

     $$
     \begin{aligned}
     \mathbf{c}_t^Q &= \operatorname{RMSNorm}(W^{DQ}\mathbf{h}_t) \in \mathbb{R}^{1536} \\
     \mathbf{q}_{t,h}^C &= W_h^{UQ}\mathbf{c}_t^Q \in \mathbb{R}^{128} \\
     \mathbf{q}_{t,h}^R &= \operatorname{RoPE}(W_h^{QR}\mathbf{c}_t^Q) \in \mathbb{R}^{64}
     \end{aligned}
     $$

   - **标准（`naive` / 训练）注意力分数与缩放**：

     $$
     \begin{aligned}
     \mathbf{k}_{j,h}^C &= W_h^{UK}\mathbf{c}_j^{KV} \\
     \mathbf{v}_{j,h}^C &= W_h^{UV}\mathbf{c}_j^{KV} \\
     s_{t,j,h} &= \left((\mathbf{q}_{t,h}^C)^\top \mathbf{k}_{j,h}^C + (\mathbf{q}_{t,h}^R)^\top \mathbf{k}_j^R\right) \cdot \text{softmax\_scale}
     \end{aligned}
     $$

     当配置中 `max_seq_len > original_seq_len` 时，按 `official_model.py` L434–437，基准缩放 $\frac{1}{\sqrt{128+64}} = \frac{1}{\sqrt{192}}$ 会额外乘以 YaRN 温度系数平方 $(1 + 0.1 \cdot \texttt{args.mscale} \ln \texttt{rope\_factor})^2$（在本配置下为 $(1 + 0.1\ln 40)^2 \approx 1.8739$）。
   - **推理矩阵吸收（`absorb` 模式）等价证明**：
     利用矩阵乘法的结合律，将 $W_h^{UK} \in \mathbb{R}^{128 \times 512}$ 从历史每个 Key 位置 $j$ 移到当前 Query 位置 $t$：

     $$
     (\mathbf{q}_{t,h}^C)^\top (W_h^{UK} \mathbf{c}_j^{KV}) = \big((W_h^{UK})^\top \mathbf{q}_{t,h}^C\big)^\top \mathbf{c}_j^{KV} \triangleq (\tilde{\mathbf{q}}_{t,h}^C)^\top \mathbf{c}_j^{KV}
     $$

     对于 Value 投影 $W_h^{UV} \in \mathbb{R}^{128 \times 512}$，令 $a_{t,j,h} = \operatorname{softmax}_j(s_{t,j,h})$，则输出可先在 512 维潜空间加权后再统一恢复：

     $$
     \mathbf{u}_t = \sum_{h=1}^{128} W_h^O \left(\sum_{j=1}^t a_{t,j,h} W_h^{UV} \mathbf{c}_j^{KV}\right) = \sum_{h=1}^{128} W_h^O W_h^{UV} \left(\sum_{j=1}^t a_{t,j,h} \mathbf{c}_j^{KV}\right)
     $$

4. **工程实现关键细节（`official_model.py` vs 理论合并 vs HF 实现）**：
   - **为何 `official_model.py` 不预乘合并 $W_h^O W_h^{UV}$？** 若将 $\widetilde{W}_h^O = W_h^O W_h^{UV} \in \mathbb{R}^{7168 \times 512}$ 提前合并，输入总维度会从 $128 \times 128 = 16{,}384$ 膨胀到 $128 \times 512 = 65{,}536$（每 token 每层输出投影需 `939.52M FLOPs`）；而 `MLA.forward` L494–496 先算 `scores @ kv_cache` 得到 `[B, L, H_p, 512]`，再分别执行 `W^{UV}` 与 `wo`，仅需 `251.66M FLOPs`（节省 3.73×）。
   - **FLOPs 与显存权衡**：`absorb` 模式将单 token 每层逻辑 KV Cache 从 `naive` 的 `40,960` 元素（80 KiB）压缩到 **`576` 元素（1.125 KiB）**，逻辑压缩比高达 **71.11×（节省 98.59% 显存）**；在 BF16、$B=1$、61 层、`128 Ki`（`131,072`）tokens 下，逻辑 KV Cache 从 `610 GiB` 降至 **`8.58 GiB`**。代价是 Attention 的 Q·K 与 A·V 成对计算量从 $81{,}920\,BLT$ 增至 $278{,}528\,BLT$（**成对计算量为 3.4×**），完美契合自回归 Decode 阶段的 **Memory-Bound** 特性。
   - **多卡 TP 副本差异**：`official_model.py` L439–444 中，`naive` 路径按头数对 `k_cache`/`v_cache` 分片（每 rank $40{,}960/P$），而 `absorb` 路径下每个 TP rank 均保留一份完整 `kv_cache [B, T, 512]` 与 `pe_cache [B, T, 64]`。
   - **Hugging Face 适配差异**：`hf_modeling_deepseek.py` 中的 `DeepseekV3Attention`（L775–851）与 `DeepseekV3FlashAttention2`（L910–1003）**均未实现矩阵吸收**，而是调用 `kv_b_proj` 将潜向量展开成完整 `k_nope` 和 `value_states` 存入 `past_key_value`（FlashAttention2 路径甚至将 128 维 V 填充至 192 维，按 BF16、$B=1$、61 层、`128 Ki` tokens 计算，全头逻辑 KV Cache 达 `732 GiB`）。

---

#### 2.2.2 DeepSeekMoE 与 Auxiliary-Loss-Free 负载均衡

1. **模块结构与残差路径**（论文 §2.1.2 式 (12)–(16) & `official_model.py` `Block.forward` L733–735）：
   DeepSeek-V3 在第 4–61 层（索引 3–60）采用细粒度专家分割与共享专家隔离：每层设 $N_s = 1$ 个常驻激活的共享专家和 $N_r = 256$ 个路由专家，单个专家中间维从 Dense 层的 `18,432` 细分为 `2,048`（约 1/9），每 token 选择 $K_r = 8$ 个路由专家。按照 `Block.forward` 的 Pre-RMSNorm 实现，Attention 输出残差流 $\mathbf{u}_t$ 先经 $\mathbf{x}_t = \operatorname{RMSNorm}(\mathbf{u}_t)$ 后送入 Gate 与专家，再与旁路残差 $\mathbf{u}_t$ 相加：

   $$
   \mathbf{h}_t' = \mathbf{u}_t + \operatorname{FFN}^{(s)}(\mathbf{x}_t) + \sum_{i=1}^{256} g_{i,t}\operatorname{FFN}_i^{(r)}(\mathbf{x}_t)
   $$

   门控亲和度采用 **Sigmoid** 而非 V2 的 Softmax：

   $$
   s_{i,t} = \operatorname{Sigmoid}(\mathbf{x}_t^\top \mathbf{e}_i)
   $$

2. **Group-Limited Routing 与 Auxiliary-Loss-Free 动态偏置**（`Gate.forward` L576–598；HF `MoEGate.forward` L422–473）：
   - **设计动机**：传统 MoE 依赖较大的辅助均衡损失（Auxiliary Loss）防止路由坍缩，但强行在单序列或小局部强制均衡会迫使专家接收不相关 token，损害主任务困惑度与专家特化（论文 §4.5.3）。
   - **两阶段路由选择（对应源码实现）**：为每个专家维护一个非梯度学习的动态偏置 $b_i$（`e_score_correction_bias`），校正得分 $a_{i,t} = s_{i,t} + b_i$：
     1. **组过滤（Group-Limited / 训练期 Node-Limited）**：将 256 个专家均分为 8 个逻辑组（对应训练集群的 8 个节点，每组 32 专家）；计算每组中最高的 2 个校正得分 $a_{i,t}$ 之和作为组得分，选出得分最高的 4 个组（`topk_group = 4`，保留 128 个候选专家，屏蔽其余组为 $-\infty$）。
     2. **组内全局 Top-8 与权重还原**：在保留的 128 个候选中按 $a_{i,t}$ 选出 Top-8 专家集合 $S_t$；**随后取回不含 bias 的原始亲和度 $s_{i,t}$** 做归一化并乘以 `routed_scaling_factor = 2.5`（HF 实现在分母加上 `1e-20` 防除零）：

        $$
        g_{i,t} = \begin{cases} 2.5 \times \dfrac{s_{i,t}}{\sum_{j \in S_t} s_{j,t}}, & i \in S_t \\ 0, & i \notin S_t \end{cases}
        $$

   - **步末动态更新规则**：每个训练 step 统计整个全局 batch 的专家负载，过载专家 $b_i \leftarrow b_i - \gamma$，欠载专家 $b_i \leftarrow b_i + \gamma$。前 `14.3T` tokens 设 $\gamma = 0.001$，最后 `500B` tokens 设 $\gamma = 0.0$ 冻结偏置更新以稳定收敛（§4.2 L791）。
   - **极弱序列级补充损失**：为防止极端单序列内所有 token 挤向同一专家，附加 $\mathcal{L}_{\text{Bal}} = \alpha \sum_{i=1}^{256} f_i P_i$，系数设为极小的 $\alpha = 0.0001$（式 (17)–(20), §4.2 L792）。注意训练框架将 8 个逻辑组直接映射到 8 个物理节点以限制跨节点流量，而单机推理源码（`official_model.py` L584–593）中的 `n_groups=8` 仅作为等价的逻辑分组掩码实现。配合高效负载均衡，DeepSeek-V3 在训练和推理全过程实现 **No Token-Dropping（零丢弃 Token）**。

---

#### 2.2.3 Multi-Token Prediction (MTP)

1. **模块结构与因果链保持**（论文 §2.2 式 (21)–(25)）：
   不同于 Gloeckle et al. (2024) 用多个独立输出头并行预测未来词元，DeepSeek-V3 设置深度 $D=1$ 的顺序因果 MTP 模块，确保在预测 $t_{i+2}$ 时能够看到真值（或候选）$t_{i+1}$ 的表征。第 $k$ 层 MTP（$k=1$）先将主模型输出 $\mathbf{h}_i^0$ 与下一词元嵌入 $\operatorname{Emb}(t_{i+1})$ 分别归一化后拼接，经线性投影 $M_1 \in \mathbb{R}^{7168 \times 14336}$ 降回 `7168` 维，再通过一个完整的单层 Transformer Block（MLA + DeepSeekMoE）和**与主干物理共享的 LM Head** 输出 $P_{i+2}^1$：

   $$
   \begin{aligned}
   \mathbf{h}_i^{\prime 1} &= M_1 \left[\operatorname{RMSNorm}(\mathbf{h}_i^0); \operatorname{RMSNorm}(\operatorname{Emb}(t_{i+1}))\right] \\
   \mathbf{h}_{1:T-1}^1 &= \operatorname{TRM}_1(\mathbf{h}_{1:T-1}^{\prime 1})
   \end{aligned}
   $$

2. **训练目标与调度**：交叉熵损失为

   $$
   \mathcal{L}_{\mathrm{MTP}} = \frac{\lambda}{D} \sum_{k=1}^D \mathcal{L}_{\mathrm{MTP}}^k
   $$

   其中前 `10T` tokens 设 $\lambda = 0.3$，后 `4.8T` tokens 降为 $\lambda = 0.1$（§4.2 L793）。
3. **收益与推理用法**：
   - **提升基座表征能力**：论文 §4.5.1 Table 4 在 15.7B 和 228.7B 模型上的消融实验表明，即便推理期直接丢弃 MTP 模块，训练期加入 MTP 仍使大模型的 HumanEval 从 `44.5` 跃升至 `53.7`，GSM8K 从 `72.3` 升至 `74.0`。
   - **投机采样加速（Speculative Decoding）**：若保留 MTP 模块用于推理验证，论文 §5.4.3 报告第二 token 接受率稳定在 **85%–90%**，**解码吞吐达到 1.8× TPS**。（注：开源 `official_model.py` 与 `hf_modeling_deepseek.py` 主干 `forward` 均未接通 MTP 分支）。

---

## 3. 参数量、显存与计算规模推导

以下所有参数量均通过修正后的 [`research/scripts/calc_params.py`](https://github.com/xzwsloser/llms/blob/main/research/scripts/calc_params.py) 基于官方 `config.json` 严格逐层累加核验。

![DeepSeek-V3 参数量分布与激活规模对比](/llms/diagrams/deepseek/deepseek-v3-params.svg)

*图 3：DeepSeek-V3 主体 671.03B 参数分布、按模块计数的 37.55B 激活参数构成及同代模型规模对比。计算依据：官方 `config.json`、`README_WEIGHTS.md` 与 `calc_params.py`（检索日期 `2026-12-03`）。*

### 3.1 逐模块精确参数推导与口径说明

**统计口径与假设**：线性层无偏置（`attention_bias=false`），`Gate` 包含 256 维路由校正偏置 `e_score_correction_bias`（`topk_method="noaux_tc"`），所有 SwiGLU FFN 包含 `gate_proj`、`up_proj`、`down_proj`（$3 \times H \times I$）。按**模块逻辑去重口径**，激活统计包含完整 Embedding 与 LM Head 矩阵；若仅计实际查表的单行 Embedding，激活参数需再减去约 `0.927B`。

1. **Embedding 与 LM Head**：
   - `tie_word_embeddings = false`，因此各占 $129{,}280 \times 7{,}168 = 926{,}679{,}040$（**0.927 B**），合计 **1.853 B**。
2. **单层 MLA Attention**：
   - Query 路径：$W^{DQ}$ ($7168 \times 1536 = 11.01\text{M}$) + `q_norm` ($1536$) + $W^{UQ, QR}$ ($1536 \times 128 \times 192 = 37.75\text{M}$) = `48.76 M`
   - KV 路径：$W^{DKV, KR}$ ($7168 \times 576 = 4.13\text{M}$) + `kv_norm` ($512$) + $W^{UK, UV}$ ($512 \times 128 \times 256 = 16.78\text{M}$) = `20.91 M`
   - 输出投影：$W^O$ ($16384 \times 7168 = 117.44\text{M}$)
   - 单层 MLA 合计 **`187,107,328`**（**0.187 B**），全模型 61 层合计 **`11,413,547,008`**（**11.414 B**）。
3. **Dense FFN（前 3 层）**：
   - 单层参数：$3 \times 7168 \times 18432 = 396{,}361{,}728$（**0.396 B**），3 层合计 **`1,189,085,184`**（**1.189 B**）。
4. **DeepSeekMoE（后 58 层）**：
   - 路由门控：`weight` ($256 \times 7168 = 1{,}835{,}008$) + `e_score_correction_bias` ($256$) = **`1,835,264`**
   - 单个专家（无论路由或共享）：$3 \times 7168 \times 2048 = 44{,}040{,}192$（**44.04 M**）
   - 单层 MoE 总参数：$1{,}835{,}264 + (256 + 1) \times 44{,}040{,}192 = \mathbf{11,320,164,608}$（**11.320 B**），58 层合计 **`656,569,547,264`**（**656.570 B**，占主体总参数 **97.85%**）。
   - 单层 MoE 激活参数：$1{,}835{,}264 + (8 + 1) \times 44{,}040{,}192 = \mathbf{398,196,992}$（**0.398 B**；其中 8 个路由专家 `352,321,536` 约 `0.352 B`，加上 Gate 共 `0.354 B`，共享专家 `44.04 M`），58 层合计 **`23,095,425,536`**（**23.095 B**）。
5. **Normalization、MTP 与官方发布权重口径对照**：
   - 主干 61 层 RMSNorm（每层 2 个 + 最终 1 个）：$123 \times 7168 = \mathbf{881,664}$。
   - **主体模型总参数**：$1.853\text{B} + 11.414\text{B} + 1.189\text{B} + 656.570\text{B} + 0.0009\text{B} = \mathbf{671,026,419,200}$（**671.03 B**）。
   - **激活参数三种官方/模块口径**：按模块计入完整 Embedding 与 LM Head 为 **`37,552,297,472`**（**37.55 B**）；减去整表 Embedding 查表后约 `36.63 B`；论文标称 **`37 B`**，官方权重说明 `README_WEIGHTS.md` 另报 **`36.7 B`**。
   - **MTP 与发布权重差异**：对照 HF `model.safetensors.index.json` 的 `model.layers.61.*` 张量键，MTP 层实际包含 `enorm.weight`、`hnorm.weight`（2 个输入侧 `RMSNorm`）、`eh_proj.weight`（$M_1$: `14336×7168`）、1 层 MLA + 1 层 MoE + 块内 Norm，以及输出侧 `shared_head.norm.weight`（`7168`），以上去重后独立参数合计 **`11,610,068,224`**（**11.61 B**），逻辑去重总计 **`682,636,487,424`**（**682.64 B**）；而在 HF 发布的 Safetensors 权重索引中，该层还另行存储了 `model.layers.61.embed_tokens.weight` 与 `model.layers.61.shared_head.head.weight` 两张词表映射矩阵，因此 HF 模型卡标称为 **685 B（671B 主模型 + 14B MTP）**。

---

## 4. 预训练

### 4.1 数据规模、清洗与配比边界

- **总规模与构造**（§4.1）：总计 **14.8 T** tokens（使用 128K Byte-level BPE 词表，实际 `vocab_size=129280`）。相比 DeepSeek-V2，语料显著提高了**数学与编程**样本占比，并扩大了中英文之外的多语言覆盖；同时去重流水线在降低冗余的同时保持了语料多样性。
- **精确数据配比披露状态**：**`未公开`**（arXiv:2412.19437 未披露各语料来源或语言的具体百分比，仅作定性趋势说明）。
- **Fill-in-Middle (FIM) 与样本边界处理**：以 **0.1** 的文档级应用率在预打包阶段采用 Prefix-Suffix-Middle (PSM) 格式构造 FIM 数据：
  `<|fim_begin|>` $f_{\text{pre}}$ `<|fim_hole|>` $f_{\text{suf}}$ `<|fim_end|>` $f_{\text{middle}}$ `<|eos_token|>`。
  预训练采用 Document Packing，但**未启用跨样本注意力掩码**；针对新分词器合并标点与换行符导致的 Token Boundary Bias，训练时随机拆分一定比例的合并 token。

### 4.2 多阶段超参数调度与长上下文扩展

| 训练阶段 | 序列长度 | Token 量 / 步数 | Learning Rate 调度 | Batch Size（独立跨阶段调度） | 关键配置备注 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Warmup & 稳定平台期 | 4K | Warmup 2,000 steps；平台至 10T tokens | $0 \rightarrow 2.2 \times 10^{-4}$（前 2,000 步线性），随后保持 $2.2 \times 10^{-4}$ | 前 `469B` tokens 由 `3072` 逐步升至 `15360`，之后全程保持 `15360` | AdamW ($\beta_1=0.9, \beta_2=0.95, \text{wd}=0.1$, clip=1.0)；$\gamma=0.001$，MTP $\lambda=0.3$ |
| 余弦衰减期 | 4K | 4.3T tokens | 余弦降至 $2.2 \times 10^{-5}$ | `15360` | $\gamma=0.001$，MTP $\lambda=0.1$ |
| 退火/稳定末期 | 4K | 最后 500B tokens | 前 333B 保持 $2.2\times 10^{-5}$，后 167B 降为 $7.3\times 10^{-6}$ | `15360` | **$\gamma = 0.0$**（停止偏置更新） |
| YaRN 扩展阶段 1 | **32K** | 1,000 steps | 固定 $7.3 \times 10^{-6}$ | `1920` | YaRN 仅作用于解耦位置分支 ($s=40, \alpha=1, \beta=32$) |
| YaRN 扩展阶段 2 | **128K** | 1,000 steps | 固定 $7.3 \times 10^{-6}$ | `480` | 保持每步 Token 吞吐平衡；论文 Fig. 8 报告 SFT 后在最长 128K 的 NIAH 测试中表现良好 |

*稳定性记录*：全过程 14.8T tokens 预训练**未发生任何不可恢复的 Loss Spike 或回滚**（§1 L201–202）。

---

## 5. 后训练

![DeepSeek-V3 后训练全流程](/llms/diagrams/deepseek/deepseek-v3-posttrain.svg)

*图 4：DeepSeek-V3 从内部 DeepSeek-R1 蒸馏推理模式、经领域专家 RL 与拒绝采样构造 1.5M SFT，最终通过混合奖励 GRPO 对齐的全流程。资料来源：arXiv:2412.19437 §5（检索日期 `2026-12-03`）。*

### 5.1 监督微调（SFT）与从 R1 蒸馏长思维链

1. **为什么不直接用 R1 输出训通用 V3？** 论文 §5.1 与 §5.4.1（Table 9 在 DeepSeek-V2.5 上的消融对照）指出，内部 DeepSeek-R1 生成的推理数据准确率高，但存在**过度思考、格式杂乱和输出过长**的问题（V2.5 引入 R1 蒸馏后 MATH-500 Pass@1 从 `74.6` 升至 `83.2`，但平均长度从 `769` 增至 `1510`）。
2. **领域专家 + 拒绝采样蒸馏流水线**：
   - 先针对数学、竞赛代码、逻辑推理训练领域专家模型，混合两种 SFT 样本：`<问题, 原回答>` 与 `<系统提示, 问题, R1 回答>`（系统提示引导反思与验证）。
   - 对专家模型施加高温采样 RL，使其在无显式系统提示下自发融合 R1 的自我验证与常规的简洁格式。
   - 再用专家模型进行**拒绝采样（Rejection Sampling）**筛选高质量推理数据，与 DeepSeek-V2.5 生成并经人工核验的非推理数据（写作、角色扮演、常规 QA）汇合成 **1.5M** 条 SFT 数据集。
3. **SFT 超参数**：基于 DeepSeek-V3-Base 训练 **2 个 Epoch**，余弦学习率 $5\times 10^{-6} \rightarrow 1\times 10^{-6}$，采用带 Sample Masking 的多样本打包策略，确保同序列内不同样本互不可见（§5.1 L1315–1318）。

### 5.2 混合奖励与 GRPO 强化学习

1. **Rule-Based RM + Model-Based RM + 自反馈对齐**：
   - **Rule-Based RM**（§5.2.1）：数学题验证指定框内答案、编程题通过编译器跑测试用例，防止奖励黑客。
   - **Model-Based RM 与自反馈**：§5.2.1 的奖励模型由 V3 SFT 检查点训练，偏好数据包含产生该奖励的思维链（CoT）；§5.4.2 进一步在开放通用场景引入 Constitutional AI 式自反馈，利用 DeepSeek-V3 多数投票结果作为奖励源（Table 8 显示 `DeepSeek-V3 (maj@6)` 在 RewardBench 均分达 **`89.6`**）。
2. **GRPO 目标函数**（§5.2.2 式 (26)–(28)）：
   对问题 $q\sim\mathcal{D}$，从固定旧策略 $\pi_{\mathrm{old}}(\cdot\mid q)$ 独立采样 $G$ 条回答 $o_{1:G}$。以下沿用论文的回答级记号（§5.2.2，式 (26)–(28)）：

   $$
   \begin{aligned}
   \mathcal{J}_{\mathrm{GRPO}}(\theta)
    &= \mathbb{E}_{q,\,o_{1:G}}\!\left[\frac{1}{G}\sum_{i=1}^G
          \bigl(U_i(\theta)-\beta\widehat D_i\bigr)\right],\\
   U_i(\theta)
    &= \min\!\left\{r_i(\theta)A_i,\,
       \operatorname{clip}\bigl(r_i(\theta),1-\epsilon,1+\epsilon\bigr)A_i\right\},\\
   r_i(\theta)
    &= \frac{\pi_\theta(o_i\mid q)}{\pi_{\mathrm{old}}(o_i\mid q)}.
   \end{aligned}
   $$

   令 $R_i$ 为回答奖励，$\mu_R,\sigma_R$ 为组内均值与标准差。当 $\sigma_R>0$ 时，组内优势和参考策略惩罚为：

   $$
   \begin{aligned}
   A_i &= \frac{R_i-\mu_R}{\sigma_R},\\
   z_i &= \frac{\pi_{\mathrm{ref}}(o_i\mid q)}{\pi_\theta(o_i\mid q)},\\
   \widehat D_i &= z_i-\log z_i-1.
   \end{aligned}
   $$

   $\widehat D_i$ 是逐样本非负的 K3 估计量。在当前策略上采样且两策略具有共同支持时，期望等于相应的反向 KL。上式的数据来自旧策略，二者的采样口径应分别理解。依据 [DeepSeek-V3 §5.2.2](https://arxiv.org/html/2412.19437v2#S5.SS2)（检索日期 2026-12-04）。

---

## 6. AI Infra 与系统优化

### 6.1 DualPipe 双向流水线与跨节点 All-to-All 通信重叠

![DualPipe 双向流水线调度与计算-通信重叠机制](/llms/diagrams/deepseek/dualpipe-schedule.svg)

*图 5：DualPipe 成对前反向 Chunk 重叠示意，以及以通用流水线阶段数 $PP$ 为变量的 Table 2 符号对比（DeepSeek-V3 实际训练配置为 `16-way PP`）。资料来源：arXiv:2412.19437 §3.2.1–3.2.2（Fig. 4–5 & Table 2）（检索日期 `2026-12-03`）。*

1. **优化前瓶颈**：训练集群由 **2048 张 H800** 组成（256 节点 × 8 卡，节点内 NVLink 160 GB/s、节点间 IB 50 GB/s），采用 **PP16 × EP64（跨 8 节点）× ZeRO-1 DP**，且**不使用 Tensor Parallelism（TP=1）**。在跨 8 节点的细粒度 MoE 训练中，All-to-All 通信与计算耗时比接近 **1:1**。
2. **DualPipe 核心思想**：
   - 将流水线微批次从两端对称同时喂入；
   - 把每个 Chunk 细分为 `Attention → All2All Dispatch → MLP → All2All Combine`（加上 PP P2P 通信），并将反向传播借鉴 ZeroBubble 拆分为 **激活梯度 `B_input`** 与 **权重梯度 `B_weight`**（后者不阻塞前序阶段反传）；
   - 在 Fig. 4 所示的成对前反向 Chunk 调度下，重新排列各子阶段使一方计算与另一方的 All-to-All / PP 通信相互重叠；Table 2 给出符号对比：空泡时间从 1F1B 的 $(PP-1)(F+B)$ 降至 **$(\frac{PP}{2}-1)(F\&B + B - 3W)$**，峰值激活仅比 1F1B 多 $\frac{1}{PP}$（PP16 下多约 6.25%），代价是保存 $2\times$ 参数副本（在 EP64 分摊下显存可控）。
   - **MTP 物理共享红利**：双向流水线将最浅层与最深层置于同一 PP rank，使主干与 MTP 的 Embedding 和 LM Head 得以物理共享参数与梯度（§3.2.3 L582–585）。
3. **20 SM Warp Specialization 跨节点通信内核**（§3.2.2）：
   - 利用 NVLink（160 GB/s）与 IB（50 GB/s）约 **3.2×** 的带宽比，限制每 token 最多发往 4 个节点：同一节点内多个目标专家的数据先合并为单次 IB 传输发往目标节点同卡号 GPU，再经 NVLink 立即转发；
   - 通过 **Warp Specialization** 在 H800 的 132 个 SM 中划出 **20 个 SM（10 条通信通道）** 动态分配 Warp 执行 IB 发送、IB→NVLink 转发与 NVLink 接收（Combine 则反向累加），并利用定制 PTX 与调优分块大小减少 L2 Cache 污染，余下 112 个 SM 可用于计算。

### 6.2 细粒度 FP8 混合精度训练框架与内核实现

针对 Hopper H800 Tensor Core 在 FP8 GEMM 中**内部累加器仅保留约 14 位尾数精度**（在 $K=4096$ 随机矩阵初步测试中最大相对误差接近 `2%`）以及激活/梯度离群值问题，DeepSeek-V3 设计了一套全链路 FP8 方案（§3.3 & `official_kernel.py`）：

1. **FP8 GEMM 均用 E4M3 与细粒度在线分组缩放**：对于进入 FP8 GEMM（Fprop、Dgrad、Wgrad）的张量，放弃传统 E4M3/E5M2 混合而全部使用 **E4M3**；激活按 **`1 × 128` Tile**（每 token 每 128 通道）在线计算缩放因子，权重按 **`128 × 128` Block** 分块。
2. **CUDA Core 定期高精度晋升累加**：在 Tensor Core 每完成 $N_C = 128$ 个内积元素（4 条 WGMMA 指令）后，将部分和拷贝至 CUDA Core 的 FP32 寄存器乘以对应分组缩放因子并做完整 FP32 累加；双 Warpgroup 交替执行 MMA 与晋升累加（§3.3.2 论文披露）。在开源推理内核 `official_kernel.py`（L113–172）中，Triton 层面的对应实现为 `BLOCK_SIZE_K = 128`，并在循环内通过 `accumulator += tl.dot(a, b) * a_s[:, None] * b_s[None, :]` 于 `tl.float32` 累加器完成外层反量化累加。
3. **精度敏感算子保留与低精度通信/存储**：
   - Embedding、LM Head、MoE Gate、RMSNorm、Attention 算子保持 BF16/FP32；主权重与梯度累积保留 FP32，AdamW 一二阶矩降为 BF16。
   - **重要边界**：论文 §3.3.3 提到训练框架为 Attention 后 Linear 输入（反向需由 `1×128` 重排为 `128×1`）使用了定制 **`E5M6`** 激活缓存格式及 2 的整数幂缩放因子，MoE Dispatch 采用带 2 的整数幂 scale 的 FP8 而 Combine 保持 BF16；而在开源推理代码 `official_kernel.py`（L29–35, L53–54）中，`act_quant` 固定输出 `torch.float8_e4m3fn` 且以 `float32` 存储 scale，并提供 `scale_fmt="ue8m0"` 作为将 scale 向上取整至 2 的整数幂的可选参数（同时 `ColumnParallelLinear` / `RowParallelLinear` 未向 `linear()` 透传 `scale_fmt`）。
   - 相比 BF16 基线，16B 与 230B 规模消融的相对 Loss 误差始终 **$< 0.25\%$**（Appendix B.1）。

### 6.3 训练成本与 Prefill / Decode 分离部署

| 阶段 / 场景 | 资源规模与并行切分 | 核心工程策略 | 来源依据 |
| :--- | :--- | :--- | :--- |
| **正式训练总成本** | 2048 H800 · 合计 **2.788M GPU·h** | 预训练 2.664M h (180K h / 1T tokens) + 上下文扩展 119K h + 后训练 5K h（按每 GPU 小时 2 USD 计约 557.6 万 USD） | §1 Table 1 |
| **线上 Prefill** | 最小 4 节点 32 卡：**TP4+SP+DP8 / EP32** | 每卡 8 原专家 + 1 热冗余专家（共 32 冗余）；双微批交替重叠计算与 All-to-All/TP 通信 | §3.4.1 |
| **线上 Decode** | 最小 40 节点 320 卡：**TP4+SP+DP80 / EP320** | 每卡仅存 1 专家（256 卡路由 + 64 卡共享/冗余）；共享专家视为必选路由（Top-9）；IBGDA 点对点低延迟通信 | §3.4.2 |
