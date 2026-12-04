---
title: "DeepSeek-V4.1-Flash 技术深度解析"
description: "KV 缓存压缩极限突破（890 B/tok，V1 的 1/437）：CED 20+20 因果编解码、CSA2 三模态共享与层次化索引、FP4 Main KV、Engram 196B、DSpark 与连续推理强度"
sidebar:
  order: 6
---

> **资料检索日期**：`2026-12-03`  
> **研究与核验状态**：已对照 `DeepSeek_V41_Tech_Report.pdf` 官方技术报告、`config.json` 与 `README.md` 完成逐项核验。

## 官方资料与源码索引

| 资料类型 | 说明 | 链接 |
| :--- | :--- | :--- |
| 官方技术报告 | *DeepSeek-V4.1-Flash: Pushing the Limits of KV Cache Compression* (`DeepSeek_V41_Tech_Report.pdf`, 2026-09) | [HF: Tech Report PDF](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf) |
| 官方模型权重与仓库 | `deepseek-ai/DeepSeek-V4.1-Flash` | [HF: DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) |
| 官方配置文件 | `config.json`（含 CED、CSA2、Engram、DSpark 与 DeepSeek-ViT 全配置） | [HF: config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/config.json) |
| Prompt 协议工具链 | `deepseek-ai/deepseek-recipe` (Rust + Python 绑定) | [GitHub: deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe) |

---

## 1. 模型概览

DeepSeek-V4.1-Flash 针对智能体时代“超长输入、重 Prefill 与海量 KV 内存/SSD I/O 瓶颈”进行了系统级重构：在仅用 `1/3` 骨干参数和 `1/4` 激活参数的条件下，Base 模型能力即追平 `1.6T DeepSeek-V4-Pro-Base`（部分科学编码评测反超 `5%–10%`），同时将运行时 HBM **全局 KV Cache 压至 `890 Bytes/token`**（V4-Flash 的 **1/4**，DeepSeek-LLM/V1 的 **1/437**），并把持久化 SSD 缓存压至 V4-Flash 的 **1/8**（Abstract, §1）。

| 参数项 | 数值 / 配置 | 来源依据 |
| :--- | :--- | :--- |
| 发布时间 | 2026 年 9 月 | Tech Report §5.1.4 |
| 模型类型 | 原生多模态 Causal Encoder-Decoder (CED) MoE + Engram + DSpark | §2.1, `config.json` |
| 骨干参数量 / Engram 参数 | **552 B** 骨干 + **196 B** Engram 条件记忆（精确表项乘积 `196.61B`） | Abstract, §2.4.2 |
| 激活参数量 | **Prefill 8 B / Decode 16 B**（仅跑 20 层编码器 vs 全 40 层） | §2.1–2.2 |
| 骨干层数 (`num_hidden_layers`) | `40`（L0–19 Causal Encoder；L20–39 Decoder） | `config.json`, §4.2.1 |
| Hidden Size / Heads | `d = 5120`，`64` Query Heads (`head_dim=512`, `q_lora=1280`, `o_groups=8 × 1024`) | `config.json` |
| 全局 KV 来源层 (`kv_source_layer_ids`) | `[2, 8, 14, 20]`（4 层生成供 40 层跨层复用） | `config.json` L106–111 |
| 压缩率 (`compress_ratios`) | L0–1 纯 SWA；L2–19 编码器 CSA2 `m=2`；L20–39 解码器 `m=1` | `config.json` L60–104 |
| 分层稀疏索引 (`index_source_layer_ids`) | `H^I=32, d^I=128, topk=512`；L20 建 `2048×8 = 16,384` 候选池 | `config.json` L112–127 |
| Experts（全层 MoE） | `384` 路由 + `1` 共享，top-6，`moe_inter = 2304`，SwiGLU 限幅 `10.0` | `config.json` L52–59 |
| 残差与投机解码 | **Single-Pass mHC** (`hc_mult=4`) + **DSpark**（3 层 `L37–39`, `block=5`） | §2.4.1, §2.4.3 |
| 视觉编码器 (`DeepSeek-ViT`) | 32 层 ViT, `d=1024`, 16 heads, `patch=14` + `3×3` Pixel-Unshuffle | §2.1.1, `config.json` |
| 预训练规模与优化器 | **45 T** 多模态语料（7:1 文本:图文），**从零 64K 稀疏训至 34T 扩 1M** | §4.1–4.2 |
| 推理强度调节 | `reasoning_effort` $b \in \{1, \dots, 100\}$（API: `low=50 / high=75 / max=100`） | §5.1.4 Table 2 |

---

## 2. 模型架构

![DeepSeek-V4.1-Flash CED 与 CSA2 架构总览](/llms/diagrams/deepseek/deepseek-v4-1-ced.svg)

*图 1：DeepSeek-V4.1-Flash 端到端架构：DeepSeek-ViT、L1/L14 Engram、20+20 CED、CSA2 三模态共享与层次化索引器、FP4 Main KV 及 DSpark 投机解码。资料来源：Tech Report §2–§3、`config.json`（检索日期 `2026-12-03`）。 [官方报告原图 3（整体架构）及图 4–5（CSA2 与索引器）](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf)。*

### 2.1 Causal Encoder-Decoder (CED)：Prefill 计算减半（§2.2）

针对长上下文 Agent 工具调用频发导致 Prefill 占比飙升的问题，V4.1-Flash 借鉴 YoCo 将 40 层骨干划分为 **20 层 Causal Encoder（L0–19）+ 20 层 Decoder（L20–39）**：
- **全局注意力直接投影**：用从零编号的层索引 $l$ 和输出状态 $H^{\mathrm{enc}}$ 改写报告 §2.2 式 (1)。Decoder 的全局 KV 候选 $C_l$ 和压缩权重 $Z_l$ 均由 Encoder 末层的输出投影。CSA2 的实际配置只在 L20 构造全局主 KV，由后续 Decoder 层共享（§2.3.1）：

  $$
  \begin{aligned}
  C_l &= H^{\mathrm{enc}} W_l^{\mathrm{KV}},\\
  Z_l &= H^{\mathrm{enc}} W_l^Z,\qquad l\in\{20,\ldots,39\}.
  \end{aligned}
  $$

- **Prefill 跳过 Decoder 主体**：面对未命中前缀的 $N$ 个新 Token，Prefill 仅需前向执行 **前 20 层 Encoder**（仅 **8 B** 激活参数！），在报告的层与 token 计数口径下，原本为 $NL$，启用 bounded replay 后约为 $NL/2+n_{\mathrm{win}}L/2$，其中 $L=40$ 是总层数。$N\gg n_{\mathrm{win}}$ 时约减半。仅每层各自的 SWA 局部状态需用 **Decoder SWA Bounded Replay** 补算最后 $n_{\text{win}} = 128$ 个 token，使得全 40 层均保留深层局部建模能力。

### 2.2 CSA2：压缩维度 × 跨层复用 × 层次化索引（§2.3）

1. **简化压缩与去重叠**：完全放弃 V4 中的 HCA 重压缩，全网使用纯 CSA2（Encoder $m=2$，Decoder 不压缩 $m=1$）。与 V4 不同，CSA2 **移除 $2m$ 相邻块重叠压缩与块内绝对位置偏置**，且 Indexer Key $K^I$ **直接由 Main KV 投影得到**，大幅简并计算路径。
2. **三种静态层模式（Figure 4）**：每层仅保留各自 Main $Q$ 与局部 SWA KV；全局 Main KV 与稀疏索引分配给三种角色：
   - **Full Mode**（Encoder `L2, L8, L14`；Decoder `L20`）：完整生成本层 Main KV、投影 Indexer $K^I$ 并运行索引器选 Top-512；
   - **Reindex Mode**（Decoder `L24, L28, L32, L36`）：**复用 `L20` 的 Main KV 与 $K^I$**，仅计算本层 Indexer $Q^I$ 重新打分挑选不同的 Top-512；
   - **Reuse Mode**（Encoder 每组后 5 层共 15 层；Decoder 每组后 3 层共 15 层）：完全复用前序的 Main KV **与** Top-512 索引，省掉全部 KV 生成与索引运算——占全网 75% 的 Reuse 层在推理期**仅需 15 个 Prefill Kernel / 11 个 Decode Kernel**（§3.2）！
3. **Hierarchical Sparse Indexer（层次化稀疏索引器 §2.3.2）**：仅用于 Decoder（Post-training 期间同步感知引入）。由 `L20`（唯一扫全上下文的 Decoder Full 层）对全部位置按块（8 位置/块）取最大索引分，选出 `2,048` 个高分块构建最多 **`16,384` 个位置共享候选池**。后续 `L24/28/32/36` 的 Reindex 层只在该固定 `16,384` 候选池内打分选 Top-512，**彻底将深层索引复杂度从按有效上下文长度 $T$ 扫描的 $\mathcal{O}(T)$，变成对固定容量候选池打分**。

### 2.3 FP4 Main KV Cache、Single-Pass mHC、Engram 与 DSpark（§2.4）

1. **FP4 Main KV Cache（§2.4.4）**：全局 KV 只存 `[2, 8, 14, 20]` 共 4 层（其中 L2/8/14 经 $m=2$ 序列减半，等价有效存储 **2.5 层单倍序列长度**的 512 维向量！）。在后训练引入 **Post-RoPE QAT**：主干 KV（含非 RoPE 与 RoPE 64 维）统一量化为 **E2M1（每 16 通道配 1 个 E4M3 scale）**，并因 RMSNorm（最大权重 ~1）把 512 维特征 L2 范数界定在 $\sqrt{512} \approx 22.6$（远低于 $448 \times 6 = 2688$）而安全**省去 NVFP4 的二级全局 Scale**；解码时在注意力前反量化以兼容多硬件平台；SWA KV 因敏感仍维持 FP8。由此 HBM 全局 KV 压缩至 **`890 Bytes/token`**。
2. **Single-Pass mHC &amp; Mega-mHC Kernel（§2.4.1）**：V4 的三步核顺序执行导致 $(4n+4)d$ 激活访存（两倍于理论下限 $(2n+2)d$）。V4.1 将输入混合系数向后移位一层的产物 $A_{l-1}$：

   $$
   \begin{aligned}
   X_{l+1} &= B_l X_l+C_l\mathcal{F}_l(A_{l-1}X_l),\\
   (A_l,B_l,C_l)&=\mathcal{H}(X_l).
   \end{aligned}
   $$

   打破行内规约依赖后，单核 **Mega-mHC** 仅读写 $X_l$ 一遍即完成残差更新、上轮混合、pre-norm、FP8 转换与下轮系数计算，完美打平 **`(2n+2)d`** 理论极限（访存减半）。
3. **Engram 196B 条件记忆（§2.4.2）**：均匀布置在 `L1` 与 `L14` 两层，涵盖 $\{2,3,4\}$-gram 共 8 个哈希头（压缩词表 `99,092`，单头维 `256`，素数级 ~`16M` 槽位/头），移除 V4 遗留短因果卷积以简化推理栈，采用 FP8 存储与 Sinkhorn 均衡优化。由于地址完全由输入 token ID 确定性哈希生成，推理时可通过 **Host DRAM RDMA 后台提前预取**完全掩盖通信。
4. **DSpark 投机解码（§2.4.3）**：摒弃预训练期 MTP，改为**预训练结束后冻结骨干单独训练 3 层 MoE Drafter**（128 专家 top-3，对接骨干 `[37, 38, 39]` 层）。单次前向并行吐出 `5` 个草拟位置基础 logits，配合 `rank=256` Markov 头捕获草稿间转移依赖与 Confidence 头预估条件接受率，调度器结合吞吐曲线动态选择每次最优验证长度；后训练阶段随骨干同步更新而不向骨干回传梯度。
5. **原生多模态 `DeepSeek-ViT`（§2.1.1）**：32 层 ViT（`d=1024`, 16 头），**以线性投影替代 Patch 卷积以兼容 Muon**，采用 2D-RoPE 与 `3×3` Pixel-Unshuffle（Token 缩减 $9\times$，最高原生支持约 `1344×1344`），并为图像与文本 token 在 MoE 中维护**独立的 Aux-Loss-Free 负载均衡偏置**（防止模态专家抢占）。

---

## 3. 参数量与模型规模

基于 `config.json` 的精确模块化核算结果如下：

| 组件 | 配置细节 | 精确参数量 | 说明 |
| :--- | :--- | :---: | :--- |
| Embedding + LM Head | `129,280 × 5,120 × 2` | **`1.324 B`** | `vocab_size = 129,280` |
| MoE FFN 全部 (40L) | `40 × ((384+1) × 3×5120×2304 + 5120×384)` | **`545.08 B`** | 全层均使用 SwiGLU MoE（无 Dense FFN） |
| Attention + ViT + mHC + DSpark | CSA2(40L) + ViT(`~411M`) + 4×mHC + DSpark(3L) | **~`5.6 B`** | — |
| **骨干总参数（含多模态与 DSpark）** | **官方口径** | **552 B** | 不含 Engram 查表参数 |
| **Engram 查表权重（L1 + L14）** | `(384,006,168 + 384,016,682) × 256` + 投影 | **`196.61 B`** | 官方标称 **196 B**，FP8 存可放 Host 内存 |
| **Prefill 激活参数（跑前 20L）** | `20L MoE (4.99B)` + Embed/Head + 20L Attn/mHC | **8 B** | 仅算 20 层，大幅降低 Prefill FLOPs |
| **Decode 激活参数（跑全 40L）** | `40L MoE (9.99B)` + Embed/Head + 40L Attn/mHC | **16 B** | 仅 V4-Pro (49B) 的 `1/3` |

---

## 4. 预训练与三维优化器矩阵（§2.5 &amp; §4）

- **45T 原生多模态语料（§4.1）**：全面过滤低信息量合成与机翻“隐式重复”数据，新增大量最新开源仓库代码与图-码/GUI Agent 轨迹；多模态包含纯文、原生清洗图文对与 SmolVLM 筛选的网页/PDF 交错文档；重叠样本以图文版本替换纯文，最终构成 **`7:1` 文本:多模态 Token 配比**，Best-fit 装箱填充率 $\le 10^{-4}$。
- **直接稀疏预训练（§4.2.2）**：不同于 V4 需要 Dense Warmup，V4.1-Flash **从零开始即在 64K 长度启用稀疏注意力（无稠密热身）**，全局 Batch 固定为 **`100.6M` tokens**，前 2K 步升温至 `2.6e-4` 恒定维持到 `28T`，`28T→40T` 余弦退火至 `2.6e-5` 保持到 `45T`；在 **`34T` tokens** 时将上下文一举扩展至 **1M**。期间 ViT 在主体预训练冻结至退火期才解冻联合微调。
- **三维优化器分工（§2.5 Algorithm 1）**：
  1. **Head-wise Muon**（Q/K 权重）+ **标准 Muon**（其余骨干线性层与投影矩阵）：针对 Attention 不同头异质性，将 Query/Key 矩阵按头切分分别做正交化预条件，超越全局统一 Muon；
  2. **Sinkhorn-Balanced Momentum Update**（Engram 表、Embedding、LM Head）：以 `K=11` 步交替行列 $\ell_2$ 归一化取代 Newton-Schulz（对范数过小行设 $\rho_i \le 10^{-3}\bar{\rho}$ 置零掩码，无 Weight Decay，Engram 学习率放大 `5×`），无需 Adam 二阶矩即可在海量稀疏表上稳定收敛并巨幅省显存；
  3. **AdamW**：仅用于 RMSNorm 权重与标量偏置/缩放因子（$\varepsilon = 10^{-20}$）。

---

## 5. 后训练：纯数据与环境驱动缩放 + 连续推理可控性（§5）

DeepSeek-V4.1-Flash 在后训练刻意**冻结核心优化配方（SFT → Async RL → Multi-Teacher OPD）**，验证出**自动任务/环境合成规模的边际收益远高于继续微调 RL 损失公式**（§5.1）：

1. **三元组自举任务合成与多智能体流水线（§5.1.1）**：构建 `(Problem, Environment, Verification)` 三元组并用“难度 + 正确性”双重奖励训练模型自行造题与修复环境。Coding Agent 流水线由筛选、容器搭建（F2P/P2F 检查）、多模型试解、质量反作弊审查、自动修复多个专职 Agent 协同运转。
2. **多脚手架异步扩展与 Checkpoint Merging（§5.1.2）**：将沙盒与统一轨迹控制层部署在非抢占 **DSec 平台**（支撑单物理机 `Sub-NUMA` 隔离并发超 **`2,500` 个容器**，全局百万级沙盒；含 `SCHED_IDLE` 与 AppArmor/eBPF 防作弊越狱机制），先后在 Claude Code、OpenCode、Pi、DSH 等异构 Scaffold 上扩展 RL 并周期性对不同路径 Checkpoint 做**模型合并（Model Merging）重初始化**以突破单次 RL 天花板。
3. **连续可控推理强度 `reasoning_effort`（§5.1.4）**：在系统提示注入 `Reasoning Effort: {b} (range 1–100)`，同一 `(prompt, b)` 组内独立计算相对优势以防不同档位互相挤压，并将长度惩罚设为随 $b$ **指数衰减**：

   $$
   \begin{aligned}
   r^{\mathrm{len}}(\ell,b)
    &=-\min\!\left\{C_{\max},\,k(b)\frac{\ell}{L_{\mathrm{norm}}}\right\},\\
   k(b)&=k_0\exp\!\left(-\frac{b-b_{\min}}{\tau}\right).
   \end{aligned}
   $$

   其中 $\ell$ 为推理 token 数，$L_{\mathrm{norm}}$ 为参考长度，$C_{\max}$ 为扣分上限，$k_0$ 为最低强度 $b_{\min}$ 时的系数，$\tau$ 为衰减尺度。依据 [官方技术报告附录 C，式 (11)–(12)](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf)（检索日期 2026-12-04）。2026-09 API 预设 `low=50, high=75, max=100`（评测发现 `b∈[60,80]` 即能以不到一半 token 换取接近满分收益，§5.3.2）。

---

## 6. AI Infra 与持久 KV 革命（§3 &amp; §5.2）

- **SWA Bounded Replay 与 1/8 持久化缓存（§3.2.1–§3.2.2）**：在 V4 部署中未压缩的 SWA KV 曾吞噬近半数 SSD 持久缓存。V4.1 **彻底从 SSD 移除 SWA KV**（SSD 仅保全局 FP4 KV 驻留 $\ge 72\text{h}$），改为将短寿 Encoder SWA KV 放进每机 **`10%` Host DRAM 池**（分钟级 TTL 快速周转）；偶发 SWA 缺失时不跑昂贵的 $L \times n_{\text{win}}$ 全量重演，而是仅用**最后 $n_{\text{win}} = 128$ 个 token** 执行近似 **Encoder/Decoder SWA Bounded Replay**（并在后训练同步模拟该近似以消除精度滑落），成功把持久存储与重算代价双双压缩至极低水平。
- **EPD 分离部署与异步断点续采（§3.2 &amp; §5.2）**：推理集群实现 **Encoder–Prefill–Decode 三段物理分离部署**；训练采用同机时分复用 + **Sample-level 并发派发 + Token 级瞬时中断持久化 KV 与拼接专家路由重放（Concatenated Routing-Replay）** + 过期样本掩码 + 全词表 **40+ 异构教师异步 OPD**，把百万上下文多模态与长程 Agentic RL 推向极致吞吐与稳定。
