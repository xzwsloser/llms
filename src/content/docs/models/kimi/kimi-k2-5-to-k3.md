---
title: "Kimi K2.5 至 Kimi K3 / K3.1-Pro：多模态 Agent Swarm、AttnRes、Stable LatentMoE 与 2.8T 开源演进"
description: "全面剖析月之暗面 Kimi K2.5/2.6/2.7-Code 多模态 Agent Swarm 系列，以及世界首个 3T 级开源模型 Kimi K3 (arXiv:2607.24653) 与 K3.1-Pro 的 3:1 KDA+Gated MLA/DSA、Block AttnRes、Normalized LatentMoE、SiTU-GLU 与 Quantile Balancing。"
sidebar:
  order: 4
---

> **资料检索日期**：`2026-12-03`  
> **官方定位与代码区分**：本报告严格依据 `Kimi K2.5` (`arXiv:2602.02276`) 与 `Kimi K3` (`arXiv:2607.24653v2`) 官方技术报告，以及 Hugging Face 官方仓库 [`moonshotai/Kimi-K2.5`](https://huggingface.co/moonshotai/Kimi-K2.5)、`Kimi-K2.6`、`Kimi-K2.7-Code`、`Kimi-K3` 与 **`Kimi-K3.1-Pro` (`2026-11-25`)** 的 `config.json` 与 Model Card 编写；部分未在论文披露的完整预训练 Token 总量标注为 `未公开`。

![Kimi Linear (KDA + 3:1 NoPE MLA) 与 Kimi K3 (AttnRes + Stable LatentMoE) 架构图](/llms/diagrams/kimi/kimi-linear-kda.svg)

图 1。图中 K3 部分展示 AttnRes 与 Stable LatentMoE，Kimi Linear 用作机制对照。来源为 Kimi Linear §4、Kimi K3 §2 与公开配置。（资料检索日期 2026-12-03）。

---

## 1. 系列概览：从 1T K2 多模态演进到 2.8T 三维缩放新底座

2026 年，月之暗面沿两条清晰轨道同步高速迭代：
1. **1T K2 底座多模态与 Agent Swarm 演化（2026.01 – 2026.06）**：
   - **`Kimi K2.5`（2026-01, `arXiv:2602.02276`）**：在 `Kimi-K2-Base` 基础上引入 `~400M MoonViT`（3D 时空因子化编码器），经过 **`~15T` 图文混合 Token 持续预训练** 实现原生多模态与视码合一（UI/视频转代码），并首次推出 **Agent Swarm**（动态编排多领域子智能体并行协同）；
   - **`Kimi K2.6`（2026-05）**：同 `1T / 32B` 基座（`KimiK25ForConditionalGeneration`），将 Swarm 能力推向 **多达 `300` 个并行子代理、`4,000` 协调执行步** 的长程全栈工程，配以原生 `INT4 QAT` 权重；
   - **`Kimi K2.7 Code`（2026-06）**：针对软件工程在 `K2.6` 上专项强化长程代码闭环能力，**相较 `K2.6` 减少约 `30%` 思考 Token 消耗**（`Kimi Code Bench v2`: `50.9 → 62.0`）。
2. **2.8T Kimi K3 与 K3.1-Pro 架构全面跃迁（2026.07 – 2026.11）**：
   - **`Kimi K3`（2026-07, `arXiv:2607.24653`）**：世界首个开源 3T 级模型（**`2.78T–2.8T` 总参 / `104.2B` 激活**，原生 `1M` 上下文），围绕“序列、深度、宽度”三大信息流维度分别部署 **KDA + NoPE Gated MLA (`3:1`)**、**Block AttnRes** 与 **Stable LatentMoE (`896E/16A`, SiTU-GLU, Quantile Balancing)**，结合从零训练的 **`MoonViT-V2` (401M)** 与 **Per-Head Muon**，取得相对 K2 **`~2.5×` 综合缩放效率**；
   - **`Kimi K3.1 Pro`（2026-11-25, HF `kimi_k31`）**：沿用 K3 2.8T 底座并将 **24 层全注意力 Gated MLA 替换为 `Gated DSA` (`index_topk=2048, index_num_heads=32, index_head_dim=128, index_rope_dim=0`)**，并在数百个领域完成联合大规模 RL（`Terminal-Bench 4.0: 65.7`、`SWE Marathon v1.1: 51.7`、`DeepSWE v1.1: 75.5`）。

### 1.1 关键规格精确对照表

| 核心规格 | Kimi K2.5 / 2.6 / 2.7-Code | Kimi K3 (`arXiv:2607.24653`) | Kimi K3.1 Pro (`2026-11-25`) |
| :--- | :--- | :--- | :--- |
| **Arch 类名** | `KimiK25ForConditionalGeneration` | `KimiK3ForConditionalGeneration` | `KimiK31ForConditionalGeneration` |
| **总参数 / 激活参数** | `~1T` / `32B` Active | **`2.78T` (`2.8T`) / `104.2B` (`104B`)** | **`2.8T` / `104B` Active** |
| **层数 $L$ (Dense + MoE)** | `61` (`1 + 60`) | **`93` (`1 + 92`)** | **`93` (`1 + 92`)** |
| **Hidden Size / 词表** | `7,168` / `163,840` | `7,168` / `163,840` (`160K`) | `7,168` / `163,840` (`160K`) |
| **注意力层混布** | 全 `61L` MLA (`64H`) | **`69` KDA + `24` Gated MLA (NoPE)** | **`69` KDA + `24` Gated DSA (NoPE)** |
| **MLA / KDA Heads** | `64` Heads | **`96` Heads** (KDA: `gate_lower_bound=-5.0`, 全秩输出门) | 同 K3 + DSA Index (`32H×128d`, `Top-2048`) |
| **深度残差机制** | 标准 Pre-Norm 残差 | **Block AttnRes (`block_size=12`)** | **Block AttnRes (`block_size=12`)** |
| **MoE 结构设计** | `384E + 1S`, `Top-8` ($d_m=2048$) | **Stable LatentMoE (`896E + 2S`, `Top-16`, $l=3584, d_m=3072$)** | 同 K3 |
| **激活函数 / 均衡器** | `SwiGLU` / Loss-Free 符号更新 | **`SiTU-GLU` ($\beta_1=4, \beta_2=25$)** + **Quantile Balancing** | 同 K3 |
| **视觉编码器** | `MoonViT` (`400M`, SigLIP 初始化) | **`MoonViT-V2` (`401M`, 27L, 从零联合训练)** | **`MoonViT-V2` (`401M`)** |
| **Context / 量化精度** | `262,144` (`256K`) / INT4 QAT(2.6+) | **`1,048,576` (`1M`)** / **MXFP4 权重 + MXFP8 激活 QAT** | **`1,048,576` (`1M`)** / MXFP4+MXFP8 QAT |
| **KV Cache (BF16)** | `68.62 KiB / tok` | **`24.00 KiB / tok`** (24×512×2B, NoPE) + **`207 MiB / seq`** KDA | 同 K3（加 DSA 稀疏检索计算降维） |

---

## 2. Kimi K3 三维核心架构突破详解（`arXiv:2607.24653 §2`）

### 2.1 序列维：下界衰减 KDA + 满秩门控 MLA / DSA（§2.1）

相比 `Kimi Linear`，`Kimi K3` 针对混合注意力实施了三项工程与表达升级：
1. **下界对数衰减门（`gate_lower_bound=-5.0`, Eq. 5）**：`Kimi Linear` 采用无界负 Softplus ($g = -e^A\operatorname{Softplus}(z)$)，小概率极端衰减会导致块内除法溢出 BF16 动态范围，迫使对角块回退至逐对定位计算。K3 改为缩放 Sigmoid：

$$
\bm{g}_t^h = g_{\min}\operatorname{Sigmoid}\!\left(e^{A_h}\bm{z}_t^h\right) \in (-5, 0)^{d_k}, \qquad \bm{\alpha}_t^h = \exp(\bm{g}_t^h) \in \left(e^{-5}, 1\right)^{d_k}
$$

由于连续 16-token 瓷砖上的累积对数衰减严格落在 $(-80, 0)$，倒数放缩不超过 $e^{80}$，**所有对角与非对角因果块均可统一由纯半精度 Tensor Core 高速矩阵乘完成**；
2. **双路升级全秩数据门控（Eq. 6–7）**：不仅将 KDA 输出门从低秩升至满秩投影 (`use_full_rank_gate=true`)，还给全部 24 层 **NoPE MLA**（K3）乃至 **`K3.1-Pro` 的 24 层 Gated DSA** 加上了输入依赖的满秩 Sigmoid 输出门（`mla_use_output_gate=true`）；
3. **训练精度工程**：为避免 FlashAttention 低精度累加的偏置舍入误差，K3 在训练内核中全程以 `FP32` 维持 Attention 输出瓦片，并将其在共享内存中与 KV 缓存舞台区（而非 Q 瓦片）重叠调度，腾出深度异步流水线空间。

### 2.2 深度维：Block Attention Residuals (AttnRes, `arXiv:2603.15031`, §2.2)

传统 Transformer 在深度方向使用均等单位权重累加（$\mathbf{h}_l = \mathbf{h}_1 + \sum_{i<l} f_i(\mathbf{h}_i)$），导致深层隐状态范数失控并逐渐稀释早期特征（"PreNorm Dilution"）。K3 引入 **AttnRes**，令每层拥有一个可学习的伪查询向量 $\mathbf{q}_l = \mathbf{w}_l \in \mathbb{R}^d$，对过往输出做 Softmax 注意力检索。为消除 $O(Ld)$ 显存及跨流水线通信，实际部署 **Block AttnRes**（`attn_res_block_size = 12`，93 层切分为 8 块 + Embedding $\mathbf{b}_0$）：

$$
\mathbf{b}_n = \sum_{j\in\mathcal{B}_n} f_j(\mathbf{h}_j), \qquad \alpha_{i\to l} = \frac{\exp(\mathbf{w}_l^\top \operatorname{RMSNorm}(\mathbf{k}_i))}{\sum_j \exp(\mathbf{w}_l^\top \operatorname{RMSNorm}(\mathbf{k}_j))}, \qquad \mathbf{h}_l = \sum_i \alpha_{i\to l}\,\mathbf{v}_i
$$

每一层对前面全部完整块求和摘要 $[\mathbf{b}_0, \dots, \mathbf{b}_{n-1}]$ 以及当前块内前缀部分和 $\mathbf{b}_n^{i-1}$ 执行选择性检索。显存和跨 PP 通信骤降至 **$O(Nd)$（$N \approx 8$）**，结合 **AttnRes 激活重计算与增量流水线缓存（§5.2.2）** 达到 **理论激活显存下界（与标准残差完全持平）**，单凭此项即带来 **`1.25×`** 等算力收益。

### 2.3 宽度维：Stable LatentMoE + SiTU-GLU + Quantile Balancing（§2.3）

在向 **`896` 路由专家 / `16` 激活（Sparsity = 56）** 的 `2.8T` 尺度扩张时，月之暗面攻克了普通 LatentMoE 的激活爆炸与路由崩塌：
1. **Normalized LatentMoE（Eq. 11）**：`2` 个 Shared 专家跑在全宽 $d=7168$；`896` 个路由专家先通过 $\mathbf{W}^\downarrow$ 压进潜空间 $\ell=3584$ ($0.5\times$)，令专家并行 All-to-All 通信与权重访存减半；最关键的是 **在聚合 $\mathbf{u}$ 后、上投影 $\mathbf{W}^\uparrow$ 前强制插入 `RMSNorm(u)`（`latent_moe_use_norm=true`）** 切断四连矩阵乘造成的尺度发散；
2. **Sigmoid Tanh Unit GLU (`SiTU-GLU`, Eq. 12)**：同时对门分支线性项与 Value 分支施加平滑 `softcap` 软限幅（$\beta_1=4, \beta_2=25$）：

$$
\operatorname{SiTU\text{-}GLU}(\mathbf{x}) = \left[4\tanh\!\left(\frac{\mathbf{W}_g\mathbf{x}}{4}\right)\odot\sigma(\mathbf{W}_g\mathbf{x})\right]\odot\left[25\tanh\!\left(\frac{\mathbf{W}_u\mathbf{x}}{25}\right)\right]
$$

在原点邻域精确贴合 SwiGLU 斜率，同时提供绝对硬界 $|\operatorname{SiTU\text{-}GLU}(\mathbf{x})| \le 4\times 25 = 100$，彻底消除大乘积离群值与 `MXFP4/MXFP8` 量化溢出；
3. **Quantile Balancing (QB, §2.3.3)**：针对 896 专家下传统定步长符号更新（$\gamma\operatorname{sign}(\bar{\ell}-\ell_j)$）收敛过慢或剧烈震荡的问题，K3 改用 **Top-$(k+1)$ 边界阈值 $\alpha_i^{(t)}$ + 全局直方图 All-Reduce 边界统计**，在单次前向中直接反解出使每位专家恰好接管目标负载 $q = mk/n$ 的第 $(q+1)$ 大余量作为最新动态偏置 $\widehat{b}_j^{(t+1)}$。

### 2.4 原生视觉 `MoonViT-V2` 与 `Per-Head Muon`（§2.4–§2.5）

- **MoonViT-V2（27 层, 401M, 无任何 Bias）**：彻底放弃此前 `K2.5` 使用对比学习预训练 SigLIP 初始化 ViT 的路线（论文 Fig. 6 证明 SigLIP 初始化接入 LLM 联合预训练时梯度范数持续高企且尖峰频发），改为 **完全从零用 Next-Token Prediction 与 LLM 联合训练**，配合 `2×2` pixel-shuffle 实现至多 `3584×3584` 分辨率无痛进 1M 上下文；
- **Per-Head Muon**：与 GLM-5 `Muon Split` 不谋而合，K3 将注意力投影矩阵按 Head 切块分别进行 Newton-Schulz 正交化，均衡各头更新尺度并降低高细矩阵迭代算力。

---

## 3. 预训练、后训练（MOPD）与 3T Infra 全栈工程（§3–§5）

### 3.1 预训练与 Cosine vs WSD 公平对比结论（§3.2–§3.4）

- **Scaling Law 与 Cosine 胜出**：当为 Cosine 与 WSD 分别独立网格搜索各自的峰谷学习率与 Batch Size（而非共用一套超参公平比较）时，**Cosine 调度全线稳稳压过 WSD**，遂回归 Cosine（1% warm-up, weight decay `0.1`），并测得 K3 相对 K2 实现 **`2.5×` 综合算力效率跃升**；
- **四阶段 1M 渐进扩窗**：在通用阶段 `8K → 64K`，退火（Cooldown）阶段扩至 `256K → 1M` 并混入多模态打乱拼接重排数据，依赖 KDA 隐式位置衰减实现完全 **NoPE 零调频百万外推**（精确预训练总 Token 数论文 `未公开`）。

### 3.2 Multi-Teacher On-Policy Distillation (MOPD) 与 Deployment-Aware RL（§4）

1. **9 个领域×思考等级专家 → 统一 MOPD（Eq. 15）**：先在 `General Tasks`、`General Agents`、`Coding Agents` 三大域各训出 `{low, high, max}` 三个预算等级共 9 位教师专家（采用按问题初始预算 $b_0(x)$ 动态调节乘子 $\tau$ 的 **Reasoning Effort RL**，以及强制生成 Rubric 评分板的 **Agentic GRM**），再通过裁切反向对数比奖励：

$$
r_{\mathrm{opd}}^d(y_t\mid e,x,y_{<t}) = \operatorname{clip}\!\left(\operatorname{sg}\!\left(\log\frac{\pi_{\text{teacher}}^{(d,e)}(y_t\mid x,y_{<t})}{\pi_\theta(y_t\mid e,x,y_{<t})}\right),\, -R_{\max},\, R_{\max}\right)
$$

结合 `Partial Rollout` 将 9 个专家蒸馏融合进单一 `Kimi K3` 模型；
2. **全流程 MXFP4/MXFP8 QAT + EAGLE-3 MTP 微调**：在 SFT 与 RL 全阶段直接启用对 MoE 路由专家权重做 `MXFP4`、激活 `MXFP8` 的量化感知训练（Rollout 与训练共享完全一致量化格式）；并将预训练好的 1 层 MTP 模块微调为融合第 `1`、`4` 与末层 AttnRes 块特征的 **EAGLE-3 投机草稿头（7 步展开训练）**。

### 3.3 3T 基础设施四大绝技（§5）

- **KDA Context Parallel (KCP, §5.1.2)**：利用 KDA 状态转移矩阵 $\mathbf{M}_{[i]}^{T_i\leftarrow 1}$ 的结合律，各序列分片各自本地先算局部状态与累积转换阵，仅需一次固定尺寸 **All-Gather + 前缀扫描** 即完成 `1M` 序列跨卡状态同步；
- **MoonEP 完美均衡 EP（§5.2.1）**：理论证明每 Rank 至多预留 $E/R$ 个动态冗余专家槽位，就**必然存在使每 Rank 精确分配 $S\times K$ 个 Token 的完美均衡方案**，配合片上 ILP 近似规划内核彻底消除主机-设备逐层形状同步与动态分配内存碎片；
- **统一激活管理与 P2P Muon（§5.2.2）**：借助 Mooncake Transfer Engine 跨 PP Rank 均衡迁移热身阶段富余激活；分布式 Muon 抛弃全卡 All-Gather 改为仅向属主 Rank **点对点 P2P 拉取对应参数切片**；
- **KDA-Aware 前缀缓存管理（§5.4.1）**：推理服务中同时对齐 KDA 定长矩阵状态切片与周期性 MLA/DSA 键值块回收调度。

---

## 4. 关键权威基准对照（K3 vs K3.1-Pro）

| 评估基准 | Kimi K3 (`2026-07`) | Kimi K3.1-Pro (`2026-11`) | 说明与竞品位置 |
| :--- | :--- | :--- | :--- |
| **DeepSWE / DeepSWE v1.1** | `67.5` (`DeepSWE`) | **`75.5`** (`v1.1`) | 仅 `1.5` 分之内紧逼 `DeepSeek-V4.1-Flash` (`77.0`)，大幅领跑闭源 `Opus 5.5` (`74.2`) |
| **Terminal-Bench 2.1 / 4.0** | `88.3` (`2.1`) | **`65.7`** (`4.0`) | 开源第一梯队，4.0 几乎追平 `Claude Opus 5.5` (`66.4`) |
| **SWE Marathon v1.1** | `48.1` | **`51.7`** | 显著超越 `Claude Fable 5.1` (`45.6`) 与 `GPT-6 Astra` (`42.5`) |
| **BenchCAD (w/ tools)** | — | **`92.7`** | 工具协同视觉-工程闭环推理能力极强 |

---

## 5. 关键文献与官方资源索引

- **Kimi K2.5 Technical Report (arXiv:2602.02276)**: https://arxiv.org/abs/2602.02276
- **Attention Residuals (arXiv:2603.15031)**: https://arxiv.org/abs/2603.15031
- **Kimi K3 Technical Report (arXiv:2607.24653)**: https://arxiv.org/abs/2607.24653
- **Hugging Face 官方模型库**: [`moonshotai/Kimi-K2.5`](https://huggingface.co/moonshotai/Kimi-K2.5) | [`moonshotai/Kimi-K2.6`](https://huggingface.co/moonshotai/Kimi-K2.6) | [`moonshotai/Kimi-K2.7-Code`](https://huggingface.co/moonshotai/Kimi-K2.7-Code) | [`moonshotai/Kimi-K3`](https://huggingface.co/moonshotai/Kimi-K3) | [`moonshotai/Kimi-K3.1-Pro`](https://huggingface.co/moonshotai/Kimi-K3.1-Pro)
