---
title: "GLM-5 至 GLM-5.3-Flash：MLA-256、DSA IndexShare、全异步 Slime 与 3:1 混合注意力"
description: "全面剖析 GLM-5 (744B/40B)、GLM-5.2 (IndexShare 1M)、GLM-5.3 (Agentic 后训练缩放) 与 GLM-5.3-Flash (320B/18B KDA+DSA+mHC 多模态) 的架构创新、全异步 Slime RL 及国产芯片全栈适配。"
sidebar:
  order: 3
---

> **资料检索日期**：`2026-12-03`  
> **官方定位与代码区分**：本报告依据官方技术报告 [`arXiv:2602.15763v2`](https://arxiv.org/abs/2602.15763) (`GLM-5`) 以及 Hugging Face 官方发布的 `GLM-5`、`GLM-5.2`、`GLM-5.3` 与 `GLM-5.3-Flash` 的 `config.json` 与 Model Card 编写；`GLM-5` 论文标称 80 层 / 744B（40B Active），而公开权重 `config.json` 含 `78` 层（主干 `743.180B` / 含 1 层共享 MTP `753.124B` / 激活 `41.054B`），本报告予以明确对账区分。

![GLM-5 全流程后训练与 Slime 异步解耦 RL 架构](/llms/diagrams/glm/glm-5-slime-rl.svg)

图 1。GLM-5 后训练与 Slime 的 rollout 和训练更新流程。来源为 [GLM-5 技术报告图 5 及 §§3–4](https://arxiv.org/abs/2602.15763) 与 [Slime 官方仓库](https://github.com/THUDM/slime)。（资料检索日期 2026-12-03）。

---

## 1. 系列定位与版本矩阵：从“Vibe Coding”走向“Agentic Engineering”

2026 年 2 月发布的 **GLM-5**（`arXiv:2602.15763`）在参数量、长上下文稀疏注意力与异步 Agentic RL 基础设施上实现全面跨代，并在同年 4–9 月依次衍生出四个重大版本：

1. **GLM-5 (2026-02)**：`28.5T` Token 预训练 + `MLA-256` + `DSA` 稀疏检索 + 参数共享 3 步 MTP + **全异步 Slime RL**；
2. **GLM-5.1 (2026-04)**：延续 GLM-5 基座，开启默认交错/保留思考与延迟工具加载 (`defer_loading=True`)，加强终端工程代理能力；
3. **GLM-5.2 (2026-06)**：引入 **`IndexShare`** 跨层稀疏索引共享机制（每 4 层共享 1 个索引器，1M 长度降算力 `2.9×`）与 `index_share_for_mtp_iteration`，正式开放原生 **1M Context**；
4. **GLM-5.3 (2026-08)**：**与 GLM-5.2 完全共享基座权重**，100% 增益来自大规模异步 Agentic RL 后训练缩放；强制默认推理模式并开放 `reasoning_effort` (`low`/`high`/`max`)，在 `Terminal-Bench 3.0` 与 `CyberGym` / `ExploitBench` 网络安全攻防任务涌现突破（同时旗舰权重转向带营收安全审查条款的定制许可）；
5. **GLM-5.3-Flash (2026-09)**：**系列首个原生多模态 + 混合注意力新基座**（`320B` 总参 / `18B` 激活，`30T` 多模态预训练），采用 **`3:1` KDA 线性注意力 + DSA 稀疏注意力** 与 **Manifold-Constrained Hyper-Connections (`mHC`, `hc_mult=4`)**，以 $1/10$ 价格实现跨代越级表现。

### 1.1 配置与规模精确对比表

| 关键规格 | GLM-5 (`2602`) | GLM-5.2 (`2606`) | GLM-5.3 (`2608`) | GLM-5.3-Flash (`2609`) |
| :--- | :--- | :--- | :--- | :--- |
| **Hugging Face Arch** | `GlmMoeDsaForCausalLM` | `GlmMoeDsaForCausalLM` | `GlmMoeDsaForCausalLM` | `Glm5NextForConditionalGeneration` |
| **总参数 / 激活参数** | 论文 `744B/40B` (`743.18B/41.05B` cfg) | `743.18B / 41.05B` | `743.18B / 41.05B` (FP8 量化版) | 官方 **`320B / 18B`** (纯文本估算 ~313B/17.3B) |
| **层数 $L$ / Hidden Size $H$** | `78` (`3 Dense + 75 MoE`) / `6,144` | `78` / `6,144` | `78` / `6,144` | `45` (`3 Dense + 42 MoE`) / `4,096` |
| **核心注意力** | 全层 **MLA-256 + DSA** (`64H`) | 全层 MLA-256 + **IndexShare** | 同 GLM-5.2 | **34 KDA + 11 DSA (NoPE MLA)** |
| **MLA 关键超参** | `q_lora=1536, kv_lora=512, nope=192, rope=64, v=256` | 同左边，`head_dim=192` | 同左边 | `q_lora=1536, kv_lora=512, qk_rope=0` |
| **DSA Indexer 配置** | 逐层独立 `32H × 128d`, `Top-2048` | `21 full + 57 shared` (`freq=4, offset=3`) | 同 GLM-5.2 | 11 DSA 层全配 `32H×128d + kpool=4` |
| **超连接 / 限幅创新** | 标准残差 | 标准残差 | 标准残差 | **mHC (`hc_mult=4`, 20 步 Sinkhorn)** + `SwiGLU=10` |
| **MoE 专家设计** | `256 Routed + 1 Shared`, `Top-8` ($d_m=2048$) | 同 GLM-5 | 同 GLM-5 | **`288 Routed + 1 Shared`**, `Top-8` ($d_m=2048$) |
| **Context / RoPE Theta** | `202,752` / `1,000,000` | **`1,048,576 (1M)`** / `8,000,000` | `1,048,576 (1M)` / `8,000,000` | `1,048,576 (1M)` (NoPE+KDA+Indexer RoPE) |
| **KV Cache (BF16)** | **`87.75 KiB / token`** | **`87.75 KiB / token`** | **`87.75 KiB / token`** | **`11.00 KiB / tok`** + **`68 MiB / seq`** 状态 |
| **预训练规模 / 模态** | `28.5T` tokens / 纯文本 | 同 GLM-5 基座 | 同 GLM-5.2 基座 | **`30T`** tokens / 原生 24L ViT 多模态 |

---

## 2. 核心架构突破深度解析

### 2.1 减层扩宽 + Muon Split + MLA-256（`arXiv:2602.15763 §2.1`）

从 `GLM-4.5`（92 层）向 `GLM-5`（论文 80 层 / 权重 `78` 层）演进时，智谱明确采取了 **“减层扩宽（$H: 5120 \to 6144$，专家数 $160 \to 256$）”** 策略以削减大规模 Expert Parallelism (EP) 跨卡调度与通信瓶颈，参数翻倍（744B）而激活仅微增（40B）。同时用 **MLA + DSA** 取代 GQA-8，使单 token BF16 KV Cache 从 `368 KiB` 骤降 76.2% 至 **`87.75 KiB`**。

围绕 MLA 在 Muon 与推理端的两大痛点，`GLM-5` 提出两项关键改良（Table 1）：
1. **Muon Split（解决 MLA 精度落后于 GQA-8 问题）**：当直接把标准 Muon 施加到 MLA 的联合上投影矩阵 $W^{UQ}, W^{UK}, W^{UV}$ 上时，576 维潜向量无法打平 `GQA-8`（MMLU 59.7 vs 60.0，GSM8K 48.9 vs 53.3）。**Muon Split** 将上投影矩阵按注意力头切分为独立子矩阵分别执行 Newton-Schulz 正交化，赋予不同头差异化的学习尺度，不仅消除精度缺口，还令预训练期间的 **Attention Logits 自动保持稳定，无需 Logit Clamping**；
2. **MLA-256（降低 Decode 访存算力比）**：DeepSeek-V3 系列的 $d_h=192$ 针对 H800 算力访存比优化。`GLM-5` 将 `qk_nope_head_dim` 仍保持 `192`（加上 `qk_rope=64` 为 `256`），`v_head_dim` 从 192 扩至 `256`，同时将头数减少 $1/3$（`96 → 64` Heads）。这一变换保持总参数量与 prefill 训练算力不变，但明显压低了解码阶段的访存与计算开销。

### 2.2 DSA 持续预训练与 GLM-5.2 `IndexShare`（§2.1.1 & `config.json`）

`GLM-5` 通过 **两阶段低成本 DSA 持续预训练（仅需 `20B` tokens，远低于 DeepSeek-V3.2 的 `943.7B` tokens）** 实现稠密 MLA 到稀疏注意力的近乎无损迁移：
1. **Dense Warm-up（1,000 步）**：冻结主干权重，以每步 `14 × 202,752` tokens、最大学习率 `5e-3` 训练 32 头闪电索引器（`index_head_dim=128`）；
2. **Sparse Adaptation（20B tokens）**：联合微调主干与索引器，筛选 `index_topk=2048` 条键值参与注意。论文表 5 对比了基于 GLM-9B 在 `190B` tokens 上的 SWA Pattern、GDN、SimpleGDN 与 DSA：所有 1:1 压缩率的滑窗/线性方法在 `RepoQA@128K` 上仍损失 `7.33 ~ 26.50` 点，而 **DSA 在 128K 上实现近零召回损失**。

到了 **`GLM-5.2`（1M Context）**，`config.json` 的 diff 直接揭露了官方 **IndexShare** 源码机制：设置 `index_topk_freq=4`、`index_skip_topk_offset=3`、`index_share_for_mtp_iteration=true`。78 层中仅前 3 层 (`0,1,2`) 及此后每第 4 层（`6, 10, ..., 74`，共 21 层）为 `"full"` 索引器层，其余 57 层为 `"shared"` 层直接复用块首索引器筛选的 Top-2048 键值下标，在 1M 上下文下把稀疏索引开销与访存带宽降低了 **$2.9\times$**。

### 2.3 三步参数共享 MTP（§2.1 Table 2）

DeepSeek-V3 训练仅挂载 1 层 MTP 却在推理时外推预测多步，存在训练-推理分布失配。`GLM-5` 在训练期展开 **3 层权重共享的 MTP 模块**，既保持与单层相同的参数及显存增量（`9.94B`），又让多步投机解码的平均接受长度提升至 **`2.76`**（DeepSeek-V3.2 为 `2.55`）；`GLM-5.2+` 更让 MTP 迭代共享主模型的 DSA Indexer 索引结果。

### 2.4 GLM-5.3-Flash：`3:1 KDA+DSA`、`mHC` 与 `Index K-Pool`（`glm5_next`）

由官方 `zai-org/GLM-5.3-Flash/config.json` 解析，`GLM-5.3-Flash` 在 GLM 系列首次引入三重结构突破：
- **3:1 KDA + NoPE DSA 混合注意力**：45 层中 `34` 层为 **Kimi Delta Attention (`kda_layers`, `64H × 128d`, `short_conv_kernel_size=4`, `gate_lower_bound=-5.0`)**，每 3 层插入 1 层 **DSA Sparse MLA**（`full_attn_layers = [3, 7, ..., 43]`）。值得注意的是，DSA 层内部设置 `mla_use_nope=true, qk_rope_head_dim=0`，**彻底省去 MLA 中的 RoPE 键值缓存，将长程位置信息交由 KDA 卷积状态与 DSA Indexer（`indexer_rope_interleave=true`）承担**，还新增了 **`index_kpool=4, index_kpool_compress=true`** 压缩键池以进一步降维。单 token DSA KV Cache 仅 **`11.00 KiB`**（相比 `GLM-4.5` 缩减 $33.5\times$），外加恒定 `68 MiB`（BF16）的 KDA 状态矩阵；
- **Manifold-Constrained Hyper-Connections (`mHC`)**：开启 `mhc=true, hc_mult=4, hc_sinkhorn_iters=20`，通过 20 步 Sinkhorn-Knopp 将残差流混合投影至双随机流形，防止 4 倍宽残差信号爆炸；
- **SwiGLU 限幅与原生视觉**：引入 `swiglu_limit=10.0` 防极端激活，同时挂载 `24` 层 ViT（`H=1024, patch=14, image_size=448, spatial_merge=2, temporal_patch=2`）原生处理图文与视频输入。

---

## 3. 预训练工程、异步 Slime Infra 与国产芯片栈

### 3.1 数据策略与三阶段长窗 Mid-Training（`28.5T` Tokens, §2.2–§2.3）

- **数据精选**：Web 数据增加基于句向量的二次 DCLM 分类器与 **World Knowledge 分类器** 挖掘低噪声长尾知识；Code 语料去重后唯一 Token 增加 28% 并加入低资源语言（Scala/Swift/Lua）分类器；Math & Science 采用分块聚合打分并 **严禁混入合成或模板题目**；
- **三阶段 Mid-Training**：`32K (1T tokens)` → `128K (500B tokens)` → `200K (50B tokens)`，汇集约 **10M 个 Issue–PR 对（过滤后 160B 唯一代码工程 Token）**，结合交错拼装（Interleaved Packing）与类 MRCR 长程多轮记忆检索数据。

### 3.2 训练显存与通信极限优化（§2.4）

1. **灵活 MTP 流水线摆位**：将 MTP 的 Embedding 与 Transformer 主体放置于倒数第二流水线阶段，仅把输出头与主模型 `LM Head` 共址于最后阶段实现权重共享；
2. **Pipeline ZeRO2 双缓冲**：各 PP Rank 仅对自身归属分片保存梯度，同时全局只维持两个滑动满梯度累加缓冲区重叠同步；
3. **Zero-Redundant 分布式 Muon**：仅 All-Gather 本 Rank 拥有的参数分片做正交计算，并与后续通信流水重叠；
4. **层级激活卸载 + 分块 Output Loss + INT4 QAT**：跨前向/反向流水空白异步卸载激活至主机内存；按序列切片计算投影及交叉熵以削减瞬时显存尖峰；在 SFT 阶段引入与离线推理 **按位一致（Bitwise-Identical）的 INT4 QAT 内核**。

### 3.3 全异步 Slime 强化学习系统与算法稳定工程（§3–§4）

为支撑 `10,000+` SWE Docker 沙盒（RepoLaunch 9 门语言）、Terminal Harbor 环境（>90% 自验证建造率）及 WKG 多跳搜索（`Keep-recent-5` + `T=32K` 分层折叠上下文使 BrowseComp 从 `55.3% → 62.0% → 75.9%`），`GLM-5` 将 `Slime` 彻底升级为全异步架构：

1. **Multi-Task Rollout Orchestrator + TITO Gateway**：中心编排器通过 HTTP 微服务管理 `>1,000` 并发轨迹；**Token-in-Token-out (TITO)** 网关直接拦截推理侧原始 Token ID 与 `log π_rollout`，彻底根治“Text-in-Text-out 二次分词边界漂移”；
2. **Reasoning RL (IcePop) 与 Direct Double-Sided IS**：
   - 在同步推理 RL 中采用 **IcePop**（$\beta=2, \epsilon_{\text{low}}=0.2, \epsilon_{\text{high}}=0.28, G=32$）剔除训练引擎与推理引擎概率比率 $\rho_{i,t} \notin [1/\beta, \beta]$ 的异常 Token；
   - 在全异步 Agentic RL 中进一步提出 **直接双边重要性采样**（Eq. 3–5），直接以推理机输出的 $\pi_{\text{rollout}}$ 替代昂贵的历史 $\pi_{\theta_{\mathrm{old}}}$ 检查点池计算 $r_t(\theta)=\pi_\theta/\pi_{\text{rollout}}$，一旦越界 $(1-\epsilon_\ell, 1+\epsilon_h)$ 即零梯度掩码，同时丢弃版本滞后 $w' - w_0 > \tau$ 的过时轨迹并在权重推送至 Rollout 机时 **重置优化器状态**；
3. **DSA RL 确定性工程洞见（§3.2）**：由于 `K=2048` 索引回放存储和跨机传输代价不可接受，智谱发现 SGLang/CUDA 非确定性 TopK 算子会导致 RL 数步后熵迅速坍缩，最终在 **训练引擎强行改用确定性 `torch.topk` 并默认冻结 DSA Indexer 参数**；
4. **DP-Aware 一致性哈希路由 + PD 分离**：同一 Rollout ID 全程绑定至固定 DP Rank 最大化 RadixCache 复用，并将 Prefill 与 Decode 物理分离避免长上下文重算抢占解码长尾；
5. **跨阶段在策略蒸馏（Cross-Stage OPD，§3.5 Eq. 2）**：以 `G=1, BS=1024` 使用各前序阶段专家 Teacher 构造无梯度优势信号 $\hat{A}_{i,t} = \operatorname{sg}[\log(\pi_{\text{teacher}} / \pi_\theta)]$，一次性治愈连续多阶段 RL 带来的能力遗忘。

### 3.4 国产 7 大芯片全栈深度适配（§5）

`GLM-5` 发布当日即完成 **华为 Ascend、摩尔线程 (Moore Threads)、海光 (Hygon)、寒武纪 (Cambricon)、昆仑芯 (Kunlunxin)、沐曦 (MetaX)、燧原 (Enflame)** 全栈适配。以 Ascend Atlas 800T A3 为例：Attention/MLP 采用 `W8A8`、MoE 专家压缩为 **`W4A8`**（结合 `QuaRot` 异常值旋转与 `Flex_AWQ_SSZ`）装入单机；并手工编写 **Lightning Indexer**、**Sparse Flash Attention** 与 **MLAPO**（将 13 个 MLA 预处理小算子融合为单一超级算子，Vector/Cube 并行执行），使单台国产节点在长序列下部署成本降低 50%。

---

## 4. 旗舰版本能力进化对照（官方 Benchmarks）

| 评估基准 | GLM-5 (`2602`) | GLM-5.2 (`2606`) | GLM-5.3 (`2608`) | 说明与边界 |
| :--- | :--- | :--- | :--- | :--- |
| **Terminal-Bench 2.0 / 2.1** | `56.2` / `61.1†` (`2.0`) | `81.0` (`2.1`) | **`88.2`** (`2.1`) | 仅靠纯 RL 缩放追平前沿闭源模型 |
| **Terminal-Bench 3.0** | — | `4.6` | **`28.3`** | 10h 容器沙盒端到端终端任务 |
| **SWE-bench Verified / DeepSWE** | `77.8` (`Verified`) | `46.2` (`DeepSWE`) | **`66.9`** (`DeepSWE`) | 长程多仓库软件工程解决率大幅攀升 |
| **CyberGym / ExploitBench** | `43.2` / — | `77.2` / `24.4` | **`84.5`** / **`54.4`** | 安全漏洞挖掘与利用能力呈指数级涌现 |
| **HLE (w/ Tools)** | `50.4` | `54.7` | **`62.5`** | 工具增强人类终极考试 |
| **GDPval-AA v2** | — | `1,508` | **`1,769`** | Artificial Analysis 综合经济价值评分 |

---

## 5. 关键文献与官方资源索引

- **GLM-5 Technical Report (arXiv:2602.15763)**: https://arxiv.org/abs/2602.15763
- **官方开源代码与文档**: https://github.com/zai-org/GLM-5
- **Hugging Face 官方模型与配置**: [`zai-org/GLM-5`](https://huggingface.co/zai-org/GLM-5) | [`zai-org/GLM-5.2`](https://huggingface.co/zai-org/GLM-5.2) | [`zai-org/GLM-5.3`](https://huggingface.co/zai-org/GLM-5.3) | [`zai-org/GLM-5.3-Flash`](https://huggingface.co/zai-org/GLM-5.3-Flash)
