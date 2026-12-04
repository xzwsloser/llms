---
title: "DeepSeek-V3.2 技术深度解析"
description: "DeepSeek Sparse Attention (DSA) Lightning Indexer、Scaling GRPO 四大稳定技术、Tool-Use 思考留存与 Agentic 规模合成"
sidebar:
  order: 4
---

> **资料检索日期**：`2026-12-03`  
> **研究与核验状态**：已对照 arXiv:2512.02556 官方技术报告、官方 `config.json` 与推理实现说明完成核验。

## 官方资料与源码索引

| 资料类型 | 说明 | 链接 |
| :--- | :--- | :--- |
| 官方技术报告 | *DeepSeek-V3.2: Pushing the Frontier of Open Large Language Models* (arXiv:2512.02556, 2025-12-01) | [arXiv:2512.02556](https://arxiv.org/abs/2512.02556) |
| 官方模型与推理实现 | `deepseek-ai/DeepSeek-V3.2` / `DeepSeek-V3.2-Exp/inference` | [HF: DeepSeek-V3.2](https://huggingface.co/deepseek-ai/DeepSeek-V3.2) |
| 官方配置文件 | `config.json`（含 `index_n_heads=64`, `index_head_dim=128`, `index_topk=2048`） | [HF: config.json](https://huggingface.co/deepseek-ai/DeepSeek-V3.2/blob/main/config.json) |
| 前代基座对比 | DeepSeek-V3 (`arXiv:2412.19437`) | [DeepSeek-V3 解析](/llms/models/deepseek/deepseek-v3/) |

---

## 1. 模型概览

| 参数项 | DeepSeek-V3.2（及 V3.2-Speciale） | 较 DeepSeek-V3 的关键变化 | 来源依据 |
| :--- | :--- | :--- | :--- |
| 发布时间 | 2025-12-01（V3.2-Exp 于 2025-09 发布） | 基于 DeepSeek-V3.1-Terminus 128K 继续训练 | [arXiv:2512.02556](https://arxiv.org/abs/2512.02556) §2.1 |
| 模型类型 | Sparse MoE + **DSA (DeepSeek Sparse Attention)** | 唯一架构改动为在 MLA 上引入 DSA | `config.json`, §2.1 |
| 总参数量 | **671.03 B**（骨干 61 层，含 MTP 1 层 **682.64 B**，未计入微小 Indexer 增量） | 骨干维度与专家数完全不变 | `calc_params.py` |
| 激活参数量 | **37.55 B**（标称 37B） | 骨干 FFN/MLA 激活量一致 | `calc_params.py` |
| 模型层数 | 61（3 Dense + 58 MoE）+ 1 MTP | 同 V3 | `config.json` |
| Hidden Size / Experts | `d = 7168`，256 路由 + 1 共享，top-8，`moe_inter = 2048` | 同 V3 | `config.json` |
| Attention &amp; DSA 配置 | 128 头 MLA (`kv_lora=512`, `qk_rope=64`) + **Lightning Indexer (`H^I=64, d^I=128, topk=2048`)** | 改为 **MLA MQA 模式** + 稀疏选择 `k=2048` | `config.json`, §2.1 |
| Context Length | `128K`（继续预训练在 128K 上对齐 V3.1-Terminus） | 128K 长序列推理成本剧降 | §2.1.1, §2.3 |
| 继续预训练规模 | Warm-up **2.1B** tokens + Sparse Training **943.7B** tokens | 合计约 `945.8B` tokens 稀疏适配 | §2.1.1 |
| 训练/量化配置 | FP8 E4M3 (`128×128`)，新增 `"scale_fmt": "ue8m0"` | UE8M0 缩放格式工程对齐 | `config.json` |

---

## 2. 模型架构：MLA 上的 DeepSeek Sparse Attention (DSA)

![DeepSeek-V3.2 的 DSA 索引器与 MLA 稀疏读取](/llms/diagrams/deepseek/deepseek-v3-2-dsa.svg)

*图 1：DeepSeek-V3.2 先用独立索引器选择位置，再在 MLA 的 MQA 视图下读取被选中的主 KV。依据技术报告 §2.1、§2.3、附录 A 与 `config.json`（检索日期 `2026-12-03`）。 [论文原图 2，MLA 与 DSA 的数据流](https://arxiv.org/html/2512.02556v1#S2.F2)。*

### 2.1 Lightning Indexer 与细粒度 Token 选择（§2.1）

DeepSeek-V3.2（与实验版 V3.2-Exp 架构完全相同）仅在原 DeepSeek-V3.1-Terminus 架构中新增 **DSA（DeepSeek Sparse Attention）**，由两部分构成：

1. **Lightning Indexer（轻量级索引器）**：计算当前查询位置 $t$ 的隐状态 $\mathbf{h}_t \in \mathbb{R}^{7168}$ 与历史位置 $s \le t$ 之间的标量相关性索引分数 $I_{t,s}$（arXiv:2512.02556 式 1）：

   $$
   I_{t,s} = \sum_{j=1}^{H^I} w_{t,j}^I \cdot \operatorname{ReLU}\!\left( \mathbf{q}_{t,j}^I \cdot \mathbf{k}_s^I \right)
   $$

   其中官方配置 `index_n_heads` $H^I = 64$，`index_head_dim` $d^I = 128$，$\mathbf{q}_{t,j}^I \in \mathbb{R}^{128}$、$w_{t,j}^I \in \mathbb{R}$ 由 $\mathbf{h}_t$ 投影得到，$\mathbf{k}_s^I \in \mathbb{R}^{128}$ 由 $\mathbf{h}_s$ 得到。**采用 ReLU 而非 Softmax** 是为了极致的吞吐率与可 FP8 实现；虽然索引器自身仍遍历 $\mathcal{O}(L^2)$ 位置，但使用单个跨头共享的键、较小的索引维度以及可用 FP8 的实现，索引器的计算开销低于原本的稠密 MLA（§2.1、§2.3）。

2. **Fine-grained Token Selection（细粒度 Top-k 选择）**：选出有效因果前缀中分数最高的 $\min(t,2048)$ 个位置（含当前位置，位置从 1 计数）的潜向量 $\mathbf{c}_s \in \mathbb{R}^{576}$（512 压缩 KV + 64 解耦 RoPE Key），再计算主注意力输出（式 2）：

   $$
   \begin{aligned}
   \mathcal{S}_t &= \operatorname{TopKIndices}_{\min(t,2048)}\bigl((I_{t,s})_{s=1}^{t}\bigr),\\
   \mathbf{u}_t &= \operatorname{Attn}\!\left(\mathbf{h}_t,\;\{\mathbf{c}_s:s\in\mathcal{S}_t\}\right).
   \end{aligned}
   $$

3. **为何必须实例化在 MLA 的 MQA 模式下（§2.1 &amp; Appendix A）**：内核级效率要求同一个被选中的 KV 潜向量 $\mathbf{c}_s$ 必须**被该 Token 的全部 128 个 Query 头共享读取**（避免每个头分散读取不同稀疏子集引发非合并访存）。因此 DSA 基于 MLA 的 MQA（矩阵吸收）视图实现。在极短序列 Prefill 场景下，官方实现会切换为 Masked MHA 模式以获得更高算子利用率（§2.3）。

---

## 3. 参数量与模型规模

基于 `research/scripts/calc_params.py` 核验 `config.json`（骨干 61 层）：

| 模块 | 参数量 | 占比（相对 671B 主干） |
| :--- | :---: | :---: |
| Token Embedding + LM Head (`129280 × 7168`) | `1,853,358,080` (1.853 B) | `0.28%` |
| 主体 Attention (61L MLA) | `11,413,547,008` (11.414 B) | `1.70%` |
| Dense MLP (3L, `18432`) | `1,189,085,184` (1.189 B) | `0.18%` |
| MoE FFN (58L, `256+1 × 2048`) | `656,569,547,264` (656.570 B) | `97.85%` |
| **Main Total / With 1-layer MTP** | **671.026 B / 682.636 B** | `100%` |
| **单 Token 激活参数** | **37.552 B** | `5.60%` |
| **新增 Lightning Indexer 估算** | 每层 `q/k/w` 投影极小（数亿级总参占比不足 0.2%） | — |

- **复杂度变化**：主注意力复杂度从 $\mathcal{O}(L^2)$ 降至 $\mathcal{O}(L \cdot k)$（$k=2048$）；在 128K 上下文中，H800 部署下的每百万 tokens 推理成本（§2.3 Fig. 3）无论是 Prefill 还是 Decode 较 V3.1-Terminus 均大幅下探。

---

## 4. 预训练（两阶段稀疏继续预训练 §2.1.1）

从已经扩展至 `128K` 的 `DeepSeek-V3.1-Terminus` 检查点出发，采用完全相同的 `128K` 长上下文数据分布执行两阶段继续预训练：

1. **阶段一：Dense Warm-up Stage（2.1B Tokens）**：
   - **冻结主干全部参数**，保持完整稠密注意力，仅优化 Lightning Indexer。
   - 目标对齐：先将当前 Query 在所有注意力头上的注意力权重相加并沿序列维度 $L_1$ 归一化得到稠密目标分布 $p_{t,:} \in \mathbb{R}^t$，最小化 KL 散度（式 3）：

     $$
     \mathcal{L}^I = \sum_t D_{\mathrm{KL}}\!\left( p_{t,:} \;\middle\|\; \operatorname{softmax}(I_{t,:}) \right)
     $$

   - 超参：学习率 `1e-3`，训练 `1,000` 步 × `16` 条 `128K` 序列 = **`2.1B` tokens**。

2. **阶段二：Sparse Training Stage（943.7B Tokens）**：
   - 启用 `Top-2048` 稀疏掩码，解冻主干参数；主注意力的监督分布只在选中集合内归一化。
   - **计算图梯度解耦（Detach）**：关键工程与优化技巧——索引器输入从主干计算图中 `detach`，索引器仅受 $\mathcal{L}^I$（式 4，仅在选中的 $\mathcal{S}_t$ 集合上计算 KL）驱动，而主模型仅受标准语言建模损失驱动：

     $$
     \mathcal{L}^I = \sum_t D_{\mathrm{KL}}\!\left( p_{t,\mathcal{S}_t} \;\middle\|\; \operatorname{softmax}(I_{t,\mathcal{S}_t}) \right)
     $$

   - 超参：学习率 `7.3e-6`，每步 `480` 条 `128K` 序列 × `15,000` 步 = **`943.7B` tokens**。

---

## 5. 后训练（Scaling GRPO 与 Tool-Use Thinking §3）

DeepSeek-V3.2 沿用专家蒸馏 + **单一混合 RL 阶段**（避免多阶段顺序 RL 引发灾难性遗忘）。针对推理（数学/编程/逻辑）、Agent（通用/编码/搜索）共 6 个专精方向先分别跑大规模 RL 培养 Specialist（含 Thinking 与 Non-Thinking 双模式数据），蒸馏整合后再做统一 RL。

### 5.1 Scaling GRPO 四大稳定核心机制（§3.1）

1. **Unbiased KL Estimate（无偏 KL 估计，式 7）**：针对标准 K3 估计器在 $\pi_\theta \ll \pi_{\mathrm{ref}}$ 时产生有偏且方差爆炸梯度的问题，论文在 K3 项外乘以重要性采样比。记 $a=o_{i,t}$、$x=(q,o_{i,<t})$，单样本估计为：

   $$
   \begin{aligned}
   r_{i,t} &= \frac{\pi_\theta(a\mid x)}{\pi_{\mathrm{old}}(a\mid x)}, \\
   u_{i,t} &= \frac{\pi_{\mathrm{ref}}(a\mid x)}{\pi_\theta(a\mid x)}, \\
   \widehat D_{i,t} &= r_{i,t}\bigl(u_{i,t}-\log u_{i,t}-1\bigr).
   \end{aligned}
   $$

   在固定前缀上，若行为策略覆盖目标策略所需的支持集，对 `r` 和 K3 项一同求导，对行为策略采样取期望即可恢复对应的条件 KL 梯度。

2. **Off-Policy Sequence Masking（离策略负样本序列屏蔽，式 8–9）**：大 Batch 多 Mini-batch 更新与推理/训练框架差异会引入离策略度。当 $\widehat A_{i,t}<0$，且该回答的样本平均对数比 $\frac{1}{|o_i|}\sum_{u=1}^{|o_i|}\log\!\bigl[\pi_{\mathrm{old}}(o_{i,u}\mid q,o_{i,<u})/\pi_\theta(o_{i,u}\mid q,o_{i,<u})\bigr]$ 超过阈值 $\delta$ 时，掩码 $M_{i,t}=0$，对应 token 的裁剪策略项被屏蔽（式 (8)–(9)）（保留正样本和低偏离错误样本）。
3. **Keep Routing（MoE 路由路径冻结复用）**：自 DeepSeek-V3-0324 起引入的关键技巧——**记录推理框架 Rollout 采样时每个 token 激活的路由专家索引**，在训练更新前向中强制使用完全相同的路由路径，防止激活子空间突变引发训练崩溃。
4. **Keep Sampling Mask（采样截断掩码复用）**：保存 Rollout 执行 `top-p` / `top-k` 截断时的词汇掩码并在计算训练策略 $\pi_\theta$ 时复用，确保 $\pi_\theta$ 与 $\pi_{\mathrm{old}}$ 严格共享同一行动子空间。

### 5.2 Thinking in Tool-Use 与 85,267 条 Agent 任务合成（§3.2）

- **Thinking Context Management（§3.2.1）**：若每轮工具响应都丢弃前轮 `<think>`（R1 模式），模型会在多步工具调用间反复重推理，浪费大量 Token。V3.2 修改为：**在连续 Tool-Call 与 Tool-Result 之间完整保留 `<think>` 推理内容；仅当新一轮 User 消息到达时才清除历史思考内容**（同时保留历史工具调用与返回结果）。
- **大规模 Agent 任务生成（§3.2.3 Table 1）**：构建共 **`85,267` 条任务**：
  - Search Agent：`50,275`（真实搜索工具 + 合成 QA，搭配 Generative Reward Model 评分）
  - Code Agent：`24,667`（从 GitHub Issue-PR 挖掘并用自动化容器 Agent 构建可复现 F2P/P2F 测试环境，覆盖 Python/Java/JS/TS/C/C++/Go/PHP）
  - Code Interpreter：`5,908`（Jupyter Notebook 执行环境）
  - General Agent：`4,417`（自动环境合成 Agent 生成 **`1,827` 个“难解但易验证”的沙盒环境与 Python Verifier**）

### 5.3 DeepSeek-V3.2-Speciale（§3 &amp; §4）

放松训练期长输出惩罚，专门使用推理数据及 DeepSeekMath-V2 证明奖励方案训得实验版 **DeepSeek-V3.2-Speciale**，在 **IMO 2025、CMO 2025、IOI 2025 与 ICPC World Final 2025** 中均取得金牌水平表现（§1）。

---

## 6. AI Infra

- **推理核级切换**：极短序列 Prefill 自动切换为 Masked MHA 等价形式避开稀疏收集开销；长序列则使用 FP8 Lightning Indexer + Shared-Latent MQA Sparse Kernel。
- **训练与 Rollout 一致性保证**：Keep Routing + Keep Sampling Mask + Off-Policy Sequence Masking + UE8M0 量化缩放（`config.json` `"scale_fmt": "ue8m0"`）共同构成在百万级长输出与多轮 Tool-Call RL 下仍不崩盘的系统底座。
