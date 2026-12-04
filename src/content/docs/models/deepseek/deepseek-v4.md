---
title: "DeepSeek-V4 (Pro & Flash) 深度解析"
description: "1.6T/49B 与 284B/13B 百万上下文原生 MoE：mHC 流形约束超连接、CSA+HCA 混合压缩注意力、Muon 混合迭代、Anticipatory Routing 与全词表 OPD"
sidebar:
  order: 5
---

> **资料检索日期**：`2026-12-03`  
> **研究与核验状态**：已对照 arXiv:2606.19348 官方技术报告、`config_pro.json`、`config_flash.json` 及 `README_pro.md` / `README_flash.md` 完成核验。

## 官方资料与源码索引

| 资料类型 | 说明 | 链接 |
| :--- | :--- | :--- |
| 官方技术报告 | *DeepSeek-V4: Towards Highly Efficient Million-Token Context Intelligence* (arXiv:2606.19348, 2026) | [arXiv:2606.19348](https://arxiv.org/abs/2606.19348) |
| 官方权重 (Pro / Flash) | `deepseek-ai/DeepSeek-V4-Pro` (1.6T) 与 `deepseek-ai/DeepSeek-V4-Flash` (284B) | [HF: V4-Pro](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro) · [HF: V4-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) |
| 官方配置文件 | `config_pro.json` &amp; `config_flash.json`（已下载至 `research/deepseek/deepseek-v4/`） | [Pro config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/config.json) · [Flash config.json](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash/blob/main/config.json) |
| 核心前置论文 | mHC (`Xie et al., 2026`) · Muon (`Jordan et al., 2024`; `Liu et al., 2025`) · DeepGEMM `MegaMoE` | [DeepGEMM PR#304](https://github.com/deepseek-ai/DeepGEMM/pull/304) |

---

## 1. 模型概览

DeepSeek-V4 系列将上下文窗口原生推至 **1M (1,048,576) tokens**，在百万上下文下相对 `DeepSeek-V3.2`：**V4-Pro 仅消耗 `27%` 单 token 推理 FLOPs 与 `10%` KV Cache，V4-Flash 更是降至 `10%` FLOPs 与 `7%` KV Cache**（arXiv:2606.19348 §1）。

| 参数项 | DeepSeek-V4-Flash | DeepSeek-V4-Pro | 来源依据 |
| :--- | :---: | :---: | :--- |
| 发布时间 | 2026 年中（Preview 版，`arXiv:2606.19348`） | 2026 年中 | [arXiv:2606.19348](https://arxiv.org/abs/2606.19348) |
| 总参数量 | **284 B** | **1.6 T**（1,600 B） | §4.2.1, README |
| 激活参数量 | **13 B** | **49 B** | §4.2.1, README |
| 层数 (`num_hidden_layers`) | `43`（L0–1 纯 SWA，L2–42 交替 CSA/HCA） | `61`（L0–1 为 HCA，L2–60 交替 CSA/HCA） | `config_*.json` `compress_ratios` |
| Hidden Size (`d`) | `4096` | `7168` | `config_*.json` |
| Attention Heads (`n_h`) | `64` (`head_dim = 512`, `q_lora = 1024`) | `128` (`head_dim = 512`, `q_lora = 1536`) | `config_*.json`, §4.2.1 |
| 分组输出投影 (`o_groups × d_g`) | `8 × 1024 → 4096` | `16 × 1024 → 7168` | `config_*.json` |
| 混合压缩率 (`CSA / HCA / SWA`) | `m=4` (topk=`512`) / `m'=128` / `n_win=128` | `m=4` (topk=`1024`) / `m'=128` / `n_win=128` | §4.2.1 |
| Experts（全层 MoE） | `256` 路由 + `1` 共享，top-6，`inter = 2048` | `384` 路由 + `1` 共享，top-6，`inter = 3072` | `config_*.json` |
| 路由策略与门控 | `L0–2` Hash 路由；`sqrtsoftplus` + NoAux-TC | `L0–2` Hash 路由；`sqrtsoftplus` + NoAux-TC | `config_*.json`, §2.1 |
| 残差与多词预测 | `mHC` (`hc_mult=4`, 20 iters) + `MTP=1` | `mHC` (`hc_mult=4`, 20 iters) + `MTP=1` | §2.2, `config_*.json` |
| Context Length | **1M**（`4K→16K→64K→1M`，`YaRN factor=16`） | **1M**（`4K→16K→64K→1M`，`YaRN factor=16`） | `config_*.json`, §4.2.2 |
| 预训练 Token 数 | **32 T**（Batch `75.5M`，峰值 LR `2.7e-4`） | **33 T**（Batch `94.4M`，峰值 LR `2.0e-4`） | §4.2.2 |
| 权重精度 / QAT | 预训练 FP8 混合；后训练 **MXFP4 专家 + FP4 Indexer** | 预训练 FP8 混合；后训练 **MXFP4 专家 + FP4 Indexer** | §5.2.1, README |

---

## 2. 模型架构

![DeepSeek-V4 架构图：mHC、CSA/HCA 与 Hash-MoE](/llms/diagrams/deepseek/deepseek-v4-architecture.svg)

*图 1：DeepSeek-V4 的三大核心支柱——mHC 四流双随机残差连接、CSA(m=4)+HCA(m'=128)+SWA(128) 混合压缩注意力与全层 Hash/NoAux-TC DeepSeekMoE。资料来源：arXiv:2606.19348 §2–§5、`config_pro.json`（检索日期 `2026-12-03`）。 [论文原图 2，DeepSeek-V4 总体架构](https://arxiv.org/html/2606.19348v1#S1.F2)。*

### 2.1 Manifold-Constrained Hyper-Connections (mHC §2.2)

传统 Hyper-Connections (HC) 将残差流从 $\mathbb{R}^d$ 扩展到 $n_{\text{hc}} = 4$ 条并行通道 $X_l \in \mathbb{R}^{4 \times d}$，并引入可学习的输入融合 $A_l \in \mathbb{R}^{1 \times 4}$、残差混洗 $B_l \in \mathbb{R}^{4 \times 4}$ 与输出写回 $C_l \in \mathbb{R}^{4 \times 1}$：

$$
X_{l+1} = B_l X_l + C_l \mathcal{F}_l(A_l X_l)
$$

直接学习无约束矩阵 $B_l$ 在深层堆叠后极易出现信号发散与梯度崩溃。mHC 对 $B_l$ 施加 **Birkhoff 多面体（双随机矩阵集合 $\mathcal{M}$）** 约束，记流数为 $n=n_{\mathrm{hc}}$：

$$
B_l \in \mathcal{M} \coloneq \left\{ M \in \mathbb{R}^{n \times n} \;\middle|\; M\mathbf{1}_n = \mathbf{1}_n,\;\; \mathbf{1}_n^\top M = \mathbf{1}_n^\top,\;\; M \ge 0 \right\}
$$

由于任何双随机矩阵均满足谱范数 $\|B_l\|_2 \le 1$ 且集合 $\mathcal{M}$ 对矩阵乘法封闭，理想双随机矩阵的连乘使残差混合主路在二范数下非扩张，部分方向仍可能衰减。有限步投影、输入依赖的门与子层分支也会影响整网雅可比。$A_l = \sigma(\tilde{A}_l)$ 与 $C_l = 2\sigma(\tilde{C}_l)$ 保证非负有界不抵消。实现上对 $\tilde{B}_l$ 取指数得 $M^{(0)} = \exp(\tilde{B}_l)$ 后运行 $t_{\max} = 20$ 步 **Sinkhorn-Knopp** 交替做列、行归一化，得到近似双随机的 $B_l$（§2.2 式 2–8）。

### 2.2 混合注意力：CSA ⊕ HCA ⊕ SWA（§2.3）

1. **Compressed Sparse Attention (CSA, $m=4$)**：
   - **重叠序列压缩**：先投影出两组 KV 候选 $C^a,C^b\in\mathbb{R}^{T\times512}$（$T$ 为序列长度） 及权重矩阵 $Z^a, Z^b$，加上位置偏置 $B^a,B^b\in\mathbb{R}^{m\times512}$，沿 $2m=8$ 个邻近位置作跨段重叠 Softmax 加权求和，将全局序列长度压缩 $4\times$ 为 $C^{\mathrm{comp}}\in\mathbb{R}^{\lfloor T/m\rfloor\times512}$（式 9–12）。
   - **FP4 Lightning Indexer**：$64$ 头 $\times 128$ 维索引器与主分支共享低秩查询 $\mathbf{c}_t^Q$，在序列上按 $\operatorname{ReLU}$ 评分选出 Top-$k$ 个压缩块（Pro 选 `1024`，Flash 选 `512`）。
   - **Shared-KV MQA + 相对 RoPE 还原（§2.3.3）**：所有 $n_h$ 个查询头共享同一份 512 维压缩条目（兼具 K 与 V 角色），并在末 64 维施加部分 RoPE。由于 $V$ 携带了被加权的位置旋转，论文巧妙地对 Core Attention 输出 $\mathbf{o}_{t,i}$（$t$ 是查询位置，$i$ 是头下标） 的末 64 维施加**逆向 $\operatorname{RoPE}(-t)$**，从而使旋转子空间中每个值向量的贡献取决于键与查询的位置差。
   - **Attention Sink 与分组输出投影**：Softmax 分母引入可学习偏置项 $\exp(z'_h)$（式 27）允许头注意力总和小于 1；为消减 $n_h \times 512$（Pro 高达 $65{,}536$ 维）输出投影代价，将 $n_h$ 头切为 $g$ 组（Pro `16` 组、Flash `8` 组），先降维至 $d_g = 1024$ 再汇总至 $d$。
2. **Heavily Compressed Attention (HCA, $m'=128$)**：不做跨块重叠、不用索引器，直接以非重叠 128:1 压缩成 $\mathbb{R}^{(n/128) \times 512}$ 后执行全局密集 Shared-KV MQA，负责极低成本捕获全局长程摘要。
3. **并行 SWA 分支 (`n_win = 128`)**：因严格因果性要求，当前 token 不能读取自身尚未凑齐的压缩块，故每一层的 CSA/HCA 均并联一条未压缩的最近 `128` tokens 滑动窗口分支兜底局部精密推理。

### 2.3 MoE 演进（§2.1）

- **全层 MoE + 前 3 层 Hash 路由**：取消 DeepSeek-V3 前 3 层的稠密 MLP，全部 61/43 层均为 MoE；但前 3 层 (`num_hash_layers = 3`) 采用仅依赖 Input Token ID 的固定 Hash 函数路由，彻底杜绝浅层路由塌缩震荡。
- **SqrtSoftplus 门控与取消节点数限制**：将专家亲和度得分由 `Sigmoid` 替换为 $\sqrt{\operatorname{Softplus}(\cdot)}$，继续采用 Aux-Loss-Free（更新步长 `0.001`）+ 微量序列级均衡损失 `0.0001`，并移除 V3 对最多 4 节点的硬路由限制。

---

## 3. 参数量与模型规模

基于 `config_pro.json` 与 `config_flash.json` 对主要权重模块的数学计算验证如下（官方论文给出 Pro 合计 **1.6T / 49B**，Flash 合计 **284B / 13B**）：

| 权重模块 | DeepSeek-V4-Flash (`43L, d=4096`) | DeepSeek-V4-Pro (`61L, d=7168`) |
| :--- | :---: | :---: |
| Embedding + LM Head (`V=129280`) | `1.059 B` | `1.853 B` |
| MoE FFN 全部参数（`nr+ns` 专家 + 门控） | `278.15 B`（`256+1`, `inter=2048`） | `1,551.59 B`（`384+1`, `inter=3072`） |
| **单 Token 激活 MoE FFN (`top-6 + 1`)** | `7.62 B` | `28.38 B` |
| Attention + mHC + MTP (`d=1`) 合计 | ~`4.8 B`（Flash 总参 284B 余项） | ~`46.5 B`（含 128 头 512 维 Q/O 投影与 MTP） |
| **总参数 / 单 Token 激活** | **284 B / 13 B**（官方口径） | **1.6 T / 49 B**（官方口径） |

- **KV 存储格式（§2.3.4）**：全局压缩 KV 仅 RoPE 的 64 维保留 BF16，其余 448 维以 **FP8** 存储；相比 BF16 GQA-8 (`d_h=128`) 基线，1M 上下文下 KV Cache 压至约 **2%**。

---

## 4. 预训练与万亿级稳定性工程（§4）

- **数据与序列扩展**：构建超 `32 T` tokens 语料（Flash `32 T` / Pro `33 T`），在 Mid-training 阶段加入 Agentic 数据强化编程与长文档学术推理；训练全程使用**样本级因果隔离掩码（Sample-level Attention Masking）**。序列长度按 `4K → 16K → 64K → 1M` 递进，先以稠密注意力热身（Flash 前 `1T` tokens），再切至 `64K` 唤醒闪电索引器并持续稀疏预训练至 `1M`。
- **Muon 混合牛顿-舒尔茨优化器（§2.4 Algorithm 1）**：除 Embedding、LM Head、RMSNorm 及 mHC 静态偏置/门控继续用 AdamW ($\varepsilon = 10^{-20}$) 外，其余线性权重全部使用 **Muon**（动量 `0.95`，RMS 缩放到 `0.18` 复用 AdamW 学习率）。**10 步混合 Newton-Schulz 迭代**：前 8 步采用快速收敛系数 `(3.4445, -4.7750, 2.0315)` 将奇异值迅速拉近 1，后 2 步切换稳定性系数 `(2, -1.5, 0.5)` 精确锁死在 1；由于已在 Attention Query/KV 前后接入 RMSNorm，彻底省去 `QK-Clip`。
- **万亿 MoE 两大稳定绝招（§4.2.3）**：
  1. **Anticipatory Routing（预见路由）**：发现 Loss Spike 源于专家路由与骨干特征同步更新形成的正反馈恶性循环。在监测到 Spike 后触发短回滚并临时启用**用历史步参数 $\theta_{t-\Delta t}$ 预先计算并缓存路由索引**、仅用 $\theta_t$ 计算特征，待渡过震荡窗口后恢复常规训练（开启期壁钟仅增 `~20%`）。
  2. **SwiGLU Clamping**：参考 GPT-oss 做法，将 SwiGLU 线性分支硬限幅在 `[-10, 10]`，门控分支上限截断于 `10.0`（`config_*.json` `"swiglu_limit": 10.0`），彻底扼杀激活离群值。

---

## 5. 后训练：专家 GRPO + 全词表多教师 OPD（§5.1）

1. **三档推理模式与原生 GRM（§5.1.1）**：培养支持 `Non-think`（`</think>` 开头，8K eval）、`Think High`（128K eval）与 `Think Max`（注入强制防捷径系统提示 + 384K eval）的领域专家（数学、代码、Agent、指令遵循）。针对难验证任务取消标量 RM，直接对 Actor 本身执行 RL 使其兼任 **Generative Reward Model (GRM)**。
2. **Interleaved Thinking 升级（§5.1.1 Fig. 7）**：与 V3.2 不同，V4 在工具调用场景下**跨新 User 消息轮次也全程保留历史 `<think>`**（仅普通闲聊在下一轮 User 到来时清除思考），避免百万级长程 Agent 重复推演；另新增 `Quick Instruction` 专用后缀 Token（`<|action|>`, `<|query|>`, `<|domain|>` 等，Table 5），零重算预填充并行输出辅助路由判断。
3. **Full-Vocabulary On-Policy Distillation（全词表在策略蒸馏，§5.1.2）**：**完全废除 V3.2 末期的混合 RL 阶段**，改由 **10 个以上领域专家教师**通过反向 KL 统一蒸馏单个学生模型：

   $$
   \begin{aligned}
   \mathcal{L}_{\mathrm{OPD}}(\theta)
    &= \sum_{i=1}^{N} w_i\,D_{\mathrm{KL}}(\pi_\theta\Vert\pi_{E_i}),\\
   D_{\mathrm{KL}}\bigl(\pi_\theta(\cdot\mid s_t)\Vert\pi_{E_i}(\cdot\mid s_t)\bigr)
    &= \sum_{v\in\mathcal{V}}\pi_\theta(v\mid s_t)
    \log\frac{\pi_\theta(v\mid s_t)}{\pi_{E_i}(v\mid s_t)}.
   \end{aligned}
   $$

   上式第一行使用报告式 (29) 的教师加权记号。第二行展开每个前缀上的全词表反向 KL，$s_t=(x,y_{<t})$ 来自学生 rollout，$w_i$ 为教师权重，$\mathcal{V}$ 为词表。依据 [DeepSeek-V4 §5.1.2、§5.2.2](https://arxiv.org/html/2606.19348v1)（检索日期 2026-12-04）。

   针对已有近似方法用停梯度对数比估计方差过大的痛点，V4 直接在全词表（$V=129{,}280$）上用定制 TileLang 核精确计算反向 KL；为省下存储巨量 logits 的空间，分布式调度系统**仅缓存教师最后一层 hidden state**，训练前向按教师 ID 分批排序（保证显存中同一时刻最多驻留 1 个教师 Prediction Head）在线重构全词表 logits（§5.2.2）。

---

## 6. AI Infra 全栈革新（§3 &amp; §5.2）

- **MegaMoE 波次融合内核（§3.1 &amp; DeepGEMM PR#304）**：将单层 MoE 的 `Dispatch → Linear-1 → Linear-2 → Combine` 拆分为多组专家“波次（Wave）”，让当前波计算、下一波读取与前一波写回完全流水并发（Pull-based Dispatch 降低远端通知延迟）。论文导出算通信覆盖临界比 $C/B \le 2d = 6144\;\text{FLOPs/Byte}$（即每 1 GB/s 互联带宽即可隐藏 6.1 TFLOP/s 算力），较非融合基线整体加速 **`1.50–1.73×`**，RL 长尾小批场景加速高达 **`1.96×`**。
- **TileLang + Z3 + 按位确定性算子库（§3.2–§3.3）**：以 TileLang 集成 TVM-FFI Host Codegen（CPU 调用开销 `< 1 μs`）与 Z3 QF_NIA 求解器辅助算子自动推导；以 DeepGEMM 全面替代 cuBLAS、采用双核 Batch-Invariant 解码消解 Wave Quantization、并采用 per-SM 独立累加缓冲消除原子加非确定性，确保训练与推理严格**按位对齐复现（Bitwise Reproducibility）**。
- **TorchFX 张量级自动重计算 &amp; Muon 背包分桶 ZeRO（§3.4）**：利用 TorchFX 对存储指针去重实现细粒度激活检查点；利用背包算法以 `<10%` 填充开销在 ZeRO 间分配完整参数矩阵并按 BF16 随机舍入同步 MoE 梯度再全对全 FP32 求和。
- **FP4 QAT 无损转 FP8 训练与 WAL 容错 Rollout（§5.2.1–§5.2.5）**：后训练对 MoE 权重采用 $1\times 32$ 块 MXFP4 量化并在前向“无损升格”回 $128\times 128$ FP8（利用 E4M3 多出 2 个指数位直接吸纳 FP4 局部尺度），Rollout 直接用真 FP4 执行零失配；并发百万级环境沙盒则由 Rust + 3FS + EROFS/Firecracker 构成的 **DSec（DeepSeek Elastic Compute）** 与 Token 级 **WAL** 抢占恢复系统统一承载。
