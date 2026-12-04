---
title: "Qwen3-Next 与 Qwen3-Coder-Next 深度解析"
description: "极高稀疏 MoE + 3:1 Gated DeltaNet 与 Gated Attention 混合架构：80B 总参仅激活 3B，超越 Qwen3-32B 且长文吞吐暴增 10 倍，及 800K 可验证编程 Agent RL"
sidebar:
  order: 3
---

> **资料检索日期**：`2026-12-03`  
> **研究与核验状态**：已对照 `Qwen3-Next-80B-A3B-Instruct` 官方 `config.json` 与 `README.md`、`Qwen3-Coder-Next Technical Report` (arXiv:2603.00729) 及 `Qwen3.8-Next` 架构报告 (arXiv:2608.30320 §2.1.1) 完成核验。

## 官方资料与源码索引

| 资料类型 | 说明 | 链接 |
| :--- | :--- | :--- |
| Qwen3-Next 官方博客 | *Qwen3-Next: Towards Ultimate Training & Inference Efficiency* (2025-09) | [Qwen Blog: Qwen3-Next](https://qwen.ai/blog?id=4074cca80393150c248e508aa62983f9cb7d27cd) |
| Qwen3-Coder-Next 报告 | *Qwen3-Coder-Next Technical Report* (arXiv:2603.00729, 2026-02-28) | [arXiv:2603.00729](https://arxiv.org/abs/2603.00729) |
| 模型权重与配置文件 | `Qwen/Qwen3-Next-80B-A3B-Instruct` &amp; `Qwen/Qwen3-Coder-Next` | [HF: Qwen3-Next-80B](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct) · [HF: Coder-Next](https://huggingface.co/Qwen/Qwen3-Coder-Next) |
| 开源算子与推理栈 | `flash-linear-attention` / `causal-conv1d` / SGLang &amp; vLLM `qwen3_next_mtp` | [GitHub: FLA](https://github.com/fla-org/flash-linear-attention) |

---

## 1. 模型概览

`Qwen3-Next-80B-A3B` 于 2025 年 9 月发布，开启了 Qwen 家族向**“线性递归 + 全注意力 3:1 混合 + 极高稀疏 MoE”**转型的全新范式：用总训练成本的 **10%** 即在下游超越 `Qwen3-32B-Base`，在超过 32K 的上下文长度下实现 **10× 以上推理吞吐**，并在代码等基准追平 235B 旗舰（`README.md`）。随后的 `Qwen3-Coder-Next` 沿用完全一致的 80B/3B 骨干，以 `800K` 可执行工程任务训练成轻量本地编码智能体新标杆。

| 参数项 | Qwen3-Next-80B-A3B / Qwen3-Coder-Next | 来源依据 |
| :--- | :--- | :--- |
| 发布时间 | 2025-09（Next）；2026-02（Coder-Next） | 官方博客 / arXiv:2603.00729 |
| 总参数量 / 非嵌入参数 | **80 B**（精确核算 ~`79.7 B`）/ **79 B** | `README.md`, `config.json` |
| 单 Token 激活参数 | **3 B**（精确核算 ~`3.0–3.3 B`） | `README.md`, §1 |
| 层数与混合布局 | **`48` 层** = `12 × (3 × Gated DeltaNet → MoE + 1 × Gated Attention → MoE)` | `config.json`, `README.md` |
| Hidden Size (`d`) | `2048` | `config.json` |
| Gated DeltaNet 配置 | `16` QK Heads / `32` V Heads (`d_k = d_v = 128`, `conv_kernel = 4`) | `config.json` |
| Gated Attention 配置 | `16` Q Heads / `2` KV Heads (`d_h = 256`, `partial_rotary_factor = 0.25` 即 `64d` RoPE) | `config.json` |
| Experts (`极高稀疏 MoE`) | **`512` 路由专家 + `1` 共享专家**，每次激活 **`10` 路由 + `1` 共享** (`inter = 512`) | `config.json` |
| 归一化与稳定性 | **Zero-Centered RMSNorm** (`1 + w` + Weight Decay) + 多步 **MTP** | `README.md` |
| Context Length | 原生 **`262,144` (256K)**，推理可扩展至 **`1,010,000` (~1M)** | `config.json`, `README.md` |
| Vocabulary Size | `151,936`（Coder-Next 继承 Qwen3 词表） | `config.json` |

---

## 2. 模型架构

![Qwen3-Next-80B-A3B 层序、注意力状态与 MoE 张量流](/llms/diagrams/qwen/qwen3-next-hybrid.svg)

*图 1：3:1 周期性 Gated DeltaNet + Gated Attention 混合布局、GDN 擦除-写回状态递推、Zero-Centered RMSNorm 及高稀疏 512 专家 MoE 架构。依据 Qwen3-Next 官方模型卡与配置绘制，递推形式参见 Qwen3.8-Next 技术报告 §2.1.1（检索日期 `2026-12-03`）。 [官方模型卡的架构图](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct#model-overview) · [官方原始图片](https://qianwen-res.oss-accelerate.aliyuncs.com/Qwen3-Next/model_architecture.png)。*

### 2.1 3:1 混合注意力：Gated DeltaNet + Gated Attention

1. **为什么不用纯线性注意力或纯 SWA？** 纯线性递归受限于固定大小状态矩阵无法精确按内容检索任意历史孤立 Token；而全注意力 KV Cache 呈 $\mathcal{O}(L)$ 线性膨胀。将 **`3` 层 Gated DeltaNet 与 `1` 层 Gated Attention** 按 `3:1` 周期交织（48 层中 36 层 GDN + 12 层全注意力），既让 75% 的层维持常数级解码访存，又在每 4 层保留一次全局直达检索汇聚能力。
2. **Gated DeltaNet (GDN) 核心递推**：将每个注意力头视作快速权重键值联想记忆矩阵 $\mathbf{S}_t \in \mathbb{R}^{d_k \times d_v}$（`128×128`），先通过 `kernel=4` 短因果深度卷积注入局部偏置并对 $\mathbf{q}_t, \mathbf{k}_t$ 执行 **$\ell_2$ 归一化**（约束算子半径保稳定），再通过**衰减门** $\alpha_t \in (0,1)$ 与**写入门** $\beta_t \in (0,1)$ 执行擦除-写回递推（详见 `arXiv:2608.30320` 式 1–5）：

   $$
   \begin{aligned}
   \widetilde{\mathbf{S}}_{t-1} &= \alpha_t \mathbf{S}_{t-1} \\
   \mathbf{e}_t &= \mathbf{v}_t - \widetilde{\mathbf{S}}_{t-1}^{\top}\mathbf{k}_t \\
   \mathbf{S}_t &= \widetilde{\mathbf{S}}_{t-1} + \beta_t \mathbf{k}_t \mathbf{e}_t^{\top} \\
   \mathbf{y}_t &= \mathbf{S}_t^{\top}\mathbf{q}_t
   \end{aligned}
   $$

   其中写入残差 $\mathbf{e}_t$ 保证重复键仅修正差值而非像传统线性注意力一样无限累加外积；末尾对各头输出先做 **RMSNorm** 再乘以输出门控 $\operatorname{SiLU}(W_z\mathbf{x}_t)$ 投影回残差流。此处门控采用 SiLU，见 [Transformers v4.57.0 的 `Qwen3NextRMSNormGated.forward`](https://github.com/huggingface/transformers/blob/v4.57.0/src/transformers/models/qwen3_next/modeling_qwen3_next.py#L68-L83)（检索日期 2026-12-04）。
3. **Gated Softmax Attention（全局层）**：在 12 个全注意力层中应用高头维（`d_h = 256`）与 **Partial RoPE**（仅旋转 25% 即前 `64` 维），并在 Attention 输出端乘以可学习 Sigmoid 门控抑制 Attention Sink 与异常大激活。

### 2.2 极高稀疏 MoE 与 Zero-Centered RMSNorm

- **恢复共享专家并扩至 512 路由专家**：不同于 Qwen3-MoE（128 专家无共享），Qwen3-Next 将专家切细至 **`moe_intermediate_size = 512`**（路由 `512` 选 `10`）并重新加入 `1` 个共享专家，在总激活 FFN 比压低至 ~`2.2%` 的前提下保持细粒度知识容积。
- **Zero-Centered RMSNorm**：传统 RMSNorm 增益参数 $\gamma$ 初始化为 `1` 且常免除 Weight Decay，易在长周期中持续单调放大诱发数值漂移；Qwen3-Next 改用中心化形式 $y = \frac{x}{\operatorname{RMS}(x)} \odot (1 + w)$（$w$ 初始化为 `0` 并施加正常权重衰减），约束归一化增益幅度。

---

## 3. 参数量与状态显存核算

依据 `Qwen/Qwen3-Next-80B-A3B-Instruct/config.json` 精确核算：

| 组件 | 配置口径 | 参数量 / 显存占用 |
| :--- | :--- | :---: |
| Embedding + LM Head | `151,936 × 2048 × 2` (`tie=false`) | **`0.622 B`** |
| MoE FFN 全部 (48L) | `48 × (512×3×2048×512 + 3×2048×512 + 2048×512)` | **`77.51 B`** |
| **单 Token 激活 MoE (10+1)** | `48 × (11 × 3×2048×512 + 2048×512)` | **`1.71 B`** |
| Attention (36L GDN + 12L Attn) + MTP | 含 Conv1d、门控、Norm 及 1 层 MTP | **~`1.6 B`**（总计 **80 B** / 激活 **3 B**） |
| **Full-Attn BF16 KV Cache / Token** | `12` 个全注意力层 × `2`（K 与 V）× `2` KV 头 × `256` 维 × `2 B` | **`24.0 KiB / token`**（仅为 Qwen3-235B 的 `12.8%`） |
| **GDN 恒定状态显存 (FP32)** | `36L × 32 V_heads × 128 × 128 × 4 B` | **`72.00 MiB / 并发序列`**（**与序列长度无关**） |

---

## 4. 预训练与 Qwen3-Coder-Next 面向 Agent 的 Mid-Training

- **Qwen3-Next-80B-Base**：在 **`15 T`** tokens 上完成预训练并原生支持 `256K` 上下文。
- **Qwen3-Coder-Next 专项 Mid-Training（`arXiv:2603.00729` §3）**：从 `Qwen3-Next-80B-Base` 出发，采用自然数据为主 + 精确配比合成数据的原则在 **`262,144`** 上下文长度开展：
  1. **自然代码扩张**：支持编程语言从 92 门激增至 **`370` 门**；聚焦跨文件依赖，**仓库级（Repository-level）序列化数据扩至 ~`600B` tokens**，并从 GitHub PR 挖掘真实 Issue-Patch-上下文修复三元组；
  2. **结构化网页重构**：用 `Qwen3-Coder-480B-A35B-Instruct` 清洗改写 Common Crawl 技术文档（Table 1 显示 EvalPlus 从 `54.38 → 63.09`、MultiPL-E 从 `36.02 → 48.35`）；
  3. **多脚手架多轮合成 + Search-and-Replace FIM**：利用 `480B` 教师在 SWE-agent、Mini-SWE-agent、OpenHands、Claude-Code、Qwen-Code 等多个异构脚手架生成多轮轨迹（Figure 3 验证脚手架间迁移有限，必须混训多模板），并以 **Best-Fit Packing (BFP)** 避免跨文档幻觉，对高度重复的代码配置块做损失屏蔽（Loss Masking）。

---

## 5. 后训练：800K 可执行环境、多专家集成与格式无关工具调用（§2 &amp; §4）

以 `Qwen3-Coder-Next` 为代表展示了 Qwen3-Next 架构如何靠极限 Agentic 训练补足小激活参数瓶颈：
1. **双路构建 ~`800K` 可验证 Docker 任务（§2.1）**：
   - 从 GitHub PR 自动剥离 `buggy state + fix + test patch`，训练专门的环境构建 Agent 产出现实仓库 Docker 镜像并用 QA Agent 过滤可投机测试；
   - 基于 SWE-Smith/Rebench/Multi-SWE-RL 底座向 9+ 编程语言代码库主动注入可控语义 Bug，仅保留“原单测必失败且回退 Patch 必通过”的有效任务。
2. **多专家 SFT/RL 后再蒸馏融合（§4.2）**：在常规 SFT 后分别专精训练 **WebDev Expert**（接入 Playwright + Chromium + Vite 实时截图静态/动态 DOM 交互由 VLM 验收）与 **UX/CLI Expert**（在单批混用自然语言、JSON、`qwen3_coder` XML 及 Python/TS 多种工具调用格式防止格式过拟合），再整合进统一模型，仅靠 `3B` 激活参数即在 `SWE-Bench Pro` 等严苛代理测试中击败大一阶的竞品。

---

## 6. AI Infra：MegaFlow 云原生沙盒与原生 MTP 解码

- **MegaFlow 异步工作流系统（§2.2）**：基于阿里云 Kubernetes 与 Argo 构建，将每个 Agentic Task 拆为 `Rollout (Agent 容器与被测执行容器同 Pod 共置降延迟) → Eval → Post-process` 三阶段，支撑高并发多轮轨迹收集与大规模异步 RL。
- **推理加速与原生 MTP**：Gated DeltaNet 配合 `flash-linear-attention (FLA)` 与 `causal-conv1d` 避免手写低效循环；SGLang (`>=0.5.2`) 与 vLLM (`>=0.10.2`) 已直接内置 `NEXTN` / `qwen3_next_mtp` 投机解码支持，开启多步草拟可把单卡吞吐再推高一截。
