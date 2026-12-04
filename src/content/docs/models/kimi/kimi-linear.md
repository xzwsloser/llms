---
title: "Kimi Linear (48B-A3B)：Kimi Delta Attention (KDA)、特化 DPLR 与 3:1 NoPE MLA 混布"
description: "深度解析月之暗面原生混合线性架构 Kimi Linear (arXiv:2510.26692) 的 KDA 通道遗忘门推导、特化 DPLR/UT 块并行加速，以及 1M 上下文提速 6.3x 的 3:1 NoPE MLA 混合设计。"
sidebar:
  order: 3
---

> **资料检索日期**：`2026-12-03`  
> **官方定位与代码区分**：本报告基于官方技术报告 [`arXiv:2510.26692v2`](https://arxiv.org/abs/2510.26692)、官方开源内核库 [`fla-org/flash-linear-attention` (`fla/ops/kda`)](https://github.com/fla-org/flash-linear-attention/tree/main/fla/ops/kda) 与 Hugging Face 仓库 [`moonshotai/Kimi-Linear-48B-A3B-Instruct`](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct) 的 `config.json` 编写。

![Kimi Linear 的层序、KDA 更新及 NoPE MLA 缓存](/llms/diagrams/kimi/kimi-linear-architecture.svg)

图 1。Kimi Linear-48B-A3B 的实际层序、KDA 单步状态更新与 NoPE MLA 缓存。依据 [技术报告图 3、§§3–4](https://arxiv.org/html/2510.26692v1#S3.F3) 和[官方模型配置](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct/blob/main/config.json) 绘制。（资料检索日期 2026-12-03）。

---

## 1. 模型概览：首次全面超越全注意力的高效混合基座

长期以来，线性注意力与 SSM 模型虽然具有恒定状态显存优势，但在短文本精密召回、长程 Needle 检索与强化学习测试时扩展上始终落后于稠密 Softmax Attention。**Kimi Linear (`48B Total / 3B Active`, `arXiv:2510.26692`)** 首次在同配置、同训练 Token 预算（`1.4T` 公平消融对比至 `5.7T` 完整预训练）下，以 **`3:1` 混布架构在所有评测场景全面反超全量 MLA 与混合 GDN-H**，同时在 `1M` 上下文将 KV Cache 压缩 75%、将单 Token 解码延迟（TPOT）加快 **`6.3×`**（`1.84 ms` vs `11.48 ms`）。

| 架构指标 | Kimi-Linear-48B-A3B | 对比说明 |
| :--- | :--- | :--- |
| **发布时间** | `2025-10` (`arXiv:2510.26692`) | 开源 KDA 算子、vLLM 集成与 Base/Instruct 权重 |
| **官方类名** | `KimiLinearForCausalLM` | 前 1 层 Dense + 26 层 MoE |
| **总参数 / 激活参数** | `48B` / `3B` Active (`MoE 总 47.31B / 激活 1.67B`) | 与 `Moonlight-16B` 同宽风格扩专家稀疏度至 32 |
| **层数 $L$ 与混布比例** | **`27` 层 = `20` KDA + `7` NoPE MLA** | 前 24 层为六组 `3:1`，末尾为 `2 KDA + 1 MLA`（按官方配置从 1 编号） |
| **Hidden Size / 词表** | `2,304` / `163,840` | `intermediate_size = 9,216` |
| **KDA 层配置** | `32` Heads, $d_h=128$, `ShortConv(k=4)` | **定长状态矩阵 `20.00 MiB / seq` (BF16)** |
| **MLA 全局层配置** | `32` Heads, $d_c=512$, `mla_use_nope=true` | **NoPE MLA 仅存 512 维潜向量 → `7.00 KiB / tok`** |
| **MoE 专家设计** | `256` Routed + `1` Shared, `Top-8` ($d_m=1024$) | Sigmoid 无辅助损失路由 (`scale=2.446`) |
| **Context Length** | **`1,048,576` (`1M`)** | MLA 使用 NoPE，1M 为模型配置上限 |

---

## 2. Kimi Delta Attention (KDA)：数学原理与特化 DPLR 加速

### 2.1 从 Gated DeltaNet 到通道级遗忘门（§2.2 & §3）

传统的 **Gated DeltaNet (GDN)** 为每个注意力头使用一个 **标量遗忘因子** $\alpha_t \in (0, 1)$，即所有键通道被迫按相同速度遗忘历史信息：

$$
\mathbf{S}_t=\alpha_t(\mathbf{I}-\beta_t\mathbf{k}_t\mathbf{k}_t^{\top})\mathbf{S}_{t-1}+\beta_t\mathbf{k}_t\mathbf{v}_t^{\top}.
$$

**KDA 的核心改进**在于将标量 $\alpha_t$ 细化为 **通道级（Channel-wise）对角衰减矩阵 $\operatorname{Diag}(\boldsymbol{\alpha}_t)$**（其中 $\boldsymbol{\alpha}_t \in (0,1)^{d_k}$ 由低秩线性层生成），先按维精确衰减历史记忆再执行 Delta 增量擦写：

$$
\begin{aligned}
\overline{\mathbf{S}}_{t-1}
  &=\operatorname{Diag}(\boldsymbol{\alpha}_t)\mathbf{S}_{t-1},\\
\mathbf{S}_t
  &=(\mathbf{I}-\beta_t\mathbf{k}_t\mathbf{k}_t^{\top})\overline{\mathbf{S}}_{t-1}
   +\beta_t\mathbf{k}_t\mathbf{v}_t^{\top},\\
\widetilde{\mathbf{o}}_t&=\mathbf{S}_t^{\top}\mathbf{q}_t.
\end{aligned}
$$

这里 $\mathbf{q}_t,\mathbf{k}_t\in\mathbb{R}^{d_k}$，$\mathbf{v}_t\in\mathbb{R}^{d_v}$，$\mathbf{S}_t\in\mathbb{R}^{d_k\times d_v}$，$\beta_t$ 是各头独立的标量。若记 $D_t=\operatorname{diag}(\boldsymbol{\alpha}_t)$，则状态转移的线性部分为 $D_t-\mathbf k_t(\beta_tD_t\mathbf k_t)^\top$。一般 DPLR 允许秩一项两侧使用独立向量；KDA 的两侧因子来自同一归一化键，右侧吸收了通道衰减。先衰减再擦除的次序由这一乘法结构决定。依据 [Kimi Linear §3、§3.1](https://arxiv.org/html/2510.26692v1#S3)（检索日期 2026-12-04）。

### 2.2 硬件友好的 WY / UT 块内并行与 `~100%` 算子提速（§3.1–§3.2）

在 Chunk 大小 $C$ 的并行化计算中，通用 DPLR 需要构造 4 个独立的二阶分块矩阵以避开连续矩阵求逆及浮点除法溢出，无法充分利用 GPU 半精度 Tensor Core。而 KDA 利用擦除项共享基础键向量的结构，将累积对角衰减矩阵记为 $\boldsymbol{\Gamma}_{[t]}^{1\to C}$（第 $r$ 行是 $\prod_{i=1}^r\boldsymbol{\alpha}_{[t]}^{(i)}$，乘法按元素执行），通过 **UT Transform** 构造伪值 $\widetilde{\mathbf{V}}_{[t]} = \mathbf{U}_{[t]} - \mathbf{W}_{[t]}\mathbf{S}_{[t]}$，其中 $\mathbf{S}_{[t]}$ 是入块状态，下面的除法按元素执行：

$$
\begin{aligned}
\mathbf{Q}' &= \boldsymbol{\Gamma}_{[t]}^{1\to C}\odot\mathbf{Q}_{[t]},\\
\mathbf{K}' &= \mathbf{K}_{[t]} / \boldsymbol{\Gamma}_{[t]}^{1\to C},\\
\mathbf{O}_{[t]} &= \underbrace{\mathbf{Q}'\mathbf{S}_{[t]}}_{\text{跨块状态读取}}
 + \underbrace{\operatorname{Tril}\bigl(\mathbf{Q}'(\mathbf{K}')^{\top}\bigr)\,\widetilde{\mathbf{V}}_{[t]}}_{\text{块内因果计算}}.
\end{aligned}
$$

由此 **将二阶分块矩阵乘法次数从 4 次砍半至 2 次，并直接省去额外 3 个大矩阵乘法**，使算子运行效率比通用 DPLR 提升 **约 `100%`**。

---

## 3. 架构细节消融：为何必须是 `3:1` + `Sigmoid Gate` + `NoPE MLA`？

`Kimi Linear` 论文 Table 1 & §5.2 给出了清晰的消融准则（均在 1.4T 公平对比与缩放实验下验证）：

1. **输出门激活：`Sigmoid` 远胜 `Swish` 与无门控**：
   - 无输出门验证 PPL 为 `5.67`；采用与 Qwen3-Next early GDN 类似的 `Swish` 门控恶化至 `5.81`；采用 **`Sigmoid` 低秩数据门控** ($\mathbf{W}_o [\sigma(\mathbf{W}_g^\uparrow\mathbf{W}_g^\downarrow \mathbf{x}_t)\odot\operatorname{RMSNorm}(\widetilde{\mathbf{o}}_t)]$) 达最佳 `5.65`；
2. **因果短卷积 (`ShortConv`, `k=4`)**：移除后验证 PPL 从 `5.65` 退化至 `5.70`；
3. **混布配比 `3:1` 是帕累托最优**：
   - `0:1` (纯 MLA)：验证 PPL `5.77`（最差）；
   - `1:1` (半混)：验证 PPL `5.66`，但长程 KV 压缩与解码延迟减半；
   - **`3:1` (`Kimi Linear`)**：验证 PPL **`5.65`（最低！）**；
   - `7:1` / `15:1`：分别退化至 `5.70` 与 `5.82`；
4. **为什么全局 MLA 层要彻底移除 RoPE (`mla_use_nope=true`)？**
   - 作者指出：若全局 MLA 保留显式 RoPE，会在“KDA 较弱的隐式位置衰减”与“MLA 强烈的显式短距相对相位偏置”之间产生冲突，令模型在常规阶段过度依赖 MLA 层的局部相位，一旦 Mid-Training 扩展至 `1M` 上下文时外推能力急剧受限；
   - **让 KDA 独自承担可学习的 recency-aware 位置归纳偏置，让 MLA 回归纯净的内容全图匹配（NoPE）**，不仅直接消除了任何 RoPE 调频（YaRN/ABF）的烦恼，还顺带省下 `qk_rope_head_dim` 缓存——成为后来 **`Kimi K3` 与 `GLM-5.3-Flash` 共同采纳的业界新标准**。

---

## 4. 缩放规律与核心实验数据（§5）

- **Scaling Law 提升 `1.16×`（Fig. 5）**：在 653M–1.7B Active 参数 MoE 缩放曲线拟合中，`Kimi Linear` ($2.2879\times C^{-0.0527}$) 相比全注意力 `MLA` ($2.3092\times C^{-0.0536}$) 取得 **`~1.16×`** 的等 Loss 算力效率领先；
- **综合基准全线反超（Fig. 1）**：在同训 `1.4T` Tokens 条件下，`MMLU-Pro (4K)` 获 **`51.0`**（对比 MLA `47.2`、GDN-H `47.9`）；`RULER (128K)` 获 **`84.3`**（对比 MLA `81.3`、GDN-H `80.5`）并取得 **`3.98×`** 实测加速；
- **1M 上下文吞吐（Fig. 1b）**：单 token 输出耗时仅 `1.84 ms`（MLA 为 `11.48 ms`，提速 **`6.3×`**），27 层全模型 KV Cache 仅 **`7.00 KiB / token`**（外加 `20.00 MiB` 恒定 KDA 状态矩阵），彻底扫清百万人次 RL 长程采样显存障碍。

---

## 5. 关键文献与官方资源索引

- **Kimi Linear Technical Report (arXiv:2510.26692)**: https://arxiv.org/abs/2510.26692
- **官方内核与仓库**: https://github.com/MoonshotAI/Kimi-Linear | https://github.com/fla-org/flash-linear-attention/tree/main/fla/ops/kda
- **Hugging Face 权重**: [`moonshotai/Kimi-Linear-48B-A3B-Instruct`](https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct)
