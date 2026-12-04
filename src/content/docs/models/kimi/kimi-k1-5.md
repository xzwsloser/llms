---
title: "Kimi k1.5 与 Moonlight：在线镜像下降 Long-CoT RL、Partial Rollouts 与 Muon 初验证"
description: "深度剖析月之暗面早期奠基工作 Kimi k1.5 (arXiv:2501.12599) 的 128K 极简强化学习配方、在线镜像下降、Length Penalty、Long2short 压缩及 Moonlight-16B Muon 优化器实验。"
sidebar:
  order: 1
---

> **资料检索日期**：`2026-12-03`  
> **官方定位与披露口径**：本报告基于官方论文 [`arXiv:2501.12599v4`](https://arxiv.org/abs/2501.12599) (`Kimi k1.5`) 以及官方开源小规模 Muon 先导模型 [`moonshotai/Moonlight-16B-A3B`](https://huggingface.co/moonshotai/Moonlight-16B-A3B) 的 `config.json` 与论文资料编写。**Kimi k1.5 主模型作为当时闭源 API 模型，其内部层数、总参数与 MoE/Dense 结构参数未公开，本文一律如实标注为 `未公开`**。

![Kimi 家族技术演进图](/llms/diagrams/kimi/kimi-evolution.svg)

图 1。图中左侧为 k1.5 的多模态强化学习与长短思维链节点。来源为 [Kimi k1.5 技术报告](https://arxiv.org/abs/2501.12599) 与本文其余各代报告。（资料检索日期 2026-12-03）。

---

## 1. 模型概览：k1.5（闭源推理里程碑）与 Moonlight-16B（开源 MoE+Muon 验证）

| 模型版本 | Kimi k1.5 (Long-CoT / Short-CoT) | Moonlight-16B-A3B (`moonshotai`) |
| :--- | :--- | :--- |
| **发布时间** | `2025-01` (`arXiv:2501.12599`) | `2025-02`（K2 Muon 配方先导开源） |
| **开源状态与结构** | 闭源多模态推理模型（内部结构细节 **`未公开`**） | 开源 MoE (`DeepseekV3ForCausalLM` 接口) |
| **总参数 / 激活参数** | **`未公开`** | `15.960B`（约 `16B`） / `2.915B`（约 `3B`） |
| **层数 $L$ / 隐维 $H$** | **`未公开`** | `27` (`1 Dense + 26 MoE`) / `2,048` |
| **注意力 / KV Cache** | **`未公开`** | **MLA (`16H`, $d_c=512, d_r=64$)** / **`30.38 KiB / tok`** |
| **MoE 专家设计** | **`未公开`** | `64 Routed + 2 Shared`, `Top-6` ($d_m=1408$) |
| **Context / Vocab** | **`128K`** RL 长上下文扩展 / **`未公开`** | `8,192` / `163,840` |
| **核心技术贡献** | 抛弃 MCTS/PRM 的 128K Long-CoT RL + Long2short | **Muon + 一致 RMS 缩放 + Weight Decay 2× 算力省耗** |

---

## 2. Kimi k1.5 核心 RL 算法与长上下文范式（`arXiv:2501.12599 §2`）

在 `o1` 发布引发 MCTS、过程奖励模型（PRM）和价值网络（Value Function）军备竞赛的背景下，`Kimi k1.5` 论文用系统实验证明：**只要配合足够长的上下文窗口（`128K`）与稳健的策略优化方法，纯语言自回归序列本身就能学会规划、反思与回溯，彻底抛弃显式搜索树与 PRM**。

### 2.1 在线镜像下降（Online Mirror Descent）极简 RL 目标（§2.3.2）

针对问题与参考答案 $(x,y^*)$，记 $\pi_i=\pi_{\theta_i}$ 为本轮参考策略，$(y,z)$ 为生成答案与推理轨迹。论文 §2.3.2 的 KL 正则化目标为：

$$
\begin{aligned}
\max_\theta\quad & \mathbb{E}_{(x,y^*)\sim\mathcal{D}}[J_\theta(x,y^*)],\\
J_\theta(x,y^*)
 &= \mathbb{E}_{(y,z)\sim\pi_\theta(\cdot\mid x)}[r(x,y,y^*)]
  - \tau D_{\mathrm{KL}}\bigl(\pi_\theta(\cdot\mid x)\,\|\,\pi_i(\cdot\mid x)\bigr).
\end{aligned}
$$

对于固定题目与参考答案，若允许策略在 $\pi_i$ 的支持上自由取值且 $\tau>0$，最优解为 $\pi^*(y,z\mid x)=\pi_i(y,z\mid x)\exp(r/\tau)/Z$。其中 $Z=\mathbb{E}_{\pi_i(\cdot\mid x)}[\exp(r/\tau)]$。在共同支持集上，取对数得到 $r-\tau\log Z=\tau\log(\pi^*/\pi_i)$。以参数化策略拟合该恒等式，得到论文的均方代理：

$$
\begin{aligned}
\delta_\theta(x,y,z,y^*)
  &= r(x,y,y^*)-\tau\log Z
     -\tau\log\frac{\pi_\theta(y,z\mid x)}{\pi_i(y,z\mid x)},\\
\mathcal{L}(\theta)
  &=\mathbb{E}_{(x,y^*)\sim\mathcal{D},\ (y,z)\sim\pi_i(\cdot\mid x)}
    \bigl[\delta_\theta(x,y,z,y^*)^2\bigr].
\end{aligned}
$$

其中实践中用组内采样均值 $\bar{r}$ 近似 $\tau\log Z$（在 $\tau\to\infty$ 下与一阶近似一致），仅需前向采样组均值作为基线即达成稳定的在线镜像下降更新。

### 2.2 防作弊提示词筛选与长度惩罚（Length Penalty, §2.1 & §2.3.3）

- **防猜题筛选（Easy-to-Hack Filtering）**：跳过选择题、判断题与难以自动验证的证明题；对常规问答要求无 CoT 模型连续试猜 $N=8$ 次，若命中任意一次直接剔除该题；采用 SFT 模型高温度 10 次采样通过率动态评估难度并执行课程采样与高错题优先采样；
- **长度奖励惩罚**：针对长 CoT 在简单题上无意义啰嗦的问题，对组内正确解答施加基于最短/最长长度的线性惩罚，而初期对错误解答仅施加适当软制约，引导模型将长思维链精确分配给高难推理。

### 2.3 Long2short 上下文压缩：把 Long-CoT 能力迁移到 Short-CoT（§2.4）

`k1.5` 开创性地提出四条 **Long2short** 路线，将长推理模型激活出的元认知模式压缩回短输出模型（`AIME` 短模式达 `60.8`、`MATH 500` 达 `94.6`，远超当时 `GPT-4o` / `Claude 3.5 Sonnet`）：
1. **Model Merging**：直接对 Long-CoT 与 Short-CoT 权重做线性加权融合；
2. **Shortest Rejection Sampling**：在 `k=8` 次正确推理轨迹中挑选最短路径做 SFT 精调；
3. **DPO**：把最短正确轨迹作为正例（$y_w$），把过长正确或错误轨迹作为负例（$y_l$）；
4. **Long2short RL**：在单独一段短程强化学习中施加更严苛的 **Length Penalty** 直接压缩冗余思维步。

### 2.4 基础设施：Partial Rollouts 与 Checkpoint Engine 前身（§2.6）

为消除 `128K` 极长轨迹拖垮整批同步采样，`k1.5` 引入 **Partial Rollouts**：当某批达到规定迭代长度或完成比例时，未终止的超长轨迹先被优雅截断并存入重放池，**下一轮继续从已生成的长前缀处无缝续写，避免从头重算几十 K 的前序推理**；同时通过 **同域混部（Hybrid Deployment）+ Checkpoint Engine** 高速在训练与推理引擎间切换显存分片。

---

## 3. Moonlight-16B-A3B：规模化验证 Muon（`config.json` 核算）

紧随 `k1.5` 之后，Moonshot AI 开源了 **`Moonlight-16B-A3B`**，精准验证了如何把仅用于小模型的 **Muon（Newton-Schulz 正交动量优化器）** 推向百亿 MoE 预训练：
- **架构规格**：直接兼容 DeepSeek-V3 接口（`27L`, `H=2048`, `MLA kv_lora=512, qk_rope=64`, `64 Routed + 2 Shared Top-6`），精确核算出总参数 **`15.960B`**、单 Token 激活 **`2.915B`**、BF16 KV Cache **`30.38 KiB / tok`**；
- **关键工程改造（成为 Kimi K2 底座配方）**：在标准 Muon 基础上补齐 **Weight Decay** 与 **Consistent Update RMS Scaling**（用 $0.2\sqrt{\max(n, m)}$ 对齐 AdamW 更新尺度），在同配置、同 Token 预算下仅需约 **一半训练算力（~50% FLOPs）** 即可达到同等验证损失。

---

## 4. 关键文献与官方索引

- **Kimi k1.5 Technical Report (arXiv:2501.12599)**: https://arxiv.org/abs/2501.12599
- **Moonlight-16B-A3B (Hugging Face)**: https://huggingface.co/moonshotai/Moonlight-16B-A3B
