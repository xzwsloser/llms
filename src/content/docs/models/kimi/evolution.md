---
title: "Kimi 家族演进总结：从 k1.5 极简强化学习到 2.8T 三维混布 Kimi K3 / K3.1-Pro"
description: "全景梳理月之暗面 2025–2026 年的技术演化路线，横向对照架构、KV Cache、优化器（Muon/MuonClip/Per-Head Muon）、分布式 MoE 与后训练 MOPD 的演进逻辑。"
sidebar:
  order: 5
---

> **资料检索日期**：`2026-12-03`  
> **演进范围**：涵盖 `Kimi k1.5` (`2501.12599`)、`Moonlight-16B`、`Kimi K2` (`2507.20534`)、`Kimi Linear` (`2510.26692`)、`Kimi K2.5–2.7 Code` (`2602.02276`) 及 `Kimi K3 / K3.1-Pro` (`2607.24653`)。

![Kimi 家族技术演进图](/llms/diagrams/kimi/kimi-evolution.svg)

图 1。Kimi 各代注意力、专家与训练方法。来源为本文各代官方报告与公开配置。（资料检索日期 2026-12-03）。

---

## 1. 五代演化主脉络与核心范式跃迁

| 代际代表模型 | 发布时间 | 总参 / 激活 | 注意力与残差主干 | MoE 与激活创新 | 预训练 / 优化器 | KV / 状态开销 (BF16) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Kimi k1.5** | `2025-01` | `未公开` | `未公开`（128K Long-CoT） | `未公开` | 在线镜像下降 OMD + Partial Rollout | `未公开` |
| **Moonlight-16B** | `2025-02` | `15.96B` / `2.91B` | `27L` MLA (`16H`) | `64E + 2S`, `Top-6` | Muon + 一致 RMS 缩放 | `30.38 KiB/tok` |
| **Kimi K2 / Thinking** | `2025-07/11` | `1.04T` / `32.6B` | `61L` MLA (**`64H`**, `d_c=512`) | `384E + 1S`, `Top-8` (`Sparsity=48`) | `15.5T` + 知识改写 + **MuonClip** | `68.62 KiB/tok` |
| **Kimi Linear 48B** | `2025-10` | `48B` / `3B` | `20 KDA + 7 NoPE MLA` (`3:1`) | `256E + 1S`, `Top-8` | 特化 DPLR 提速 `~100%` | `7.00 KiB` + `20 MiB` |
| **K2.5 / K2.6 / K2.7** | `2026.01–06` | `1T` / `32B` (+400M ViT) | 同 K2 + `MoonViT` | 同 K2 + Agent Swarm (300 代理) | `+15T` 多模态续训 + INT4 QAT | `68.62 KiB/tok` |
| **Kimi K3** | `2026-07` | **`2.8T` / `104B`** | `69 KDA + 24 Gated MLA` + **Block AttnRes** | **LatentMoE (`896E+2S`, `Top-16`) + SiTU-GLU + QB** | **Per-Head Muon** + MoonViT-V2(从零) | `24.00 KiB` + `207 MiB` |
| **Kimi K3.1-Pro** | `2026-11` | **`2.8T` / `104B`** | **`69 KDA + 24 Gated DSA (NoPE)`** + AttnRes | 同 K3（`MXFP4/8` QAT） | 联合百域大规模 RL | `24.00 KiB` + `207 MiB` + 稀疏检索 |

---

## 2. 月之暗面四大技术体系提炼

### 2.1 优化器演进：把 Muon 推向万亿与 3T 多头独立正交时代

1. **Moonlight（验证一致 RMS 尺度）**：发现朴素 Muon 在不同张量纵横比下学习步长失配，加入 Weight Decay 与 $0.2\sqrt{\max(n, m)}$ RMS 对齐，实现相对 AdamW `2×` 算力效率；
2. **Kimi K2（MuonClip / 逐头不对称 QK-Clip）**：突破 MLA 无法用 QK-Norm 的物理约束，按头监控 $S_{\max}^{(h)}$ 并对私有 $\mathbf{W}_{\mathrm{qc}}^{(h)},\mathbf{W}_{\mathrm{kc}}^{(h)}$ 施加 $\sqrt{\gamma_h}$、私有 $\mathbf{W}_{\mathrm{qr}}^{(h)}$ 施加 $\gamma_h$ 而豁免共享 $\mathbf{k}^R$，保障 `15.5T` 训练全程零尖峰；
3. **Kimi K3（Per-Head Muon + P2P 通信）**：将注意力矩阵的 Newton-Schulz 分解彻底切分为按 Head 独立的细矩阵（既防止大梯度头吞并小头方向，又顺带减小了矩阵乘尺寸），配合分布式 **P2P 拉取** 取代全卡 All-Gather，撑起 `2.8T` 高稳态训练。

### 2.2 序列混合架构：从 64H MLA 到 3:1 KDA + NoPE Gated MLA/DSA

月之暗面始终围绕 **“1M 长程推理下的计算与显存经济学”** 优化注意力：
- **K2 砍半注意力头（128H → 64H）**：在 `128K` 下减少 `83%` 注意力 FLOPs；
- **Kimi Linear 证明 3:1 + NoPE 反超全注意**：用通道级对角衰减 $\operatorname{Diag}(\bm{\alpha}_t)$ + 特化 DPLR（$\mathbf{a}=\mathbf{b}=\mathbf{k}$）+ Sigmoid 输出门构建 `KDA`，承担隐式位置建模，同时把定期介入的 `MLA` 彻底脱去 RoPE (`NoPE`)，实现了从“勉强追平”到“全面反超 + 1M 提速 `6.3×`”；
- **K3 → K3.1-Pro 完整闭环**：先以下界 Sigmoid 衰减 ($g_{\min}=-5$) 对齐 Tensor Core 并在全秩输出门下将线性比例扩展至 `93L (69+24)`；随后 `K3.1-Pro` 更将余下的 24 层全局 Gated MLA 一举升级为 **Gated DSA 稀疏注意力**，兼享线性 RNN 的恒定历史记忆与稀疏全注意的百万级精密查找。

### 2.3 深度与宽度扩展：“Block AttnRes + Stable LatentMoE”打破边际递减

在深度达到 93 层、总参推高到 2.8T（896 专家）时，K3 没有墨守传统残差与标准 MoE，而是：
- 用 **Block AttnRes (`block_size=12`)** 给每层开启跨越前序摘要块的选择性注意力通道（解决 PreNorm 稀释，$1.25\times$ 算力效率）；
- 用 **Normalized LatentMoE ($\ell=3584$) + `SiTU-GLU` + Quantile Balancing + MoonEP** 在通讯与显存减半的情况下稳住 56 倍高稀疏度，最终叠加出相对上一代万亿模型 **`2.5×` 的总体缩放效率跃升**。

### 2.4 强化学习基础设施演进：围绕“长尾吞吐 + 策略融合 + 部署一致”

从 `k1.5` 的 **Partial Rollout**（跨迭代断点续写长 CoT），到 `K2` 开源 **`checkpoint-engine`**（30 秒内全群暴力广播切换万亿参数），再到 `K3` 的 **9 专家 MOPD（多教师在策略蒸馏）+ 全链路 MXFP4/8 QAT + EAGLE-3 多层特征融合 MTP 投机解码**，Kimi 建立了一套从预训练量化对齐直到百万并发沙盒服务的完整工程链路。
