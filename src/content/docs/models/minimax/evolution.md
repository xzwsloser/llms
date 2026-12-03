---
title: "MiniMax 家族演进总结：从 7:1 闪电线注、CISPO 与全 GQA 回调到 MSA 块级稀疏"
description: "纵览稀宇科技 MiniMax 2025–2026 四代演进脉络，揭示其注意力架构从混合线注→回归全 GQA→块级稀疏 MSA 的深层工程与精度博弈，以及 CISPO 到 Forge/Self-Evolution 的 RL 系统升级。"
sidebar:
  order: 5
---

> **资料检索日期**：`2026-12-03`  
> **演进范围**：涵盖 `MiniMax-Text/VL-01` (`2501.08313`)、`MiniMax-M1` (`2506.13585`)、`MiniMax-M2 / M2.5 / M2.7` (`2605.26494`) 以及 `MiniMax-M3 / M3.1-Flash` (`2606.13392`)。

![MiniMax 家族注意力钟摆与强化学习演进图](/llms/diagrams/minimax/minimax-evolution.svg)

图 1。MiniMax 各代注意力与后训练方法的演进。来源为本文所列官方论文、模型卡与配置。（资料检索日期 2026-12-03）。

---

## 1. 四代技术参数与效率演进总览

| 模型系列 | 发布时间 | 总参 / 激活 | 注意力拓扑 | MoE 结构 | 上下文与量化/投机 | KV Cache (BF16) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **MiniMax-01** | `2025-01` | `456B / 45.9B` | **`70` Lightning + `10` GQA** (`7:1`) | `32E, Top-2` (`Global Router`) | `1M` 训 → `4M` 推 | `40.00 KiB` + `140 MiB` |
| **MiniMax-M1** | `2025-06` | `456B / 45.9B` | 同上 (`+7.5T` 推理续训) | 同上 | `1M` / `40K–80K` CoT | `40.00 KiB` + `140 MiB` |
| **MiniMax-M2~M2.7** | `2026.05–07` | `229.9B / 9.8B` | **`62L` 全层 GQA (`48Q/8KV`)** | `256E, Top-8` (`Bias Loss-Free`) | `192K–200K` / `3×` 复制 MTP | `248.00 KiB / tok` |
| **MiniMax-M3 / 3.1-Flash** | `2026.06–11` | `~428B / ~23B` | **`60L` 全层 MSA 块稀疏 (`b=128, k=16`)** | `128E + 1S, Top-4` (`swigluoai`) | `1M` / QAT + `7×MTP` → **DSpark** | `120.00 KiB/tok` (稀疏读 `≤2048`) |

---

## 2. 注意力选型“之”字形回归背后的真实工业逻辑

纵观全球主流模型实验室，MiniMax 是对高效注意力路线反思与转向最果断、公开消融最坦诚的代表：

1. **`MiniMax-01 → M1`：率先规模验证线性混合的长生成算力红利**  
   通过去除跨序列慢 `cumsum` 的 **Lightning Attention-2** 与通信独立于长度的 **LASP-2**，率先以 `456B` 规模打通 `1M–4M` 百万上下文和 `80K` 思维链推理，证明 100K 输出仅消耗 DeepSeek-R1 四分之一的 FLOPs；
2. **`M2 → M2.7`：为复杂 Agent 多跳检索与推理生态“止损回归全 GQA”**  
   M2 团队直面三项残酷工程现实——混合线注与 SWA 在超过 32K 的多跳检索上出现隐蔽掉点（如 `RULER 128K CWE` 暴跌 18 分）、常规评测基准失真、以及线注对 **Prefix Cache 复用 / 低比特量化 / 多步投机采样** 的生态不成熟——于是果断以 **`9.8B` 极小激活参数** 换回 62 层标准 GQA 保下真实 Agentic 精度上限；
3. **`M3 → M3.1-Flash`：借块级 MSA 在 GQA 兼容生态内根除 $O(N^2)$**  
   既不放弃 GQA 的精确局部回溯和 Prefix Cache/DSpark 生态，又借轻量 Index 分支（Exp-Free TopK + KV-Outer 反向聚合拼接瓦片）将 1M 长度实际算力打掉 **`28.4×`**，从而达成了“无损 + 全兼容 + 15× 解码加速”的终局统一。

---

## 3. 后训练体系：从 CISPO 到 Forge 再到 M2.7 Self-Evolution

1. **算法基石 `CISPO`**：发现传统 PPO/GRPO 的信赖域裁剪会封杀推理中概率极低的转折分叉词（`"Wait"`, `"However"`），首创仅对加了 `stop_gradient` 的重要性权重本身限幅的 **CISPO**，使所有 Token 保留完整方向梯度并加速收敛 `2×`（并沿用至整个 M2 异步大集群）；
2. **`Forge` 三端解耦异步平台**：用 Gateway + Data Pool 屏蔽 Agent 脚手架异构性（白盒/黑盒统训），通过 **Windowed FIFO** 消化分钟至小时级轨迹方差、**Prefix Tree Merging** 合并反向传播重算，并以 **完成时长激励 $r^{\text{speed}}$** 训练出懂得主动并发拆分子任务的代理策略；
3. **`M2.7` 早期自我进化（Self-Evolution）**：把推理模型直接投入自身研发闭环，自主排查失败训练作业与自我改写 Agent Scaffold，加速模型代际演化飞轮。
