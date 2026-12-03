---
title: "七大家族全维度横向对比分析"
description: "系统性横向对照 Qwen、DeepSeek、GLM、Kimi、MiniMax、GPT 与 Llama 最新旗舰与里程碑型号的架构、参数、KV Cache、预训练、后训练与 AI Infra 指标"
sidebar:
  order: 5
---

> **资料检索日期**：`2026-12-03`  
> **对照准则**：所有参数量、KV Cache 占用、训练 Token 数与算力数据均严格区分“实测/官方公布（来自 `config.json` / 官方技术报告 / `calc_params.py` 核算）”与“闭源未披露（明确标为 **`未公开`**）”。

---

## 一、七大家族最新代表旗舰全景总表

| 家族 | 最新代表型号 | 发布日期 | 开源状态 | 总参数 / 激活参数 | 注意力与位置编码 | FFN / MoE 拓扑 | 上下文 / 预训练 Token | 主 KV 增量（标精度）及定长状态 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **DeepSeek** | **DeepSeek-V4.1-Flash** | `2026-09` | 开源权重 | `552B` 骨干 + `196B` Engram / **`8B` Prefill · `16B` Decode** | `CED (20+20)` + `CSA2` 跨层共享 + Post-RoPE FP4 Main KV | MoE + `196B` Engram 条件记忆 | `1M` · **`45T`** | **`890 B/tok`** *(官方量化全局 HBM KV；FP8 SWA 另计)* |
| **DeepSeek** | **DeepSeek-V3 / R1** | `2024.12 / 25.01` | **MIT** | `671.03B` (`682.64B` V3 w/MTP) / **`37.55B`** | `61L` MLA ($d_c=512, d_R=64$) | `256E/8A + 1S` (Aux-Loss-Free) | `128K` · `14.8T` *(R1 沿用 V3)* | `68.62 KiB/tok` BF16 (`70,272 B`) |
| **Qwen** | **Qwen3.8-2.4T-A95B** | `2026-11` | 开源权重 | `2.4T` / **`95B`** | `92L` (`3:1` GDN + Gated Attn, 25% Partial RoPE) | 细粒度 MoE (`248,320` 词表) | 原生 `262,144` → 扩 `1,010,000` *(训练量未公开)* | `92.00 KiB/tok` BF16 + **`552 MiB/seq` FP32 GDN 状态** |
| **Qwen** | **Qwen3.8-Flash-Next** | `2026-08 报告 / 11 权重` | 开源 | `125B` 骨干 + `51B` N-gram (+`4B` MTP) / **`6B`** | `3:1` GDN + **QSA 微块稀疏** | 高稀疏 MoE + Host N-gram | `262,144` → `1M` *(约前代 `1/3` 训练量)* | `24.00 KiB/tok` BF16 + **`108 MiB/seq` FP32 状态** *(QSA 读 ≤2048，索引缓存另计)* |
| **Qwen** | **Qwen4-Max** | `2026-11` | **闭源 API** | `未公开` *(尚无官方独立完整技术卡，报道称 ~2.4T/71B)* | `未公开` *(暂不作为已核实生产断言)* | `未公开` | 官方 `1M` 产品规格 / `未公开`训练量 | `未公开` |
| **GLM** | **GLM-5.3-Flash** | `2026-09` | 开源权重 | `320B` / **`18B`** | `45L` **`3:1` KDA + NoPE DSA** | MoE + `mHC (×4)` + 24L ViT | `1,048,576` (`1M`) · **`30T`** | **`11.00 KiB/tok`** BF16 + `68 MiB/seq` 线性矩阵载荷 |
| **GLM** | **GLM-5.4** | `2026-11` | **闭源/半开放** | `GLM-5 基座 ~750B` *(5.4 精确总参/激活未公开)* | 全局共享 KV + 局部 SWA | **Loop Transformer** (`106` 等效深度) | `1,048,576` (`128K` 输出) · 沿用基座*(增量未公开)* | 全局共享 + 局部 SWA *(具体字节数未公开)* |
| **Kimi** | **Kimi K3.1-Pro** *(基于 K3)* | `2026-11` | 开源/Open | **`2.8T` / `104B`** | `93L` (**`69 KDA + 24 Gated DSA NoPE`**) | `896E/16A + 2S` **LatentMoE** + `Block AttnRes` | `1,048,576` (`1M`) · *精准 Token 数未公开* | **`24.00 KiB/tok`** BF16 + `207 MiB/seq` KDA 载荷 *(+稀疏索引)* |
| **MiniMax** | **MiniMax-M3 / M3.1-Flash** | `2026 年中–11` | 开源权重 | 官方约 `428B / ~23B` *(文本 cfg 核算 `425.95B / 25.74B`)* | `60L` 全层 GQA + **MSA 块级稀疏 (`b=128, k=16`)** | `128E/4A + 1S` (`Clamped SwiGLU`) + `7×MTP` | **`1,048,576` (`1M`)** · *精确 Token 数未公开* | `120.00 KiB/tok` BF16 *(每层稀疏读 ≤2048，索引缓存另计)* |
| **GPT** | **gpt-oss-120b / 20b** | `2025-08` | **Apache 2.0** | `116.83B / 5.13B` *(20b: `20.91B / 3.61B`)* | `1:1` 交替 SWA-128 + Full GQA-8 + **Sinks** | `128E/4A` (`32E/4A`) MXFP4 MoE | `131,072` · *万亿量级（详数未公开）* | `120b`: `36.00 KiB/tok` + `4.5 MiB` SWA；`20b`: `24.00 KiB/tok` + `3 MiB` SWA (BF16) |
| **GPT** | **GPT-6 Astra / 6.2** | `2026.09–11` | **闭源旗舰** | **`未公开`** | **`未公开`** | **`未公开`** | `未公开` | **`未公开`** |
| **Llama** | **Llama 4 Scout / Maverick** | `2025-04` | Llama 4 协议 | Scout `109B/17B` · Maverick `402B/17B` | **iRoPE (`3:1` Chunk-8K RoPE + 全局 NoPE 温度缩放)** | `Top-1 + 1S` (`16E` / `128E` 交替 Dense) | **`10M`** (`~40T`) / `1M` (`~22T`) | 全量 `192 KiB/t`；仅 12 全局层 **`48 KiB/t`** + 36 块层 `≤1,152 MiB/seq` (BF16) |
| **Llama/MSL** | **Muse Glimmer-30B** *(Spark 蒸馏)* | `2026-08` | **Apache 2.0** | `29.6B / 29.6B` *(含 `1.8B` ViT；文本骨干 `27.85B`)* | `52L` **`3:1` SWA-2048 + Full NoPE (Gated GQA 16:1)** | Dense + **DFlash 5L 块扩散投机** | `131,072+` · *蒸馏数据未公开* | **`13.00 KiB/tok`** BF16 + `78 MiB/seq` SWA |

> **主 KV 与状态统计口径说明**：表内“主 KV 增量及定长状态”均指**单序列主注意力数据载荷**，已排除索引器（Indexer）缓存、短卷积（ShortConv）状态、分页分配碎片及后端运行时开销；同时 `68 MiB`（GLM-5.3-Flash）与 `207 MiB`（Kimi K3.1-Pro）为按 BF16（2 B）计算的 KDA 递归矩阵载荷（实际部署精度随内核后端而异），而 Qwen3.8 系列已按官方与配置明确标注为 `FP32` GDN 矩阵状态载荷（如 $69 \times 128 \times 128^2 \times 4\text{ B} = 552\text{ MiB/seq}$）。

---

## 二、五大关键维度横向决策树与取舍剖析

### 2.1 长上下文效率路线三分天下

截至 2026 年底，面对 `128K–10M` 上下文推理与 KV 内存墙，七大家族分化出三种截然不同的工程哲学：

1. **路线 A — 极度压低物理注意力维数 + 内容稀疏检索（DeepSeek / MiniMax-M3）**：
   - 保留 100% Softmax 注意力语义完整性，避免线性 RNN 在 32K~128K 超长程多跳召回（Needle/RepoQA）上的潜在衰变；
   - DeepSeek 从 `MLA`（降维）→ `DSA`（降计算长度）→ `CED + CSA2`（降 KV 物理存储层数 + Post-RoPE FP4 存储）将全球量化 HBM KV 压至 **`890 B/token`**；MiniMax-M2 验证线性混合短板后“止损回归全 GQA”，再在 M3 引入 **MSA 块级索引（Exp-Free TopK + KV-Outer）**：MSA 论文在 `109B` 对照实验于 `1M` 长度实测减少 **`28.4×` 注意力计算量**，M3 产品模型卡相对 M2 在 `1M` 上下文实现 **`9×` Prefill 加速与 `15×` Decode 加速**。
2. **路线 B — 3:1 异构线性混合（Qwen3.5/3.8 / Kimi Linear &amp; K3 / GLM-5.3-Flash）**：
   - 将 **75%** 的层彻底替换为 $\mathcal{O}(d^2)$ 固定大小的线性递归矩阵状态（`GDN` 或通道对角遗忘门 `KDA`），仅留 **25%** 的全局注意力层；
   - **全局层位置编码的精细分化**：Kimi（`Kimi Linear` / `K3` / `K3.1-Pro`）、`GLM-5.3-Flash`（全局 NoPE DSA）、Meta（`Llama 4` / `Muse Glimmer`）在周期性全局全注意力层彻底去除旋转位置编码（**NoPE**），而 `Qwen3-Next` 与 `Qwen3.8-2.4T` 则在 25% 全局 Gated Attention 层保留了 **25% Partial RoPE**（见官方 `config.json`）。各家的共性是用混合局部层承担位置偏置或近距记忆，让少量全局层专职跨百万距离检索。
3. **路线 C — 固定小窗 SWA 极简工程派（OpenAI `gpt-oss` / Meta `Muse Glimmer-30B`）**：
   - 不改写复杂核函数、不维护 RNN 状态机，直接使用硬件支持最成熟的 `Sliding Window Attention (SWA-128 或 2048)` 交替全局 GQA（+ `Attention Sinks` 吸收闲置权重），确保开源模型能够在 llama.cpp / vLLM / 消费级显卡上零改造部署。

---

### 2.2 稀疏率、激活密度与参数边界的跨代收敛

观察各家开源旗舰的总参 / 激活比演进：
- **2024 年早期 MoE**：DeepSeek-V2（论文口径 `236B / 21B`，约 `8.9%`；按 `calc_params.py` 配置核算 `235.74B / 21.38B`，约 `9.1%`）；Mixtral-8x7B（`47B / 13B`，约 `27%`）；
- **2025–2026 年主流极限稀疏 MoE**：
  - `DeepSeek-V3`: `37.55B / 671.03B ≈ 5.6%`；`DeepSeek-V4.1-Flash Decode`: `16B / 552B ≈ 2.9%`（Prefill 仅 `1.45%`）；
  - `Kimi K2`: `32.6B / 1.04T ≈ 3.1%`；`Kimi K3`: `104B / 2.8T ≈ 3.7%`；
  - `Qwen3.8-2.4T-A95B`: `95B / 2.4T ≈ 3.96%`；`Qwen3-Next`: `3B / 80B ≈ 3.75%`；
  - `MiniMax-M2`: `9.8B / 229.9B ≈ 4.26%`；`Llama 4 Maverick`: `17B / 400B ≈ 4.25%`；
  - `GLM-5`: `40B / 744B ≈ 5.4%`。
- **规律总结**：前沿大模型已普遍收敛到 **`3%~5.6%` 的极致稀疏激活区间**；同时伴随总参数向 `2T–3T` 扩张，**条件查表记忆外置化**（DeepSeek-V4.1 `196B Engram`、Qwen3.8-Flash-Next `51B N-gram 表`）成为将“死知识存储”与“昂贵计算主干”解耦的统一新方向。

---

### 2.3 预训练与优化器：从 AdamW 走向二阶正交化 Muon + 合成改写

| 家族 | 家族代表预训练规模 *(口径按原报告标注)* | 核心优化器演进 | 数据工程与稳态创新 |
| :--- | :--- | :--- | :--- |
| **DeepSeek** | `14.8T` (`V3`) → `45T` (`V4.1-Flash`) | AdamW (`V3`) → **10 步 Muon (`V4`)** → **Head-wise Muon + Sinkhorn-Balanced (`V4.1`)** | 多模态平衡混训、FP8/FP4 原生与 QAT |
| **Qwen** | `36T` (`Qwen3`)；`Flash-Next` 约前代 `1/3` *(3.8-2.4T 详数未公开)* | AdamW → **Polar Express Muon + Canzona (`3.8-Flash-Next`)** | 3 阶段配比 + 取消 Batch Warmup 9× FLOPs 增益 |
| **GLM** | `28.5T` (`GLM-5`) → `30T` (`5.3-Flash`) | AdamW → **Muon (`4.5`)** → **Muon Split (`GLM-5`)** | World Knowledge 分类器 + Issue-PR 仓库长序列拼接 |
| **Kimi** | `15.5T` (`K2`) + `15T` (`K2.5` 续训) *(K3 详数未公开)* | **Muon (`Moonlight`)** → **MuonClip (`K2`)** → **Per-Head Muon (`K3`)** | 知识分块多样改写 (`SimpleQA` 28.94%) + SwallowMath |
| **MiniMax** | `29.2T` (`M2`: `19.9T+9.3T`) *(M3 详数未公开)* | AdamW (M1/M2 大尺度稳定调参) | 块级 MSA 百万窗预训练（未披露精确全比标注 `未公开`） |
| **Llama** | **`~40T`** (`Scout`) / `~22T` (`Maverick`) | AdamW + **MetaP** 超参迁移 + 原生 FP8 | `200` 语种 Early Fusion + `Maverick` 与 `Behemoth` 在线协同蒸馏 |
| **GPT** | `300B` (`GPT-3`) / 万亿量级 (`gpt-oss` 精确值 `未公开`；120b 约 `210万` H100 小时) | Adam / 其余 `未公开` | `GPT-4` $1/10000$ 可预测缩放；`gpt-oss` 复用 GPT-4o CBRN 过滤 |

---

## 三、选型指南与未来技术风向（2027 展望）

1. **端侧与单卡本地 Agent 选型（24GB–80GB VRAM）**：
   - `24GB` 消费级单卡**视觉+工具代理**：`Muse Glimmer-30B`（`K-Quant-17GB` + `DFlash` 3.1× = `233.4 tok/s`）；
   - `16GB` **纯文本本地工具代理**：`gpt-oss-20b`（`12.8 GiB` MXFP4，text-only，原生 Python/Browser 调用）；
   - `80GB` 企业级单卡全能高推理：`gpt-oss-120b`（`60.8 GiB` MXFP4）、`Qwen3-Next` 中量级 MoE 或 `GLM-4.7-Flash`（`29.9B` MLA）。
2. **数据中心旗舰吞吐与超长百万上下文服务**：
   - 追求极限推理单价与 1M 长文吞吐：**DeepSeek-V4.1-Flash**（`890 B/tok` 量化全球 HBM KV + EPD 分离）、**GLM-5.3-Flash**（`11 KiB/tok` + KDA/NoPE DSA）、**MiniMax-M3.1-Flash**（M3 相对 M2 实现 `9×` prefill / `15×` decode + DSpark）；
   - 追求极高单模型能力天花板与多领域编码/科学探索：**Kimi K3.1-Pro**（`2.8T` KDA+DSA+LatentMoE）、**Qwen3.8-2.4T-A95B**（开源）与 **Qwen4-Max**（闭源）、**GLM-5.4**（Loop Transformer）；以及闭源云端体系下的 **GPT-6.2 Astra / Sol**。
3. **跨向 2027 的四大技术焦点**：
   - **Test-Time Compute × Loop 隐式计算融合**：用可动态循环层深（如 `GLM-5.4`）把部分冗长显式 CoT Tokens 压缩进潜空间循环步；
   - **原生 4-bit 闭环（MXFP4 QAT 训练-RL-推理一体化）**：消除 RL Rollout（vLLM/SGLang）与 Backward Update 之间的量化分布漂移；
   - **非易失存算分层（Host RAM / SSD + N-gram/Engram + SWA Replay）**：把低频世界知识从 HBM 迁出至 CPU 内存与高速 NVMe；
   - **自我改进（Self-Evolution）与可信治理**：如何在 `M2.7` / `GPT-6.2 Astra` 展现自动化改进研发流水线与 Critical 级网安能力的同时，保持思维链可监控性（CoT Monitorability）与安全约束边界。
