---
title: "MiniMax-M2 至 M2.7：为什么回归全 GQA、Forge 异步 RL 与 M2.7 自我进化"
description: "剖析 MiniMax-M2 系列 (arXiv:2605.26494) 的 229.9B/9.8B 极限小激活设计、放弃混合线注/SWA 重回全 GQA 的消融证据、复制初始化 3×MTP、Forge 解耦 RL 系统与 M2.7 Self-Evolution。"
sidebar:
  order: 3
---

> **资料检索日期**：`2026-12-03`  
> **官方定位与代码区分**：本报告依据官方技术报告 [`arXiv:2605.26494v2`](https://arxiv.org/abs/2605.26494) (`The MiniMax-M2 Series`) 及 Hugging Face 官方 [`MiniMaxAI/MiniMax-M2`](https://huggingface.co/MiniMaxAI/MiniMax-M2)、`MiniMax-M2.5`、`MiniMax-M2.7` 的 `config.json` 编写；论文标称 `229.9B / 9.8B` 激活，`config.json` 文本主干精算为 `228.689B / 11.030B`。

![MiniMax CISPO 算法核心思想与 M2 Forge 智能体强化学习系统](/llms/diagrams/minimax/minimax-m1-cispo.svg)

图 1。右侧为 M2 Forge 的交互、训练与更新流程，左侧给出 CISPO 算法背景。来源为 MiniMax-M2 Forge 技术报告与 MiniMax-M1 §3.1。（资料检索日期 2026-12-03）。

---

## 1. 系列定位：“Mini Activations, Max Real-World Intelligence”

经历了 `01/M1` 的 `456B/45.9B` 线性混合实验后，2026 年 MiniMax 推出面向真实世界软件工程与高并发办公代理的 **`M2 → M2.5 → M2.7`** 家族：把每 Token 激活压缩至仅 **`9.8B`**（总参 `229.9B`），并出人意料地在 **62 层中全量回归标准 Full GQA Attention（`48Q / 8KV`）**。

| 核心规格 | MiniMax-M2 | MiniMax-M2.5 / M2.7 |
| :--- | :--- | :--- |
| **发布与迭代节奏** | `2026-05` 论文系列起点 | `M2.5` 强化代理能力 / **`M2.7` (2026-07)** 引入自演化 |
| **总参 / 激活（论文 / cfg）** | `229.9B / 9.8B` (`228.69B / 11.03B`) | 同一 `MiniMaxM2ForCausalLM` 底座 |
| **层数 $L$ / 隐维 $H$** | `62` (`attn_type_list=[1]*62`, **全 GQA**) / `3,072` | 同左 |
| **Attention & Norm** | `48Q / 8KV` ($d_h=128$), `per_layer QK-Norm`, `rotary=64` | `rope_theta=5,000,000`, FP8-E4M3 分块量化 |
| **MoE 专家设计** | `256` 细粒度路由专家, `Top-8` ($d_m=1536$, 无单独 Shared) | Sigmoid 无辅助损失偏置路由 |
| **MTP 投机模块** | Pretrain `1` 层 → CPT **复制扩至 `3` 层** (`num_mtp_modules=3`) | 与主模型联合微调防表征震荡 |
| **Context / 预训练语料** | `192K` (`196,608`) / **`29.2T`** (`19.9T` 恒定 + `9.3T` 退火) | `M2.7` 扩展至 `204,800` (`200K`) |
| **BF16 KV Cache** | `248.00 KiB / tok` (`62 × 2 × 8 × 128 × 2B`) | 支撑大规模白/黑盒生产调度与前缀树缓存 |

---

## 2. 核心决策深挖：M2 为何暂时放弃线性混布与 SWA？

在 `arXiv:2605.26494 §2.2.2`（Table 2 & Table 3），MiniMax 罕见且坦诚地公开了从 `MiniMax-Text-01` 撤回全量 GQA 注意力的系统性一线证据：

1. **短基准/代理指标失真（Evaluation Difficulty）**：早期小规模混合线注在 `MMLU`、`MATH`、`LongBench` 上能轻易追平，但在真正复杂的 **多跳推理与百步级 Agent 工具协同** 中，精度落差随着规模与任务复杂度急剧暴露；
2. **混合 SWA 在 `32K+` 处出现系统性崩塌（Table 2）**：团队斥资数万亿 Token 实验了各比例 SWA 混布、Sink Token 与诱导演算机制，结果显示短距任务持平甚至反超，但 **超过 `32K` 上下文的多跳检索任务显著劣于全注意力**：
   - `RULER 128K CWE`：`90.0` (Full) vs `72.0` (w/ SWA, 暴跌 `-18.0`!)；
   - `MTOB e-k ChrF`：`44.8` vs `27.2`；`SWE-verified` (SFT 后)：`54.7` vs `50.2`；
3. **推理与系统生态短板（Infrastructure Gap）**：线注对低精度状态压缩更敏感，且在当时的 `Prefix Caching`（前缀共享缓存）与 `Multi-Step Speculative Decoding`（多步投机验证）基础设施上远不如全 GQA 成熟。于是 M2 果断先用全 GQA + **`9.8B` 极致小激活** 保下线与推理吞吐，同时暗中研发下一代既全兼容 GQA 生态又解决 $O(N^2)$ 的 **MSA 块级稀疏注意力（M3 登场）**。

---

## 3. 复制扩展 3-Step MTP（§2.3）与 29.2T 预训练

- **Copy-Initialization 3-MTP**：预训练阶段仅挂载 1 层 MTP（初始损失权重 `0.3` 退火至 `0.1`）；在 **9.3T 退火/长上下文阶段** 直接通过 **权重复制把 MTP 扩展为 3 层**，先短期冻结主干稳住 MTP，再联合微调全网（消融证明一直冻结主干收敛质量显著更差）；
- **预训练配方**：`19.9T` 恒定高比代码/数学/STEM + `9.3T` 混合短长文本退火（`8K → 32K → 192K`，含仓库代码拼接与长 PDF）。

---

## 4. 后训练数据管道与 Forge Agent-Native RL（§4–§7）

### 4.1 三大可验证编码与 Cowork 管道（§4.1–§4.2）

- **SWE-Scaling（10+ 门语言）**：自动化 Agent 循环解决 C++/Rust/Go/Java 编译依赖构建 Docker，不仅提取 `F2P / P2P` 测试用例，还通过 **Bug 注入、邻近 Commit 合并、反向写测试 (`SWE-Test`) 与代码审查** 扩增多样性；
- **AppDev & Agent-as-a-Verifier (AaaV)**：专家先写生产模板元查询并做 **Prompt 蒸馏**（采样时给满提示，训练时随机剔除提示迫使模型内化）；由验证代理启动容器并经 **Execution 层（零报错运行）→ Playwright Interaction 层（按钮/流程真实点击）→ Visual Aesthetics 层** 三级强制检验；
- **Terminal-Gym → Anything2Docker**：清洗 StackOverflow 高分可脚本化问答，演化消去路径提示并用统一测试集反向校对构建自动化 Docker 沙盒；外加 **Cowork 四域**（防幻觉证据绑定深搜、职业分类多轴办公交付、工具逆向轨迹推演的财经 Excel 模型、视觉渲染校验的幻灯片编辑）。

### 4.2 Forge RL 系统架构与三元复合奖励（§6）

为突破高吞吐、低方差、任意架构兼容性（“Impossible Triangle”）之间的冲突，MiniMax 打造了 **`Forge`**：
- **Train/Rollout ⇄ Middleware (Gateway + Data Pool) ⇄ Agent Side**：彻底解耦，**既支持暴露状态机 $f_{CM}$ 的白盒代理，也能无缝把纯闭源脚手架的黑盒 API 代理纳入统一策略迭代**；
- **Windowed FIFO 调度 + Prefix Tree Merging**：针对沙盒执行时间从几秒到数小时高度离散的长尾分布，用滑动窗口队列平滑吞吐，并在训练侧把同任务树分叉生成的共享前序轨迹 **合并为一棵前缀树一次性算完梯度反传**，配以 **Reward-to-Go** 降低 192K 长程方差；
- **带有执行效率激励的 CISPO 复合奖励（Eq. 4–7）**：优化 CISPO 并设置 $r_t = \alpha\,r_t^{\text{process}} + \beta\,r_t^{\text{speed}} + r_t^{\text{perf}}$，其中 $r_t^{\text{speed}} = h(T_{\text{completion}} / T_{\text{baseline}})$ 直接奖赏模型学会并发调用工具与拆分并行子代理！

### 4.3 M2.7 Self-Evolution（§7.2 & §8.3）

最新演进点 `MiniMax-M2.7` 开启了早期的 **工程自我进化（Self-Evolution）**：模型能够自主在内部集群上定位并诊断训练崩溃/Loss 异常日志、主动改写自身的 Agent Scaffold 并在多轮 `MLE-Bench Lite` 实验中持续迭代拔高表现（在仅 ~10B 激活下 `SWE-bench Multilingual 76.5`, `BrowseComp 77.8`, `AIME 2026 94.2`, `GPQA-Diamond 89.8`）。

---

## 5. 关键文献与官方索引

- **MiniMax-M2 Technical Report (arXiv:2605.26494)**: https://arxiv.org/abs/2605.26494
- **Hugging Face 官方权重**: [`MiniMaxAI/MiniMax-M2`](https://huggingface.co/MiniMaxAI/MiniMax-M2) | [`MiniMaxAI/MiniMax-M2.5`](https://huggingface.co/MiniMaxAI/MiniMax-M2.5) | [`MiniMaxAI/MiniMax-M2.7`](https://huggingface.co/MiniMaxAI/MiniMax-M2.7)
