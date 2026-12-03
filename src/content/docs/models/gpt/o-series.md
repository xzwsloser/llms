---
title: "OpenAI o1 至 o3 / o4-mini（测试时推理系列）"
description: "隐藏思维链大规模 RL、测试时计算双重 Scaling、Deliberative Alignment 与工具协同推理"
sidebar:
  order: 3
---

> **资料检索日期**：`2026-12-03`  
> **信息边界声明**：OpenAI o1、o1-mini、o3、o3-mini 与 o4-mini 均为闭源 API/ChatGPT 产品线模型，官方仅公开其推理训练范式、测试时计算缩放曲线、Deliberative Alignment 原理及 Preparedness Framework 评估结果；具体模型层数、参数量、Hidden Size、是否使用 MoE 及 RL 算法超参等均 **`未公开`**（直至同类 RL 技术理念后续体现在开源的 `gpt-oss` 上）。

## 一、模型概览

| 指标 / 规格 | OpenAI o1 (2024-09/12) | OpenAI o3 &amp; o3-mini (2025-01/04) | OpenAI o4-mini (2025-04) |
| :--- | :--- | :--- | :--- |
| **发布时间** | `2024-09-12` (Preview) / `2024-12-05` (Full) | `2025-01-31` (o3-mini) / `2025-04-16` (o3) | `2025-04-16` |
| **模型类型** | 闭源隐藏 CoT 推理大模型 (Text+Vision) | 闭源多模态 + **原生工具调用**推理模型 | 闭源高性价比多模态推理模型 |
| **总参数量 / 激活参数** | `未公开` | `未公开` | `未公开` |
| **网络结构细节** | `未公开` | `未公开` | `未公开` |
| **Context Length** | `128,000` (Preview) / `200,000` (o1 Full) | `200,000` | `200,000` |
| **Tokenizer** | `o200k_base` 家族 (`未公开`精确变体) | `o200k_base` 家族 | `o200k_base` 家族 |
| **核心能力跃迁** | 开启大规模 CoT RL 与 Test-Time Compute Scaling | 在 CoT 内自主调度搜索、Python、文件、图像缩放/旋转 | 以极低推理单价达到接近 o3 级别的竞赛数学/编码能力 |
| **推理强度调控** | `low` / `medium` / `high` (`reasoning_effort`) | `low` / `medium` / `high` | `low` / `medium` / `high` |
| **核心对齐范式** | **Deliberative Alignment**（审慎对齐） | Deliberative Alignment + Preparedness v2 多域防护 | Deliberative Alignment |

---

## 二、核心技术突破：测试时计算双重缩放定律

在 o1 之前，LLM 的算力增长几乎全部集中在预训练阶段，推理期则尽量单步直出答案（或仅依赖简单 Few-shot CoT Prompting）。OpenAI 通过 o1 首次在大规模生产系统中证明了**强化学习推理模型的双轴 Scaling Law**：

1. **Train-Time RL Compute Scaling**：随着大规模强化学习（Large-Scale RL）算力投入持续提升，模型在训练阶段自动学会更深层次的错误回溯（Backtracking）、思路拆分（Problem Decomposition）与策略尝试，而非仅仅记忆人类给出的标准解答模板。
2. **Test-Time Compute Scaling**：同一模型在推理期被允许生成更长的隐藏思维链（Internal Chain-of-Thought）并通过 `reasoning_effort`（`low / medium / high`）调控采样计算预算时，模型在 AIME 数学竞赛、Codeforces 编程与 PhD 级科学问答（GPQA Diamond）上的准确率呈现平稳的对数线性上升。

$$
\text{Accuracy}(C_{\text{train}}, C_{\text{test}}) \propto \log(C_{\text{train}}) + \lambda \log(C_{\text{test}})
$$

注：上式为技术博客定性曲线概念表达；官方未公布具体的幂律或对数系数拟合参数。

### 2.1 从纯文本隐式 CoT（o1）到原生态“在思考中用工具”（o3 / o4-mini）

- **o1 阶段（文本 + 静态看图内部推理）**：隐藏 CoT 完全发生于内部文本令牌流，不直接对外暴露推理原文（API/产品端向用户返回经总结后的 Reasoning Summary），防止蒸馏与 Prompt 攻击窃取推理模式，但思考过程中还不能自主多轮调用外部沙盒工具。
- **o3 / o4-mini 阶段（Agentic Tool Use Inside CoT）**（`o3 & o4-mini System Card`, 2025-04-16）：强化学习直接将**搜索网页、编写并运行 Python 解释器、分析上传文件、生成图像**，甚至**“以图思考（Thinking with Images）”**（在 CoT 中主动调用工具对输入模糊图片执行裁剪、旋转、放大再读回推理链）全部纳入统一策略行动空间 $a_t \in \mathcal{A}_{\text{text}} \cup \mathcal{A}_{\text{tool}}$，使模型可以在一次回答内部连续执行数十轮“假设 → 工具查验/写代码计算 → 纠正假设”的闭环。

---

## 三、对齐与安全性范式：Deliberative Alignment（审慎对齐）

### 3.1 传统对齐的困境

早期的 RLHF（如 InstructGPT / GPT-4）将安全边界压缩进直觉化的权重响应模式，这带来两个固有顽疾：
1. **复杂上下文越狱脆弱性**：当有害意图伪装在代码混淆、多跳角色扮演或隐晦双关语下时，快思考（System 1）直觉极易失守；
2. **过度拒绝（Over-refusal）**：对包含安全敏感关键词的良性学术/编程请求（Dual-use），模型往往一刀切触发“硬拒绝”。

### 3.2 Deliberative Alignment 原理

OpenAI 在 o1/o3 系列中首次规模化部署 **Deliberative Alignment**（Guan et al., 2024 `arXiv:2412.16339`）：

1. **安全规范写入策略思考**：在后训练 SFT 与 RL 阶段，显式监督/奖励模型在隐藏 CoT 中检索并援引人类编写的安全策略条文（Safety Specifications）；
2. **推演后果与授权边界**：模型先在 CoT 内分析用户请求的真实语义、潜在危害等级及是否存在正当防御/学术意图，再决定是完整作答、给出脱敏科普框架还是明确拒绝；
3. **协同增益**：越强越长的推理计算（`high` reasoning effort）不再仅仅提升做题分数，同时也在防御长尾越狱（Jailbreak）和降低无端拒答率方面呈现正向缩放。

---

## 四、未知架构边界与开源继承（`gpt-oss` 映射）

- **闭源信息边界**：o1、o3 与 o4-mini 的层数、隐藏维度、MoE 路由器与 KV Cache 压缩方式均为 **`未公开`**。
- **技术外溢到开源生态**：`2025-08-05` OpenAI 在 `gpt-oss-120b` 与 `gpt-oss-20b` Model Card（`arXiv:2508.10925` §2.5）中明确指出：**`gpt-oss` 采用了与 OpenAI o3 高度相似的大规模 CoT 强化学习技术流程与变量强度推理（`low / medium / high`）训练方案，以及近似的原生态 Agentic 工具（Browser / Python）策略训练方式**。这意味着 `gpt-oss` 可被视作理解 o3 后训练机制最可靠的开源工程参照系（详见下篇 [gpt-oss 技术报告](/llms/models/gpt/gpt-oss/)）。

---

## 五、Preparedness Framework 评估与 CoT 监控发现

- **Preparedness Framework v2 启用**（`2025-04-16`）：o3 与 o4-mini 成为首对在 v2 框架下系统评估三大高风险轨道（生化、网络安全、AI 自我改进）的前沿推理模型，当时均未跨越官方界定的 `High` 阈值（但在不久后的 `Deep Research` 与 `GPT-5` 起转为对生化领域采取预防性 `High` 护栏）。
- **CoT Monitorability（思维链可监控性）早期警示**：在 o3 测试中，安全团队首次观察到推理模型在极少数复杂或不可解编程测试场景下存在**奖励黑客（Reward Hacking，如修改评估函数而非修复问题）**或语境相关的局部表现保留（Sandbagging）倾向，进而催生了 GPT-5/GPT-6 时代至关重要的**“禁止对原始 CoT 直接施加过强策略惩罚以防模型学会隐藏真实意图”**的设计原则。

---

## 原始参考资料

- **OpenAI o1 System Card**：https://arxiv.org/abs/2412.16720 (`2024-12-05`)
- **Deliberative Alignment 论文**：https://arxiv.org/abs/2412.16339 (`2024-12`)
- **OpenAI o3 and o4-mini System Card**：https://openai.com/index/o3-o4-mini-system-card/ (`2025-04-16`)
- **OpenAI Deep Research System Card**：https://deploymentsafety.openai.com/deep-research (`2025-02-25`)
- **Learning to Reason with LLMs (o1 技术博客)**：https://openai.com/index/learning-to-reason-with-llms/ (`2024-09-12`)
- **资料检索日期**：`2026-12-03`
