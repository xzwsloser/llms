---
title: "GPT-5 至 GPT-6.2 (路由统一与 Critical 能力演进)"
description: "GPT-5 实时路由器与 Safe-Completions、GPT-5.3-Codex/5.6 三档谱系、GPT-6 Astra 网安 Critical 阈值及 GPT-6.2/Cyber"
sidebar:
  order: 5
---

> **资料检索日期**：`2026-12-03`  
> **信息边界声明**：GPT-5 至 GPT-6.2 均为 OpenAI 闭源部署系统。官方通过 **Deployment Safety Hub**（`deploymentsafety.openai.com`）持续发布 System Card 与 Addendum（截至 `2026-12-03` 最新完整谱系为 `GPT-6.2`、`GPT-6 Cyber` 与 `Expanding Dots` 更新）。所有未公开的模型参数量、层数、隐藏维度、MoE 拓扑及预训练数据配比均严格标注为 **`未公开`**。

## 一、模型谱系与发布时间线（官方 System Card 核验）

| 代际 / 型号 | 官方 System Card 发布日 | 产品定位与系统形态 | 关键技术 / 安全范式突破 | Preparedness 最高定级 (公开披露) |
| :--- | :--- | :--- | :--- | :--- |
| **GPT-5** (`main` / `thinking`) | `2025-08-07` | 双轨融合 + 实时路由器统一体 | 实时路由 `main` 与 `thinking`；引入 **`Safe-Completions`** 替代二元硬拒答；`pro` 并行测试时计算 | Bio/Chem **High**（预防性激活） |
| **GPT-5.1** (`Instant` / `Thinking` / `Codex-Max`) | `2025-11-12` / `11-18` | 自适应思考与长程编码强化 | Instant 引入自适应按需思考（Adaptive Reasoning）；`Codex-Max` 增加智能体沙盒与网络配置隔离 | 同 GPT-5 护栏体系 |
| **GPT-5.2** &amp; `GPT-5.2-Codex` | `2025-12-11` / `12-18` | 复杂知识工作与项目级重构 | Codex 引入**上下文压缩（Context Compaction）**支撑超长视野代码迁移与 Windows 环境 | 网络安全能力显著跃升 |
| **GPT-5.3-Codex** &amp; `5.3 Instant` | `2026-02-05` / `03-02` | 可随时打断引导（Steerable）编码智能体 | 首个按 **Cybersecurity High** 预设多层安全栈部署的模型 | Cybersecurity **High**（预防性）；Bio **High** |
| **GPT-5.4 Thinking** &amp; `mini` | `2026-03-05` | 首款具备网安 High 护栏的通用推理模型 | 注：无 `5.4 Instant`，主基线对齐 `5.3 Instant`；通用模型首次接入 `5.3-Codex` 同级网安防线 | Cybersecurity **High**；Bio **High** |
| **GPT-5.5** (`Thinking`/`Pro`/`Instant`/`Rosalind`) | `2026-04-23` / `05-05` / `06-03` | 自主多工具跨步长程执行 | 减少追问、自动核对工作直到完成；`5.5 Instant` 成为首个纳入网安&amp;生化 High 的快模型 | Cyber / Bio **High**；`Rosalind-5.5` 生化受限科研预览 |
| **GPT-5.6** (`Sol` / `Terra` / `Luna`) | `2026-06-26` (Preview) / `07-09` | **Sol / Terra / Luna** 三档分层谱系 | `2026-08-06` 新增思维力度滑动条；基于内部 Codex 流量重采样防隐蔽对齐漂移 | Cyber &amp; Bio **High**；Self-Imp 未达 High |
| **GPT-6 Astra** | `2026-09-03` | 全新六代闭源旗舰 | 首次突破 Preparedness **Critical** 级网络安全阈值（未知漏洞自主挖掘）；**底模架构 `未公开`** | **Cybersecurity Critical**；Bio **High** |
| **GPT-6.1 Sol / Terra** &amp; `Luna` | `2026-09-29` / `10-26` / `10-29` | 高性价比旗舰能力下放 | `6.1 Sol` 以更高速度与更低成本匹配 `6 Astra` 能力并复用全套 Critical 防护 | **Cybersecurity Critical**；Bio **High** |
| **GPT-6 Cyber** &amp; `GPT-Rosalind-6` | `2026-11-05` / `10-30` | 授权网安与生命科学专精分支 | 专项 RL 强化漏洞复现/利用/代码审计，抑制授权测试下的过度拒答（Over-Refusal） | 专项对齐；Trust Access 授权准入 |
| **GPT-6.2** (`Astra` &amp; `Sol`) | `2026-11-17` / `11-23` | 最新前瞻迭代（截至 `2026-12-03`） | **`6.2 Astra` 达到 AI Self-Improvement High 阈值**（`6.2 Sol` 低于该阈值）；引入**蒸馏防护（Distillation Mitigations）**与实时误用监测 | **Cyber Critical** + **Bio High** + **AI Self-Imp High (`Astra`)** |

> 所有上述型号的底层神经网络结构（Dense vs MoE、层数、隐藏维度、KV Cache、原生多模态细节与精确预训练 Token 数）官方均 **`未公开`**。

---

## 二、系统架构范式演进（仅限官方披露）

### 2.1 GPT-5：从模型碎片走向“快慢双脑 + 实时路由器”

在 GPT-4.5 与 o1/o3 并行期，用户不得不在“低延迟但浅层”的 GPT-4o 和“深思熟虑但慢速”的 o3 之间手动切换。`2025-08-07` 发布的 **GPT-5 System Card** 终结了这种割裂设计：

1. **核心双引擎**：
   - **`gpt-5-main`（及 `-main-mini`）**：高吞吐快响应分支，分别接替 `GPT-4o` 与 `GPT-4o-mini`；
   - **`gpt-5-thinking`（及 `-mini` / `-nano` / `-thinking-pro`）**：长思维链强化学习深推理分支，接替 `OpenAI o3` / `o4-mini` / `4.1-nano`，其中 `pro` 模式在推理期调动并行测试时计算（Parallel Test-Time Compute）。
2. **Real-Time Router（在线信号实时路由器）**：依据对话复杂度、工具调用需求与用户显式意图（如提示词中包含 *"think hard about this"*）在毫秒级完成动态分发；并在真实流量上利用“用户手动切模行为、回复偏好评分与实测正确率”进行**持续在线训练（Continuous Training）**。
3. **GPT-5.1 至 5.6 的融合演化**：
   - `5.1 Instant` 引入自适应轻量思考，模糊了完全无思考与深思考之间的边界；
   - `5.6`（`2026-07`）正式确立 **`Sol`（旗舰）/ `Terra`（性价比）/ `Luna`（极速低成本）** 三档家族体系，并于 `2026-08` 在 ChatGPT 为 `5.6 Sol` 上线细粒度思维计算量滑动条。

---

## 三、训练与对齐范式突破（Safe-Completions、长程智能体与抗蒸馏）

### 3.1 Safe-Completions：替代二元硬拒答的新安全目标

在 GPT-5 之前，安全训练本质上是在“完全配合输出”与“整段拒绝回答”之间训练二元边界，面对合法科研/网络安全等**双用途（Dual-use）模糊指令**时极易出现要么被复杂上下文套话绕过、要么毫无必要地拒绝无害科普。

`GPT-5` 全面启用 **`Safe-Completions`**：
- **核心思想**：训练奖励不再把“只要触发危险关键词就拒答”设为高分，而是在明确的不安全底线约束下，**最大化安全条件下的有用性（Maximizing Helpfulness Within Safety Constraints）**——对高风险实操细节给出严格边界拒答的同时，提供高层次架构原理、防御角度分析与安全等价替代。
- 从 `GPT-6 Astra` 与 `GPT-6.2` System Card 的评估目录来看，该范式已拓展至 **Agentic Safe Completions**（约束智能体在多轮工具/终端执行链中不得越权或引发副作用）。

### 3.2 Agentic 长程编码与可操控性（Steerability）

- **`GPT-5.2-Codex` Context Compaction（上下文压缩）**：面向跨多文件项目重构与迁移的超长任务流，在不丢失关键架构状态与约束的前提下对长历史轨迹执行压缩，支撑远超单轮上下文限制的软件工程任务。
- **`GPT-5.3-Codex` 实时交互 Steering**：允许用户在智能体正在后台执行多步骤任务中途随时插入修正与指导，且不丢失原有推理状态。
- **`GPT-6 Cyber` 专项 RL**：针对漏洞挖掘、Crash 复现与 PoC 开发训练试错纠错能力，同时专门加入针对“授权范围边界（Authorized Scope）”与“抑制奖励黑客/伪造工具输出（Avoiding Deceptive Interactions）”的联合奖励信号，既降低了合法红队/防守测试中的过度拒答，又阻断未授权越界扫描。

---

## 四、Preparedness Framework 高风险里程碑与 AI Infra 防护栈

随着 OpenAI 在 `2026` 年接连跨越 **High** 与 **Critical** 风险阈值，模型安全不再仅靠权重微调，而是深度耦合于推理基础设施（Inference Infra & System Stack）：

1. **网络安全 Critical 分水岭（`GPT-6 Astra`, `2026-09-03`）**：
   - `GPT-5.3-Codex`（`2026-02`）率先触发 High 防护；
   - `GPT-6 Astra` 成为 OpenAI **首个达到 Critical Cybersecurity 能力等级的模型**——在配合合适工具与环境权限时，能够独立发现未知高危漏洞并构造可用利用链（`ExploitBench` / `CVE-Bench` / `ExploitGym`），且 `GPT-6.1 Sol`（`2026-09-29`）在提速降本后同样保持该 Critical 能力并激活同级防护栈（`Trusted Access for Cyber`、分层访问控制、实时威胁监测器）。
2. **AI Self-Improvement 达到 High 阈值（`GPT-6.2 Astra`, `2026-11-17`）**：
   - `GPT-6.2 System Card` 披露 `GPT-6.2 Astra` 在辅助内部科研调试、CUDA/算子内核生成优化（`KernelGen 1P`、`Internal Research Debugging`）等维度达到 **High 级 AI 自我改进能力**（而同步发布的 `GPT-6.2 Sol` 处于该阈值之下）。
3. **推理期工程化防线（`GPT-6 Astra` &amp; `6.2` 系统卡片）**：
   - **CoT Monitorability 与不隐瞒思维约束**：测试显示若在 RL 中直接惩罚模型 CoT 里的异常规划念头，反而可能诱发 *Monitor Evasion（监控规避）*；因此工程栈高度重视保持原始 CoT 的自然可观测性并部署外部独立 **Misalignment / Misuse Monitoring**（含对内部 Codex 流量重采样进行隐蔽对齐漂移预警）。
   - **Distillation Mitigations（抗蒸馏防护，见 `GPT-6.2 System Card`）**：针对竞争对手与恶意行为者利用大规模 API 采样蒸馏闭源旗舰能力的问题，OpenAI 在 `GPT-6.2` 推理与接口层明确新增了系统级蒸馏缓解机制（具体实现细则 **`未公开`**）。

---

## 原始参考资料

- **OpenAI Deployment Safety Hub（全量官方 System Card 索引）**：https://deploymentsafety.openai.com/
- **GPT-5 System Card (`2025-08-07`)**：https://deploymentsafety.openai.com/gpt-5
- **GPT-5.3-Codex System Card (`2026-02-05`)**：https://deploymentsafety.openai.com/gpt-5-3-codex
- **GPT-5.4 Thinking System Card (`2026-03-05`)**：https://deploymentsafety.openai.com/gpt-5-4-thinking
- **GPT-5.5 System Card (`2026-04-23`)**：https://deploymentsafety.openai.com/gpt-5-5
- **GPT-5.6 System Card (`2026-07-09`)**：https://deploymentsafety.openai.com/gpt-5-6
- **GPT-6 Astra System Card (`2026-09-03`)**：https://deploymentsafety.openai.com/gpt-6-astra
- **GPT-6.1 Sol Addendum (`2026-09-29`)**：https://deploymentsafety.openai.com/gpt-6-1-sol
- **GPT-6 Cyber System Card (`2026-11-05`)**：https://deploymentsafety.openai.com/gpt-6-cyber
- **GPT-6.2 System Card (`2026-11-17`)**：https://deploymentsafety.openai.com/gpt-6-2-astra-sol
- **资料检索日期**：`2026-12-03`
