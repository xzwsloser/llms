---
title: "知识蒸馏、Agentic RL 与自我改进演进：从 Strong-to-Weak/OPD 到 Multi-Turn Tool RL"
description: "从教师轨迹模仿与全词表在策略蒸馏，推导到多轮工具交互中的轨迹概率、信用分配和可信验证。"
---

> **资料检索日期**：`2026-12-04`
>
> **溯源范围**：本地 Qwen、DeepSeek 与 GLM 技术报告存档，原文定位见第 11 节。文中的目标分解、伪代码和复杂度为本文推导。

## 1. 技术背景与研究动机

后训练的三个独立选择是**谁生成训练前缀、谁提供学习信号、环境是否会响应动作**。序列蒸馏把教师生成的解答当作监督数据。On-Policy Distillation（OPD）让教师评价学生实际访问的前缀。Agentic RL 将工具结果和外部状态变化纳入采样过程，再用任务完成情况优化策略。Self-Distillation 则改变教师的来源，例如由上一轮已改进的同系模型生成新监督数据。这几个选择可以叠加，例如先让各领域专家在环境里做 RL，再把专家能力蒸馏进统一学生。[Qwen3 §4.5](https://arxiv.org/html/2505.09388) · [DeepSeek-V4 §5.1.2](https://arxiv.org/html/2606.19348)

## 2. 原有方法存在的问题

- **固定示范的前缀覆盖有限**。教师正确选择工具后，后续示范很少覆盖学生选择错误工具、收到空结果或需要撤销操作的状态。即使每一步预测误差很小，早期偏离也会改变后续输入。将固定样本交给教师即时打分，仍会沿用原采样分布。[GKD §2–3](https://arxiv.org/abs/2306.13649)
- **终局反馈难以定位错误**。同一个失败分可能来自参数格式、环境瞬断或多轮前的一次错误决策。同一任务的所有样本得分相同，组内相对优势就无法提供区分信号。把评分器接口暴露给策略还会使优化器偏向容易得高分的轨迹。[DeepSeek-V3.2 §3.2–3.4](https://arxiv.org/html/2512.02556) · [DeepSeek-V4.1 §5.1、§5.3.1](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf)

## 3. 核心思想

| 方法 | 前缀来自哪里 | 信号及作用位置 |
| --- | --- | --- |
| 离线序列蒸馏 | 固定教师示范或已筛选轨迹 | 每个监督位置的目标 token |
| 全词表反向 KL OPD | 学生 rollout | 教师对每个访问位置的词表概率 |
| 迭代 Self-Distillation | 上一轮模型生成并经筛选的轨迹，或本轮学生 rollout | 同系教师的示范或条件分布 |
| Multi-Turn Tool RL | 行为策略与环境交替执行 | 终态验证、过程反馈或动作成本 |

**On-policy 描述采样，KL 方向描述对齐目标。** 同一学生 rollout 可以接受正向 KL、反向 KL 或其他散度。反向 KL 按学生概率加权，在容量受限时可能集中到少数教师模式。正向 KL 按教师概率加权，对遗漏教师高概率动作更敏感。全词表计算又是独立选择，它决定在一个前缀上枚举动作还是采样估计。[GKD §3](https://arxiv.org/abs/2306.13649) · [DeepSeek-V4 §5.1.2](https://arxiv.org/html/2606.19348)

## 4. 数学公式与推导

### 4.1 固定教师轨迹上的序列蒸馏

令 $q$ 为教师分布，$p_\theta$ 为学生分布，$x$ 为输入，$h_t=(x,y_{<t})$ 为动作前缀。序列包含显式 EOS 或共同定义的截断规则。设教师生成并筛选后得到联合数据分布 $d(x,y)$，其输入边缘分布为 $d_X$。当每条序列等权、内部损失按 token 求和时，teacher forcing 的目标为

$$
\begin{aligned}
\mathcal{L}_{\mathrm{seq}}(\theta)
  &=-\mathbb{E}_{(x,y)\sim d}\bigl[\log p_\theta(y\mid x)\bigr]\\
  &=\mathbb{E}_{x\sim d_X}\!\left[H(d(\cdot\mid x))
      +D_{\mathrm{KL}}\bigl(d(\cdot\mid x)\Vert p_\theta(\cdot\mid x)\bigr)\right].
\end{aligned}
$$

筛选、贪心解码或 beam search 会改变 $d(y\mid x)$。当 $d(y\mid x)=q(y\mid x)$ 时，序列交叉熵与原教师序列分布的正向 KL 相差一个与学生无关的熵项。也可以在覆盖教师支持集时使用重要性权重恢复这一期望。对单条固定示范，梯度在每个位置使用 one-hot 目标。若额外保存教师 logits，则能在同一固定前缀上使用软目标。

将学生与教师 logits 分别记作 $z$、$u$，温度为 $\tau>0$。固定前缀上的正向软蒸馏梯度为

$$
\begin{aligned}
p_{\tau,i}&=\operatorname{softmax}(z/\tau)_i,
  &q_{\tau,i}&=\operatorname{softmax}(u/\tau)_i,\\
\frac{\partial}{\partial z_i}\left[\tau^2D_{\mathrm{KL}}(q_\tau\Vert p_\tau)\right]
  &=\tau(p_{\tau,i}-q_{\tau,i}).
\end{aligned}
$$

用词表大小为 $V$ 的共享动作空间进行上述对齐，要求双方对每个下标对应的 token 含义一致。温度平方是常用的梯度尺度补偿。损失可以按序列、token 或有效位置取均值，选择不同会改变长轨迹的权重。[Sequence-Level Knowledge Distillation §3–4](https://arxiv.org/abs/1606.07947) · [Distilling the Knowledge in a Neural Network §2](https://arxiv.org/abs/1503.02531)

### 4.2 学生轨迹上的反向 KL 与梯度

设教师固定，学生访问的前缀由当前策略采样，$q$ 在学生支持集上为正。定义前缀代价 $K_\theta(h)$。由自回归因式分解，对序列 log-ratio 使用条件期望，可得

$$
\begin{aligned}
K_\theta(h)&=\sum_{v=1}^{V}p_\theta(v\mid h)\log\frac{p_\theta(v\mid h)}{q(v\mid h)},\\
D_{\mathrm{KL}}\bigl(p_\theta(\cdot\mid x)\Vert q(\cdot\mid x)\bigr)
  &=\mathbb{E}_{y\sim p_\theta(\cdot\mid x)}
    \left[\sum_{t=1}^{\lvert y\rvert}K_\theta(h_t)\right].
\end{aligned}
$$

固定 $h$ 对学生 logits 求导，利用 softmax 的 Jacobian，得到中心化的 log-ratio 梯度

$$
\frac{\partial K_\theta(h)}{\partial z_j}
=p_\theta(j\mid h)\left[\log\frac{p_\theta(j\mid h)}{q(j\mid h)}-K_\theta(h)\right].
$$

若仅采样一个 token，以上固定前缀的梯度可用 log-ratio 乘该 token 的 score 来无偏估计，条件是 token 确实来自待求导的 $p_\theta$，且 log-ratio 在 score 损失中停止梯度。把采样动作的 log-ratio 取反得到逐 token 奖励，其条件期望为 $-K_\theta(h)$。全词表计算消除了这一步的动作采样方差，访问哪些前缀仍取决于 rollout。全序列目标还包含前缀访问概率的梯度。记 $g_s=\nabla_\theta\log p_\theta(y_s\mid h_s)$ 为第 $s$ 个采样动作的 score。固定输入 $x$，当梯度与期望可交换时，序列级反向 KL 梯度为

$$
\begin{aligned}
\nabla_\theta D_{\mathrm{KL}}\bigl(p_\theta(\cdot\mid x)\Vert q(\cdot\mid x)\bigr)
  &=\mathbb{E}_{y\sim p_\theta(\cdot\mid x)}\!\left[
    \sum_{t=1}^{\lvert y\rvert}\nabla_\theta K_\theta(h_t)\right.\\
  &\qquad\left.{}+\sum_{s=1}^{\lvert y\rvert}g_s
    \sum_{t=s+1}^{\lvert y\rvert}K_\theta(h_t)\right].
\end{aligned}
$$

后项让早期动作对其引发的未来对齐代价承担信用。冻结采样前缀，仅反传逐位置全词表 KL，是一种局部代理更新。公式中的“全词表精确”对应给定前缀的散度求和。DeepSeek-V4 §5.1.2 给出加权专家反向 KL 并明确全词表计算，公开报告对前缀访问梯度的实现细节未公开。若 rollout 来自旧版本或使用 top-p 截断，需将实际行为分布与优化目标分开记录。重要性采样需要行为分布覆盖目标动作，已截断掉的支持集无法靠权重恢复。[MiniLLM §2–3](https://arxiv.org/abs/2306.08543) · [DeepSeek-V4 §5.1.2、式 29](https://arxiv.org/html/2606.19348)

多个教师可以按任务域选择，也可在同一前缀上加权。后者在权重非负、和为 $1$，且几何均值可归一化时，代数上等价于对齐归一化的几何均值教师。相差的常数取决于固定前缀上的教师与权重。教师意见冲突时，几何均值会压低某个教师赋予极小概率的动作。任务域路由允许不同任务使用各自的专家分布。

### 4.3 教师末层隐藏态与全词表重构

对 $N$ 个需要打分的位置，保存第 $e$ 位教师的输出头输入 $H_e\in\mathbb{R}^{N\times d_e}$。若输出头是线性层，权重 $W_e\in\mathbb{R}^{V\times d_e}$，偏置 $b_e\in\mathbb{R}^{V}$（无偏置时取零），则

$$
\begin{aligned}
Z_e&=\operatorname{Head}_e(H_e)\in\mathbb{R}^{N\times V},\\
Z_e&=H_eW_e^\top+\mathbf{1}_N b_e^\top
  \qquad\text{（线性输出头）}.
\end{aligned}
$$

实际接入需要遵循教师输出头约定，包括归一化的位置、输出精度与词表映射。缓存索引至少需要把样本、token 位置与教师版本对应起来。对最后一个输入位置产生的 logits，应对齐其后一个目标 token。异构教师可以有不同的 $d_e$ 和模型结构，只要用于散度的动作空间可以对齐。这里缓存的是输出投影的输入，训练信号仍是词表分布。

V4 §5.2.2 披露了教师权重集中存储、按需分片装载、末层隐藏态缓存、按教师索引排序和按 mini-batch 切换预测头的方案。一个 mini-batch 内每个不同教师头只装载一次，同一时刻设备驻留至多一个教师头，权重与隐藏态的装卸异步执行。报告还明确使用 TileLang 专用 kernel 计算精确 KL。V4.1 §5.2.4 披露了四十多个教师、异构架构及异步生成中的动态配置切换，并引用 V4 基础设施。V4.1 的专用 kernel、分块和缓存精度细节未公开。[DeepSeek-V4 §5.2.2](https://arxiv.org/html/2606.19348) · [DeepSeek-V4.1 §5.2.4](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf)

### 4.4 Self-Distillation 与自我改进

一种迭代方案是用通过外部验证的当前模型样本构建下一轮 SFT 数据。以随机采样、二值接收为例，令 $A\in\{0,1\}$ 为验证器接收指示变量，初始分布为 $p_k(y\mid x)$，同一道题的入选分布为

$$
d_k(y\mid x,A=1)=
\frac{p_k(y\mid x)\Pr(A=1\mid x,y)}
     {\mathbb{E}_{Y\sim p_k(\cdot\mid x)}[\Pr(A=1\mid x,Y)]}.
$$

接收概率为零的题没有可用数据。若对入选样本全局等权，题目的权重也会随接收率变化。下一轮 SFT 压缩的是经过筛选的分布。去重、按题配额或加入环境反馈，会进一步改变更新方向。另一种构造是让同一模型在额外反馈 $f$ 的条件下作为教师，在学生访问的前缀上计算散度。若双方权重、上下文和数值路径相同，则带停止梯度教师的 KL 在相等处梯度为零。有效改进信号可以来自旧检查点经 RL 后的能力增益、可验证筛选或教师可见的额外反馈。GLM-4.5 的 agent 训练报告了 RL、替换冷启动数据、SFT、再 RL 的迭代流程。[STaR §2](https://arxiv.org/abs/2203.14465) · [GLM-4.5 Agent Expert](https://arxiv.org/html/2508.06471)

### 4.5 Multi-Turn Tool RL 的 POMDP 与信用分配

一个任务定义初始状态分布、状态转移、观测核、奖励和终止规则。令 $s_t$ 包含数据库、工作区或服务状态以及剩余预算，$h_t$ 是策略根据消息历史实际看到的上下文。工具动作 $a_t$ 可以由多个 token 构成，观察 $o_{t+1}$ 可以是结构化结果、错误、超时或截断。以 $H$ 表示轨迹的交互步数，终止规则由状态和环境定义。将工具执行、观测和奖励合并进环境核 $P$，含隐状态的轨迹分布为

$$
\begin{aligned}
P_\theta(\tau\mid x)
  &=\rho(s_0,o_0\mid x)\prod_{t=0}^{H-1}
    \bigl[\pi_\theta(a_t\mid h_t)P(s_{t+1},o_{t+1},r_t\mid s_t,a_t)\bigr],\\
h_{t+1}&=C(h_t,a_t,o_{t+1}).
\end{aligned}
$$

$C$ 表示消息序列化与上下文管理，$h_0$ 包含任务输入与初始观察。观察不足以确定 $s_t$ 时，两个表面相同的输入可能对应不同工具后果。若工具动作由模型生成块解析得到，实践可把生成块本身定义为策略动作，由环境负责解析并执行。令 $a_{t,j}$ 为块内第 $j$ 个位置，$m_{t,j}$ 为模型生成掩码，块长为 $L_t$。假设环境核无显式参数依赖，score-function 推导得到

$$
\begin{aligned}
G_t&=\sum_{k=t}^{H-1}\gamma^{k-t}r_k,\qquad
J_x(\theta)=\mathbb{E}_{\tau\sim P_\theta(\cdot\mid x)}[G_0],\\
\nabla_\theta J_x(\theta)
  &=\mathbb{E}_{\tau\sim P_\theta(\cdot\mid x)}\!\left[
    \sum_{t=0}^{H-1}\gamma^t\bigl(G_t-b(h_t)\bigr)
    \nabla_\theta\log\pi_\theta(a_t\mid h_t)\right],\\
\nabla_\theta\log\pi_\theta(a_t\mid h_t)
  &=\sum_{j=1}^{L_t}m_{t,j}\nabla_\theta
    \log\pi_\theta(a_{t,j}\mid h_t,a_{t,<j}).
\end{aligned}
$$

工具回包、系统插入和 padding 会进入重放上下文，策略损失掩码置零。若只有终局奖励且折扣为 1，一条轨迹的早期推理、工具参数和最终答复共享同一个回报。工具失败、状态变化或成本也可用于过程奖励，但要区分真实任务目标和塑形偏好。用旧策略重放时，若环境版本、上下文规则和终止条件相同，环境概率在新旧轨迹密度比中抵消，得到生成动作概率比的乘积。逐 token 裁剪是稳定训练用的代理，长轨迹上无法视为精确换测度。

DeepSeek-V3.2 §3.2.1 和图 4 的策略是在同一用户请求的工具循环内保留历史思考。出现新用户消息时清除旧思考，保留工具调用与结果。若框架用 user role 包装工具结果，角色映射会改变该行为。采样与训练重放需采用同一 $C$，保留实际序列化边界，避免在计算行为概率与新策略概率时看到不同前缀。[DeepSeek-V3.2 §3.2.1、图 4](https://arxiv.org/html/2512.02556)

## 5. 算法流程（含 SVG 流程图）

![离线蒸馏、全词表在策略蒸馏与多轮工具强化学习的数据流](/llms/diagrams/topics/distillation-and-agentic-rl.svg)

图 1．固定示范提供 token 监督，学生轨迹触发教师全词表打分，工具轨迹由隔离的验证器打分。依据 Qwen3 §4.5、DeepSeek-V4 §5.1.2 与 §5.2.2、DeepSeek-V3.2 §3.2 绘制（检索日期 2026-12-03）。

1. **预备环境**。将实例定义成环境快照、工具、任务和验证器。用参考解做正例，另外检查空操作、约束违规与部分完成的负例。DeepSeek-V3.2 §3.2.3 的合成通用任务从数据库和工具集出发，参考解只能通过工具接口操作，最终保留 1,827 个环境、4,417 道任务。其代码环境用修复前失败、修复后通过的测试和无回归条件筛选可执行实例。
2. **采样与执行**。为每条 rollout 创建独立环境实例，记录快照、任务、策略版本和每个模型 token 的行为 log-prob。工具结果带角色与调用标识回填。超时、预算用尽、基础设施故障和任务失败应有独立事件，防止把运行故障误标为模型失败。
3. **打分与回流**。验证器从可信执行侧读取终态或产物。训练侧构造有效 token mask，并按任务与环境版本组织对照。OPD 在同一学生前缀上重放专家 forward，Agentic RL 则从验证结果构造回报或优势。异步调度应携带各样本生效时的教师、数据配方和行为策略版本。[DeepSeek-V3.2 §3.2.3](https://arxiv.org/html/2512.02556) · [DeepSeek-V4.1 §5.2.4](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf)

## 6. 关键代码实现（区分官方源码、HF 实现与内核伪代码/Triton/CUDA 实现）

**官方发布。** DeepSeek-V4.1-Flash 模型卡的 `encoding/` 给出提示协议的 Python 参考实现及多轮测试用例，官方 `deepseek-recipe` 负责消息编码与输出解析。工具执行由调用方承担。V4 报告的 TileLang kernel、权重调度与 V4.1 的训练服务，本文依据报告描述。[DeepSeek-V4.1-Flash 模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash) · [deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe)

**HF 适配。** Transformers 的 `Qwen3ForCausalLM` 在 `modeling_qwen3.py` 中经 `lm_head` 输出 logits。可将它作为原型的 forward 接口。缓存教师态时应检查该 checkpoint 的输出头输入与最终归一化，不能假定任意 `hidden_states` 下标都是可直接投影的张量。模型适配 forward 无法给出官方训练的数据筛选与 loss 归约配置。[Transformers Qwen3 实现](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modeling_qwen3.py)

**教学伪代码。** 下例针对固定前缀代理。输入只包含已按 next-token 位置移位的生成行，并假定这些行非空、共享同一有效词表。教师头冻结，学生映射保留梯度。代码展示单教师组，混合 mini-batch 可把各组求和后按总有效位置数归一化。

```python
# 学生 logits [N, V]，教师输出头输入 [N, d_e]
def reverse_kl_sum(student_logits, teacher_hidden, teacher_head):
    with torch.no_grad():
        q_log = teacher_head(teacher_hidden).float().log_softmax(dim=-1)
    p_log = student_logits.float().log_softmax(dim=-1)
    return (p_log.exp() * (p_log - q_log)).sum()
```

真实全词表 kernel 可分块计算。设 $z$ 和 $u$ 分别为学生和教师 logits，每行先归约两个 log-sum-exp，再归约 p 加权的 logit 差。词表切分时需要跨 shard 归约全局最大值、指数和及加权和。以下恒等式描述可复用的归约方式，具体 kernel 布局由实现决定。

$$
\begin{aligned}
m&=\max_{1\le v\le V}z_v,\\
K_\theta(h)&=\operatorname{LSE}(u)-\operatorname{LSE}(z)
   +\frac{\sum_{v=1}^{V}e^{z_v-m}(z_v-u_v)}
         {\sum_{v=1}^{V}e^{z_v-m}}.
\end{aligned}
$$

## 7. 时间和空间复杂度分析

| 项目 | 计算或存储量 | 说明 |
| --- | --- | --- |
| 离线序列蒸馏 | 持久化目标 token 为 O(N)，学生稠密头 O(NdₛV) | 教师生成一次后可复用。单标签 CE 的词表归一化通常仍涉及 V |
| OPD 教师缓存 | O(Ndₑ) 对比完整 logits 的 O(NV) | 同精度下压缩比 V / dₑ。按教师域累加各自的 Nₑdₑ |
| 重构与 KL | 教师输出投影 O(NdₑV)，点态 KL O(NV) | 另计教师主干前向、学生训练及 rollout。分块或融合可降低临时显存 |
| 教师头驻留 | 约 O(maxₑ Vdₑ) | 按 V4 描述计一个头的权重规模。跨设备分片时单卡容量依分片策略而定 |
| 工具轨迹 | 存储 O(生成 token + 观测 token + 环境记录) | 工具回包增加上下文成本，但不增加策略梯度中的动作 token 数 |

本地 V4-Pro 配置的 V 为 129280，d 为 7168。同用 BF16 时，每位置的完整 logits 为 258560 字节，缓存头输入为 14336 字节，约缩小 18.04 倍。V4.1-Flash 发布配置的文本模型 d 为 5120，以同样假设估算约 25.25 倍。这是用发布模型配置说明量级，训练教师的缓存 dtype 和各教师隐藏维度未公开。峰值显存还包括头参数、临时张量、学生激活与通信工作区。[DeepSeek-V4-Pro 配置](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro/blob/main/config.json) · [DeepSeek-V4.1-Flash 配置](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/config.json)

多轮 rollout 的关键路径累加每轮生成、工具执行和最后验证延迟。能复用 KV 时，新 token 仍依赖可见历史。纯稠密注意力的增量单 token 注意力开销随该层可见长度线性增长，完整 prefill 的注意力开销随长度平方增长。截断、上下文压缩和稀疏注意力会改变此估计。不同环境实例可以并行，单条轨迹中依赖上一轮工具结果的动作仍需等待。

## 8. 优势与局限

- **监督密度与覆盖**。离线示范适于建立输出协议和基本行为，OPD 补足学生实际访问的局部前缀。若教师在异常工具状态上的判断也差，或教师之间的词表与工具协议无法对齐，稠密监督的收益受限。
- **可验证性与目标偏差**。测试通过只说明覆盖到的约束。把隐藏测试、参考解和评分逻辑放在策略无权读取或修改的验证侧，依据可信终态重新计算奖励。对合成任务，随机化初始状态并用留出的模板、环境版本与参考解之外的合法解验证泛化。
- **环境与奖励安全**。对工作区和工具权限实施最小授权，按任务隔离可写状态，限时限资源，对必要网络访问实施白名单。DeepSeek-V4.1 §5.1.3 描述了通过每沙盒 AppArmor 和细粒度 eBPF 网络策略隔离，并对策略导致的环境崩溃回传失败信号。其 §5.3.1 报告评估侧限制网络、移除 Git 历史并清理缓存。奖励计算可同时保存通过结果和故障归因，避免训练策略规避基础设施缺陷。[DeepSeek-V4.1 §5.1.3、§5.3.1](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf) · [Qwen3-Coder-Next §4.2.4](https://arxiv.org/html/2603.00729)

## 9. 实际使用该技术的代表性模型

| 模型 | 已披露流程 |
| --- | --- |
| Qwen3 轻量系列 | 0.6B、1.7B、4B、8B、14B 和 30B-A3B 先用教师的 `/think` 与 `/no_think` 响应做离线蒸馏，再由学生生成两种模式的样本，和 Qwen3-32B 或 Qwen3-235B-A22B 做 logits 对齐。§4.5 的 KL 方向和词表覆盖细节未公开。表 21 仅在数学与代码上比较同一离线蒸馏 8B 起点，报告 OPD 约用直接 RL 十分之一的 GPU 小时。 |
| DeepSeek-V3.2 | 建立真实工具及合成环境的 Agentic RL，并为工具连续交互保留思考上下文。见 §3.2。 |
| DeepSeek-V4 Flash / Pro | 用十多个领域教师的全词表反向 KL 整合能力。末层教师 hidden state 按需重构 logits。见 §5.1.2、§5.2.2。 |
| DeepSeek-V4.1-Flash | 最终 OPD 使用四十多个教师，支持异构架构、异步生成和配方动态切换。见 §5.2.4。 |
| GLM-4.5 | Agent 专家以经过 RL 改进的模型替换冷启动监督数据，迭代 SFT 与 RL。见 Agent Expert 小节。 |

## 10. 后续技术发展

异步训练把吞吐问题转化为行为版本和环境版本的管理问题。可以按配置版本和 rollout 年龄分桶报告完成率、KL 与有效样本量，识别策略延迟或教师切换对更新的影响。长时任务中，可把上下文压缩也纳入策略与环境的轨迹协议，测量压缩前后工具成功率、回滚率和总 token。迭代自我改进可用固定留出任务对比每轮数据筛选前后的覆盖率与成功率，并核对性能增益是否来自真实状态改变。跨教师异构进一步扩展到 tokenizer 不同时，需要动作映射、共享字符串事件或序列级目标，逐 token KL 的等价性需要重新论证。[DeepSeek-V4.1 §5.2.4](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf)

## 11. 原始论文及源码链接

- Hinton 等，软标签与温度缩放，§2。Kim 与 Rush，序列级目标，§3–4。[Distilling the Knowledge in a Neural Network](https://arxiv.org/abs/1503.02531) · [Sequence-Level Knowledge Distillation](https://arxiv.org/abs/1606.07947)
- 学生采样与散度选择、反向 KL 及其策略梯度实现。[GKD §2–3](https://arxiv.org/abs/2306.13649) · [MiniLLM §2–3](https://arxiv.org/abs/2306.08543) · [Thinking Machines Lab, On-Policy Distillation](https://thinkingmachines.ai/blog/on-policy-distillation/)
- 本地 `research/qwen/papers/qwen3.txt` 与 `qwen3-coder-next.txt`。分别核查 §4.5、表 21，以及 §4.2.4 的奖励防作弊。[Qwen3 Technical Report](https://arxiv.org/html/2505.09388) · [Qwen3-Coder-Next Technical Report](https://arxiv.org/html/2603.00729)
- 本地 `research/deepseek/deepseek-v3-2/paper_extracted.txt`、`deepseek-v4/paper_extracted.txt`、`deepseek-v4-1-flash/paper_extracted.txt`。分别定位 §3.2、§5.1.2 与 §5.2.2、§5.1.3 与 §5.2.4。[DeepSeek-V3.2](https://arxiv.org/html/2512.02556) · [DeepSeek-V4](https://arxiv.org/html/2606.19348) · [DeepSeek-V4.1](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf)
- 迭代生成、筛选及自蒸馏。GLM-4.5 对应本地 `research/glm/papers/glm-4-5.txt` 的 Agent Expert 小节。[STaR](https://arxiv.org/abs/2203.14465) · [GLM-4.5 Technical Report](https://arxiv.org/html/2508.06471)
- 官方提示协议与 HF 模型适配源码。[DeepSeek-V4.1 官方发布](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/tree/main/encoding) · [deepseek-recipe](https://github.com/deepseek-ai/deepseek-recipe) · [Transformers Qwen3 `modeling_qwen3.py`](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modeling_qwen3.py)
