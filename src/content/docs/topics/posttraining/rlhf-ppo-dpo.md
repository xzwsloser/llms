---
title: "经典对齐与偏好优化算法演进：RM、RLHF、PPO、DPO 与 SimPO/KTO/ORPO"
description: "从 Bradley–Terry 奖励建模与 KL 正则最优策略出发，推导 PPO、DPO 及后续偏好目标，并对照论文与 TRL 实现。"
sidebar: { order: 1 }
---

> **资料检索日期**：2026-12-04
>
> **溯源范围**：原始论文、模型技术报告与 Hugging Face TRL v0.19.1。

## 1. 技术背景与研究动机

预训练拟合文本分布，监督微调（SFT）学习示范回答，偏好对齐则利用人类对候选回答的比较或评价。给定同一提示 $x$，标注员通常较容易比较两个答案的帮助性、真实性或安全性，却难以给出跨提示统一标定的绝对效用。InstructGPT §3.1 将示范、成对比较与在线策略更新组织为 SFT、奖励模型（RM）和 PPO 三个阶段。[InstructGPT §3.1](https://arxiv.org/html/2203.02155#S3.SS1)

## 2. 原有方法存在的问题

SFT 对示范进行最大似然拟合，训练目标里缺少对被拒答案的显式比较。单独最大化学习所得奖励会让策略偏向 RM 评分高的输出。在新策略访问的数据区域超出 RM 的标注覆盖时，评分提升可能脱离真实偏好。经典方案以冻结参考策略限制分布漂移，代价是训练需维护采样、评分、优势估计和多轮更新。固定偏好数据上的直接方法省去在线 rollout，但其学习信号仍由数据覆盖和标注质量决定。[InstructGPT §3.5](https://arxiv.org/html/2203.02155#S3.SS5) · [DPO §3–4](https://arxiv.org/html/2305.18290)

## 3. 核心思想

- **RM 与 RLHF/PPO**从比较数据拟合序列打分器，再对当前策略生成的回答计算奖励。冻结参考策略定义长期 KL 锚点，旧策略定义本轮 PPO 更新的局部基线。
- **DPO**把 KL 正则最优策略与奖励的对应关系代回成对似然，直接更新策略，用同提示下的奖励差消去归一化项。
- **SimPO、KTO、ORPO**分别采用每 token 平均分与固定间隔、二元标签与 KL 基准、以及 SFT 与对数赔率差联合训练。三者改变了统计目标或训练信号。[SimPO §2](https://arxiv.org/html/2405.14734) · [KTO §4](https://arxiv.org/html/2402.01306) · [ORPO §4](https://arxiv.org/html/2403.07691)

## 4. 数学公式与推导

### 4.1 Bradley–Terry 与奖励模型

设 $y_w$ 是同一提示下的偏好回答，$y_l$ 是拒绝回答，$\sigma$ 是 sigmoid。Bradley–Terry 用正权重 $\exp r_\phi(x,y)$ 表示候选的相对强度。将成对胜负赔率写成强度比，归一化得到胜率和负对数似然。

$$
\begin{aligned}
p_\phi(y_w\succ y_l\mid x)
&=\frac{\exp r_\phi(x,y_w)}{\exp r_\phi(x,y_w)+\exp r_\phi(x,y_l)}
=\sigma(\Delta r_\phi),\\
\Delta r_\phi&=r_\phi(x,y_w)-r_\phi(x,y_l),\\
\mathcal{L}_{\mathrm{RM}}
  &=-\mathbb{E}_{\mathcal{D}}\bigl[\log\sigma(\Delta r_\phi)\bigr],\\
\nabla_\phi\mathcal{L}_{\mathrm{RM}}
  &=-\mathbb{E}_{\mathcal{D}}\bigl[\sigma(-\Delta r_\phi)\nabla_\phi\Delta r_\phi\bigr].
\end{aligned}
$$

同一提示的两项加上任意 $c(x)$，胜率保持相同。偏好数据识别的是奖励差，奖励绝对零点需要另选。若训练集可被严格排序，扩大分差可持续减小经验损失，因而较低的训练损失本身无法保证分数已校准。InstructGPT 将同一提示的候选比较组织在一起并对 RM 输出进行平移。Llama 2 分别训练帮助性和安全性 RM，并研究了按偏好强度设定的间隔 $m$，即把 logit 改成 $\Delta r_\phi-m$。[InstructGPT §3.5](https://arxiv.org/html/2203.02155#S3.SS5) · [Llama 2 §3.2.2](https://arxiv.org/html/2307.09288)

### 4.2 KL 惩罚下的最优策略

令 $q=\pi_{\mathrm{ref}}$ 为冻结参考策略，$\beta>0$。对每个 $x$，在 $q$ 的支持集上优化序列分布，假设指数矩有限。对固定提示 $x$，硬约束形式为在 $D_{\mathrm{KL}}\bigl(\pi(\cdot\mid x)\Vert q(\cdot\mid x)\bigr)\le\varepsilon$ 下最大化期望奖励。下式中的 $\beta$ 可视为约束活跃且对应乘子为正时的拉格朗日乘子，也可作为独立设定的正则系数。有限 KL 要求 $\pi$ 对 $q$ 绝对连续。

$$
J_x(\pi)=\sum_y \pi(y\mid x)r(x,y)
-\beta\sum_y\pi(y\mid x)\log\frac{\pi(y\mid x)}{q(y\mid x)}.
$$

固定 $x$ 并简记 $\pi_y=\pi(y\mid x)$、$q_y=q(y\mid x)$、$r_y=r(x,y)$，对归一化约束加入 $\eta(1-\sum_y\pi_y)$，内点一阶条件为 $r_y-\beta(\log(\pi_y/q_y)+1)-\eta=0$。指数化后公共因子由归一化确定。

$$
Z(x)=\sum_y q(y\mid x)e^{r(x,y)/\beta},\qquad
\pi^*(y\mid x)=\frac{q(y\mid x)e^{r(x,y)/\beta}}{Z(x)}.
$$

取对数并代回，可直接证明全局最优性。KL 非负且仅在两分布相同时为零，因此在上述条件下最优分布唯一。闭式表达在分布空间成立，神经网络参数化策略还受模型表达能力约束。

$$
J_x(\pi)=\beta\log Z(x)-\beta D_{\mathrm{KL}}(\pi(\cdot\mid x)\Vert\pi^*(\cdot\mid x)).
$$

实际 rollout 可用自回归分解计算完整序列上采样得到的 log-ratio。对当前策略采样且按同一终止规则定义序列时，它的期望等于序列级 KL。单条轨迹的 log-ratio 可以为负。

$$
\log\frac{\pi(y\mid x)}{q(y\mid x)}
=\sum_{t=1}^{T}\log\frac{\pi(y_t\mid x,y_{<t})}{q(y_t\mid x,y_{<t})}.
$$

经典实现把每步 $-\beta\log(\pi_{\mathrm{old}}/q)$ 作为 rollout 的 KL 奖励，并在终止位置加 $r_\phi(x,y)$。该分解对应未折扣的序列目标。非单位折扣、奖励白化和终止惩罚会改变实际更新所用的信号。[DPO §4、附录 A](https://arxiv.org/html/2305.18290) · [InstructGPT §3.5](https://arxiv.org/html/2203.02155#S3.SS5)

### 4.3 PPO Clipped Surrogate 与 GAE

令状态 $s_t=(x,y_{<t})$，动作 $a_t=y_t$。期望取 rollout 中的有效动作位置。每轮由快照 $\pi_{\mathrm{old}}$ 生成数据，缓存旧动作对数概率。在优势固定时，用重要性比 $\rho_t$ 修正单步动作概率，随后取两个代理项的较小值。

$$
\begin{aligned}
\rho_t(\theta)&=\exp\big(\log\pi_\theta(a_t\mid s_t)-\log\pi_{\mathrm{old}}(a_t\mid s_t)\big),\\
L^{\mathrm{CLIP}}(\theta)
  &=\mathbb{E}_t\!\left[\min\!\left\{\rho_t(\theta)\hat A_t,\;
    \operatorname{clip}\bigl(\rho_t(\theta),1-\varepsilon,1+\varepsilon\bigr)\hat A_t
    \right\}\right].
\end{aligned}
$$

$\hat A_t>0$ 时，有利方向是提高动作概率，超过上界后该样本的代理收益截平。$\hat A_t<0$ 时，有利方向是降低概率，跌破下界后截平。不利方向仍保留相应损失。比值裁剪作用在采样动作的代理目标上，实际策略 KL 并无由 $\varepsilon$ 给出的硬上界。实现最小化负代理目标，可加价值回归与可选熵正则。[PPO §3、§5](https://arxiv.org/abs/1707.06347)

记 $R_t$ 为本轮固定的逐步奖励，$m_t$ 为状态 $s_{t+1}$ 的 bootstrap 标记，真实终止时取零。对当前采样段的最后一个有效动作 $T$，递推边界为 $\hat A_{T+1}=0$。采样段若仅因时间上限而截断，最后一个 TD 残差仍可使用 $V_{\mathrm{old}}(s_{T+1})$。对 $k$ 步回报减 $V(s_t)$，展开相邻价值项后，得到沿轨迹累加的 TD 残差。以 $(1-\lambda)\lambda^{k-1}$ 混合不同步长，有限轨迹把剩余权重归给最长回报。第 $l$ 个残差的权重是所有包含它的步长权重之和，再乘折扣 $\gamma^l$，因此为 $(\gamma\lambda)^l$，跨终止时由继续标记截断。

$$
\begin{aligned}
\delta_t &= R_t+\gamma m_t V_{\mathrm{old}}(s_{t+1})-V_{\mathrm{old}}(s_t),\\
\hat A_t &= \sum_{l=0}^{T-t}(\gamma\lambda)^l
  \left(\prod_{j=0}^{l-1}m_{t+j}\right)\delta_{t+l}\\
&=\delta_t+\gamma\lambda m_t\hat A_{t+1},\\
\hat V_t &= V_{\mathrm{old}}(s_t)+\hat A_t .
\end{aligned}
$$

$\lambda=0$ 仅用一步 TD，$\lambda=1$ 得到折扣回报减基线，时间上限截断时可用末状态价值 bootstrap。padding 只用于对齐张量，终止与有效 token 的 mask 需要分别处理。价值回归使用未白化的 $\hat V_t$，策略优势可在有效 token 上标准化。[GAE §3](https://arxiv.org/abs/1506.02438) · [PPO §5](https://arxiv.org/abs/1707.06347)

### 4.4 DPO 消去配分函数与梯度

反解第 4.2 节的最优策略，得到等价奖励。给同一提示的两个候选分别代入，$\beta\log Z(x)$ 在差分中精确抵消。因此只需对四个已观测的序列对数概率求值。

$$
\begin{aligned}
r(x,y)&=\beta\log\frac{\pi^*(y\mid x)}{q(y\mid x)}+\beta\log Z(x),\\
r(x,y_w)-r(x,y_l)
&=\beta\left[
\log\frac{\pi^*(y_w\mid x)}{q(y_w\mid x)}
-\log\frac{\pi^*(y_l\mid x)}{q(y_l\mid x)}
\right].
\end{aligned}
$$

换用可训练的 $\pi_\theta$，定义隐式奖励 $\hat r_\theta(x,y)=\beta\log(\pi_\theta(y\mid x)/q(y\mid x))$。在参考支持覆盖策略的前提下，$\sum_y q(y\mid x)e^{\hat r_\theta(x,y)/\beta}=1$，因此该表达选择了等价奖励类中 $Z=1$ 的代表。记 $\ell_\theta(y)=\sum_t\log\pi_\theta(y_t\mid x,y_{<t})$，仅累计回答 token，并令 $u_\theta=\hat r_\theta(x,y_w)-\hat r_\theta(x,y_l)$。

$$
\begin{aligned}
\mathcal{L}_{\mathrm{DPO}}&=-\mathbb{E}_{\mathcal{D}}\log\sigma(u_\theta),\\
\nabla_\theta\mathcal{L}_{\mathrm{DPO}}
&=-\beta\mathbb{E}_{\mathcal{D}}\left[\sigma(-u_\theta)
  \left(\nabla_\theta\ell_\theta(y_w)-\nabla_\theta\ell_\theta(y_l)\right)\right].
\end{aligned}
$$

梯度下降对这对样本施加提高胜者、压低败者的相对方向。权重 $\sigma(-u_\theta)$ 在排序反转时趋于一，在胜者的相对收益已经很高时衰减。共享参数和 softmax 耦合意味着单步更新未必分别提高胜者的绝对概率、降低败者的绝对概率。冻结参考项自身没有梯度，却会改变每对样本的权重。$\beta$ 在原问题里控制奖励到策略的温度，在训练损失里同时缩放 logit 和梯度，单凭它无法预测有限数据上最终测得的 KL。[DPO §4–5、附录 A](https://arxiv.org/html/2305.18290)

### 4.5 SimPO、KTO、ORPO

**SimPO**以回答 token 平均对数概率作为打分。令 $\gamma_{\mathrm{s}}$ 为固定偏好间隔，$T_y$ 由回答 mask 计数。平均值使重复累加负 log-prob 引起的直接长度依赖减弱，但不同长度的生成仍可能获得不同平均分。

$$
\begin{aligned}
s_\theta(x,y)&=\frac{\beta}{T_y}\ell_\theta(y),\\
\mathcal{L}_{\mathrm{SimPO}}
  &=-\mathbb{E}_{\mathcal{D}}\bigl[
    \log\sigma\bigl(s_\theta(x,y_w)-s_\theta(x,y_l)-\gamma_{\mathrm{s}}\bigr)\bigr].
\end{aligned}
$$

每对样本的决策边界从分差零移至 $\gamma_{\mathrm{s}}$，梯度对单条回答的 token 总和再乘 $1/T_y$。目标不需要参考模型，且其归一化与固定间隔改变了 DPO 原有的奖励参数化。[SimPO §2](https://arxiv.org/html/2405.14734)

**KTO**接收单条回答的 desirable 或 undesirable 标签。令 $h_\theta(x,y)=\beta\log\bigl(\pi_\theta(y\mid x)/q(y\mid x)\bigr)$，理论基准为 $z_\theta(x)=\beta D_{\mathrm{KL}}\bigl(\pi_\theta(\cdot\mid x)\Vert q(\cdot\mid x)\bigr)$。记 $b\in\{0,1\}$ 为二元偏好标签，$b=1$ 表示 desirable。更新中对基准停止梯度，令 $\Delta_\theta=h_\theta(x,y)-\operatorname{sg}(z_\theta(x))$。论文另给出批内近似，应区分理论 KL 与有限批估计。

$$
\begin{aligned}
\mathcal{L}_{\mathrm{KTO}}(\theta)
  &=\mathbb{E}_{(x,y,b)\sim\mathcal{D}}\!\left[
    b\,\lambda_D\bigl(1-\sigma(\Delta_\theta)\bigr)\right.\\
  &\qquad\left.{}+(1-b)\lambda_U\bigl(1-\sigma(-\Delta_\theta)\bigr)\right].
\end{aligned}
$$

$\lambda_D,\lambda_U$ 调节不同标签的权重。KTO 保留冻结参考，允许每个提示只有一个已标注回答。相对于 DPO 的负对数 sigmoid，KTO 的有界单样本损失在 sigmoid 两端都可能出现小梯度。[KTO §4 与算法实现说明](https://arxiv.org/html/2402.01306)

**ORPO**令 $g_\theta(x,y)=\exp(\ell_\theta(y)/T_y)$ 为 token 概率的几何均值，并以 $\log g-\log(1-g)$ 定义该分数的对数赔率，偏好惩罚与胜者 SFT 交叉熵联合计算。

$$
\begin{aligned}
o_\theta(x,y)&=\log g_\theta(x,y)-\log\bigl(1-g_\theta(x,y)\bigr),\\
\mathcal{L}_{\mathrm{ORPO}}
&=\mathbb{E}_{\mathcal{D}}\big[\mathcal{L}_{\mathrm{SFT}}(x,y_w)
-\lambda_{\mathrm{OR}}\log\sigma(o_\theta(x,y_w)-o_\theta(x,y_l))\big].
\end{aligned}
$$

若令 $s=\ell_\theta(y)/T_y$，则 $\mathrm{d}o_\theta/\mathrm{d}s=1/(1-e^s)$，可见赔率相对平均 log-prob 对高 $g_\theta$ 的变化更敏感。SFT 项提供胜者的绝对似然信号，偏好项提供相对排序信号，$\lambda_{\mathrm{OR}}$ 控制两者权重。ORPO 和 SimPO 都可省去冻结参考，但使用不同评分变换和组合目标。[ORPO §4、附录 A](https://arxiv.org/html/2403.07691)

## 5. 算法流程（含 SVG 流程图）

[![RM、在线 PPO 与离线偏好优化的张量流程](/llms/diagrams/topics/rlhf-ppo-dpo.svg)](/llms/diagrams/topics/rlhf-ppo-dpo.svg)

图 1。$B$ 为 PPO 提示数，$T$ 为回答 token 槽位数，$P$ 为离线偏好对数。四个逻辑模型沿在线路径协作，离线路径从静态偏好对计算选定目标。点击图可查看原始 SVG。图中把终止打分放在奖励汇聚节点，具体索引由实现的终止与 padding 规范决定。[InstructGPT §3.1](https://arxiv.org/html/2203.02155#S3.SS1) · [DPO §4](https://arxiv.org/html/2305.18290) · [TRL PPOTrainer v0.19.1](https://github.com/huggingface/trl/blob/v0.19.1/trl/trainer/ppo_trainer.py)

## 6. 关键代码实现（区分官方源码、HF 实现与内核伪代码/Triton/CUDA 实现）

| 来源 | 定位 | 与公式的对应 |
| --- | --- | --- |
| OpenAI、Meta 论文 | InstructGPT §3.5，Llama 2 §3.2.2–3.2.3 | 记录各自模型的训练方法。InstructGPT 的 PPO-ptx 含预训练似然项，Llama 2 报告迭代拒绝采样和 PPO。 |
| DPO 作者代码 | `eric-mitchell/direct-preference-optimization` 的 `trainers.py::preference_loss` | 从策略和参考的胜负分差构造 logistic loss。 |
| Hugging Face TRL | `ppo_trainer.py::PPOTrainer.train` | rollout 保存 `logprobs`、`ref_logprobs` 与 values。逐步 KL 惩罚与末端 score 相加，反向递推 `lastgaelam`，由原始优势与 values 得到 returns。随后白化策略优势，多轮计算新旧概率比与裁剪损失。 |
| Hugging Face TRL | `dpo_trainer.py::DPOTrainer.concatenated_forward`、`compute_ref_log_probs`、`dpo_loss` | 拼接 chosen/rejected，按回答 mask 汇总 log-prob，计算或读取参考 log-prob。默认 sigmoid 目标使用策略与参考的 log-ratio 差。 |

在 TRL v0.19.1 的 PPO 中，令 $d_t=\log q(a_t\mid s_t)-\log\pi_{\mathrm{old}}(a_t\mid s_t)$，`k1` 是 $-d_t$，`k3` 是 $e^{d_t}-1-d_t$。在两分布共同支持且旧策略采样时，$e^{d_t}$ 的条件期望为一，两种估计的期望相同。源码区分策略 token mask 与价值或末端奖励可用位置，分数索引在预留后一格时可以取后一格，超出张量时回落到末格。价值损失也对新旧 value 差施加独立裁剪。DPO 的参考缓存对应固定模型、输入模板、截断和 mask，预处理变更后需重算才能保持含义一致。[TRL PPOTrainer](https://github.com/huggingface/trl/blob/v0.19.1/trl/trainer/ppo_trainer.py) · [TRL DPOTrainer](https://github.com/huggingface/trl/blob/v0.19.1/trl/trainer/dpo_trainer.py) · [DPO 作者实现](https://github.com/eric-mitchell/direct-preference-optimization/blob/main/trainers.py)

以下是独立的算子级张量伪代码。token 对数概率已完成因果移位和 gather，形状为 `[2P, T]`。实际模型前向还包含 prompt 上下文。

~~~python
# 仅对回答位置求和，避免 padding 或提示进入分差
sequence_lp = token_lp.masked_fill(~completion_mask, 0).sum(dim=-1)
chosen_lp, rejected_lp = sequence_lp.chunk(2)
with torch.no_grad():
    ref_gap = ref_chosen_lp - ref_rejected_lp
logit = beta * (chosen_lp - rejected_lp - ref_gap)
loss = -torch.nn.functional.logsigmoid(logit).mean()
~~~

## 7. 时间和空间复杂度分析

设每段总长度 $L$ 包括提示和回答，层数 $H$，隐藏宽度 $d_{\mathrm{model}}$，词表大小 $V$。典型稠密 Transformer 的单批全序列 forward 主项为 $O(BH(Ld_{\mathrm{model}}^2+L^2d_{\mathrm{model}})+BLd_{\mathrm{model}}V)$，最后一项为策略词表投影。RM 与 Critic 的标量头省去词表投影。rollout 自回归生成有 $T$ 次顺序解码，KV cache 复用历史 K/V，单步 attention 随已缓存长度线性增加。PPO 对每个 rollout 执行 Ref、RM 和 Critic 初次前向，再执行 $E$ 轮 Actor/Critic minibatch 前后向。GAE 的时间与空间均为 $O(BT)$。DPO 通常对 $2P$ 条序列做策略前后向和参考前向，预计算后每对仅需存两个参考标量。SimPO、ORPO 可省去该参考前向。全长 padding、生成与训练 microbatch、是否保留全词表 logits 都影响峰值。[TRL PPOTrainer](https://github.com/huggingface/trl/blob/v0.19.1/trl/trainer/ppo_trainer.py) · [TRL DPOTrainer](https://github.com/huggingface/trl/blob/v0.19.1/trl/trainer/dpo_trainer.py)

**PPO 四模型账本。**设模型参数量为 $N_A,N_C,N_F,N_R$，分别对应 Actor、Critic、Ref 与 RM。以下按单份未分片、无 offload 的示例配置计算，使用 BF16 权重与梯度、FP32 主权重，以及 FP32 Adam 两个矩估计。单位为 byte/参数。

| 逻辑模型 | 权重 | 梯度 | 主权重 | Adam 两矩 | 持久状态 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Actor | 2 | 2 | 4 | 8 | 16 |
| Critic | 2 | 2 | 4 | 8 | 16 |
| Ref | 2 | 0 | 0 | 0 | 2 |
| RM | 2 | 0 | 0 | 0 | 2 |

$$
M_{\mathrm{states}}=16(N_A+N_C)+2(N_F+N_R)\quad\text{bytes}.
$$

四个模型若均为 70 亿参数，持久状态合计 252 GB，约 234.7 GiB。该数是指定精度下的假设示例。若实现采用 FP32 梯度或省去独立主权重，应替换相应列。例如将梯度从 2 改成 4 byte，每个可训练参数增 2 byte。旧策略由 rollout 缓存的选中 token log-prob 提供分母，无需额外常驻一份旧权重。单条 KL/RM 分数和缓存的 values、rewards、advantages、returns、多种 mask 等占 $O(BT)$，依实际 dtype 及共存生命周期计数。

峰值还需计入 Actor 与 Critic 反向激活、生成 KV cache、未融合的词表 logits、通信与临时缓冲。以 $H$ 层、$n_{\mathrm{kv}}$ 个 KV 头、头宽 $d_h$、每元素 $b$ byte 的满缓存为例，KV 占 $2BHLn_{\mathrm{kv}}d_hb$ byte，系数 2 来自 K 与 V。按阶段统计峰值时，只叠加对应时刻共存的分配。ZeRO/FSDP 会改变持久状态的分片比例，但 all-gather、prefetch 和生成期间的参数收集仍可能制造局部峰值。共享骨干、PEFT 或 offload 同样需要依据实际训练与 rollout 配置重算。[TRL PPOTrainer 模型初始化与 rollout](https://github.com/huggingface/trl/blob/v0.19.1/trl/trainer/ppo_trainer.py)

## 8. 优势与局限

| 方法 | 主要优势 | 关键边界 |
| --- | --- | --- |
| RM + PPO | 能在新采样分布上反复获得奖励，可混合多类反馈并跟踪策略漂移 | 训练系统成本高，对 RM 泛化、KL 系数和价值估计敏感 |
| DPO | 在成对数据上计算监督式损失，固定参考可预计算 | 对偏好数据覆盖、参考分布和回答 mask 敏感 |
| SimPO | 移除参考前向，直接优化长度归一化分差 | 仍依赖成对标签、平均分口径与 margin 标定 |
| KTO | 可用单条二元反馈，允许调整正负权重 | 参考前向及 KL 基准估计增加成本和方差 |
| ORPO | 联合胜者 SFT 与相对排序，移除参考模型 | 对 SFT 与赔率项权重、数值稳定性及样本配对敏感 |

在同一模型和评估集上比较时，应区分训练偏好准确率、人工胜率、输出长度和部署任务的失败率。训练对上的排序改善只说明样本内目标改善。[DPO §6](https://arxiv.org/html/2305.18290) · [SimPO §3](https://arxiv.org/html/2405.14734) · [ORPO §6–7](https://arxiv.org/html/2403.07691)

## 9. 实际使用该技术的代表性模型

- **InstructGPT**使用人类示范进行 SFT，从人类排序训练 RM，再用 PPO 更新策略。PPO-ptx 变体加入预训练数据的对数似然梯度，以减轻部分公开任务上的性能回退。[InstructGPT §3.5、§4](https://arxiv.org/html/2203.02155)
- **Llama 2-Chat**的迭代 RLHF 使用帮助性和安全性 RM，报告拒绝采样与 PPO 两种微调方案，更新数据与策略版本。技术报告将两种方案放在同一迭代流程中描述。[Llama 2 §3.2.2–3.2.3](https://arxiv.org/html/2307.09288)
- **DPO、SimPO 与 ORPO 论文模型**分别提供摘要与对话实验、基于 Llama 3/Mistral 的对齐实验，以及基于 Phi-2、Llama 2、Mistral 的 ORPO 实验。这里的模型名称指论文实验所用骨干或模型变体。[DPO §6](https://arxiv.org/html/2305.18290) · [SimPO §3](https://arxiv.org/html/2405.14734) · [ORPO §5–6](https://arxiv.org/html/2403.07691)

## 10. 后续技术发展

一条演进路径持续更新偏好对的来源。策略生成新候选后，可用人工或模型评审获得新标签，再进行直接偏好优化，缓解固定数据与部署采样之间的分布差异。另一条路径保留在线强化学习，通过组内相对奖励构造优势，省去单独的价值网络。DeepSeekMath 的 GRPO 属于后者。两条路径分别在反馈覆盖、在线采样成本和优化状态之间作出不同取舍。[Online DPO 文档](https://huggingface.co/docs/trl/v0.19.1/online_dpo_trainer) · [DeepSeekMath §4.1](https://arxiv.org/abs/2402.03300)

## 11. 原始论文及源码链接

以下资料的复核日期为 2026-12-04。

- Bradley 与 Terry，1952，成对比较模型。[Rank Analysis of Incomplete Block Designs](https://doi.org/10.1093/biomet/39.3-4.324)
- Ouyang 等，2022，InstructGPT 方法与数据见 §3，结果见 §4。[arXiv:2203.02155](https://arxiv.org/abs/2203.02155)
- Touvron 等，2023，Llama 2-Chat 的 SFT 与 RLHF 见 §3。[arXiv:2307.09288](https://arxiv.org/abs/2307.09288)
- Schulman 等，2017，PPO 裁剪目标见 §3，算法见 §5。[arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
- Schulman 等，2015，GAE 推导见 §3。[arXiv:1506.02438](https://arxiv.org/abs/1506.02438)
- Rafailov 等，2023，DPO 闭式解与梯度见 §4 和附录。[arXiv:2305.18290](https://arxiv.org/abs/2305.18290) · [作者实现](https://github.com/eric-mitchell/direct-preference-optimization)
- Meng 等，2024，SimPO 的长度归一化目标与 margin 见 §2。[arXiv:2405.14734](https://arxiv.org/abs/2405.14734)
- Ethayarajh 等，2024，KTO 的效用与优化见 §4。[arXiv:2402.01306](https://arxiv.org/abs/2402.01306)
- Hong 等，2024，ORPO 的联合损失与梯度见 §4、附录 A。[arXiv:2403.07691](https://arxiv.org/abs/2403.07691)
- Hugging Face TRL v0.19.1，训练器源码。[PPOTrainer](https://github.com/huggingface/trl/blob/v0.19.1/trl/trainer/ppo_trainer.py) · [DPOTrainer](https://github.com/huggingface/trl/blob/v0.19.1/trl/trainer/dpo_trainer.py)
