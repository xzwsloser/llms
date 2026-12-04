---
title: "推理强化学习算法演进：RLVR、GRPO、Dr. GRPO、DAPO、GSPO 与 CISPO"
description: "从可验证奖励和组内基线出发，推导推理强化学习中的长度归约、梯度裁剪、序列比率与采样成本。"
---

> **资料检索日期**：2026-12-04
>
> **溯源范围**：DeepSeekMath、DeepSeek-R1、Dr. GRPO、DAPO、GSPO 与 MiniMax-M1 原文及代表性实现。

## 1. 技术背景与研究动机

RLVR（Reinforcement Learning with Verifiable Rewards）用规则或执行结果对模型输出打分，例如验证数学答案等价、运行代码测试。它定义奖励来源，GRPO 等算法定义策略如何更新。DeepSeekMath §4 同时研究结果奖励模型与过程奖励模型。DeepSeek-R1-Zero §2 将规则化正确性、格式奖励与 GRPO 结合，直接在 DeepSeek-V3-Base 上训练。完整 R1 另含冷启动及采用模型奖励的阶段。[DeepSeekMath](https://arxiv.org/html/2402.03300) · [DeepSeek-R1](https://arxiv.org/html/2501.12948)

## 2. 原有方法存在的问题

PPO 通常需要价值模型，增加训练状态和前向开销。同题采样可以用组内比较替代 critic，但随机长度、组标准差会重加权，组内全同分又缺少学习信号。长推理容易累积行为与训练策略的概率偏差。MoE 模型即使在同一参数版本，推理和训练侧的专家路由或数值路径也可能不同。达到生成上限的样本还混合了推理错误和答案来不及输出等事件。[Dr. GRPO §3.1](https://arxiv.org/html/2503.20783) · [DAPO §3](https://arxiv.org/html/2503.14476) · [GSPO §3、§5](https://arxiv.org/html/2507.18071)

## 3. 核心思想

| 方法 | 改动 | 作用 |
| --- | --- | --- |
| RLVR | 用可验证结果生成奖励 | 决定优化信号及其覆盖范围 |
| GRPO | 同题采样、组内居中及标准化 | 用多个响应估计相对优势 |
| Dr. GRPO | 移除标准差，换用固定长度分母 | 去除两处样本依赖的归一化 |
| DAPO | Clip-Higher、动态补采、整批 token 均值、超长塑形 | 调整门控、采样分布与长度代价 |
| GSPO | 长度归一化序列比率 | 按响应整体裁剪 |
| CISPO | 对截断的 token IS 权重停止梯度 | 限制权重并保留越界 token 更新 |

MiniMax-M1 的 CISPO 报告早于 GSPO。两者分别修改权重和裁剪粒度。[MiniMax-M1 §3.1](https://arxiv.org/html/2506.13585) · [GSPO §4](https://arxiv.org/html/2507.18071)

## 4. 数学公式与推导

### 4.1 RLVR：终止奖励与策略梯度

设题目为 $q$，响应为 $y=(y_1,\ldots,y_T)$，长度为 $T$，动作前的状态为 $h_t=(q,y_{<t})$。概率分解纳入可训练的终止动作，$R(q,y)$ 为终局奖励。对策略概率求导并使用 score-function 恒等式，得到

$$
\begin{aligned}
\pi_\theta(y\mid q)
  &=\prod_{t=1}^{T}\pi_\theta(y_t\mid h_t),\\
u_t&=\nabla_\theta\log\pi_\theta(y_t\mid h_t),\\
J(\theta)&=\mathbb{E}_{q\sim P,\,y\sim\pi_\theta(\cdot\mid q)}[R(q,y)],\\
\nabla_\theta J(\theta)
  &=\mathbb{E}_{q\sim P,\,y\sim\pi_\theta(\cdot\mid q)}
    \left[R(q,y)\sum_{t=1}^{T}u_t\right].
\end{aligned}
$$

条件于当前前缀，score 的期望为零，因为它等于归一化动作概率和的梯度。因此只依赖状态的基线可从回报中减去。沿任意参数方向 $v$，令 $U=v^\top\sum_{t=1}^{T}u_t$。在 $\mathbb{E}[U^2\mid q]>0$ 时，最小化条件二阶矩可得最优常数基线

$$
b^\star(q)
=\underset{b}{\arg\min}\ \mathbb{E}[(R-b)^2 U^2\mid q]
=\frac{\mathbb{E}[RU^2\mid q]}{\mathbb{E}[U^2\mid q]}.
$$

组均值估计的是条件平均奖励，基线的实际降方差效果还取决于奖励与 score 范数的关系。设 $\mu$ 为覆盖目标策略支持集的行为策略。整条轨迹的精确换测度，以及其 token 比率分别为

$$
\begin{aligned}
\rho_\theta(y\mid q)
  &=\frac{\pi_\theta(y\mid q)}{\mu(y\mid q)}
   =\prod_{t=1}^{T}r_t(\theta),\\
r_t(\theta)
  &=\exp\!\left[\log\pi_\theta(y_t\mid h_t)-\log\mu(y_t\mid h_t)\right].
\end{aligned}
$$

用 $\rho_\theta$ 加权可把整个行为轨迹的期望变换到目标分布。单 token 比率只纠正给定前缀的当前动作分布，前缀与后续奖励仍来自行为分布。若固定长度下比率独立同分布，且一、二阶矩分别为 $1$ 和 $m_2$，则乘积方差为 $m_2^T-1$。该简化解释长序列的权重扩张，真实自回归比率中还存在依赖。

### 4.2 GRPO：组内优势与逐 token 裁剪

对每道题采样 $G$ 条响应，长度记为 $T_i$。用 $h_{i,t}=(q,y_{i,<t})$ 表示第 $i$ 条响应在第 $t$ 步的前缀，$r_{i,t}(\theta)$ 与 $u_{i,t}$ 分别为相应 token 的概率比和 score，行为策略 $\mu$ 冻结。以下用总体组方差举例，$\delta>0$ 为稳定项，$r_{\min}=1-\varepsilon_{\mathrm{low}}$ 与 $r_{\max}=1+\varepsilon_{\mathrm{high}}$ 为裁剪界。

$$
\begin{aligned}
\bar{R}&=\frac{1}{G}\sum_{i=1}^{G}R_i,
  & s_R^2&=\frac{1}{G}\sum_{i=1}^{G}(R_i-\bar{R})^2,\\
A_i&=\frac{R_i-\bar{R}}{s_R+\delta},
  & f(r,A)&=\min\bigl\{rA,\operatorname{clip}(r,r_{\min},r_{\max})A\bigr\}.
\end{aligned}
$$

DeepSeekMath §4.1 的结果监督把同一 $A_i$ 广播到有效 token，并使用参考策略 KL 代理。过程监督将当前位置之后各步的归一化奖励相加，从而获得随位置变化的优势。R1 报告的 GRPO 公式使用响应记号，下式的逐 token 写法来自 DeepSeekMath。[DeepSeekMath §4.1.1–4.1.4](https://arxiv.org/html/2402.03300) · [DeepSeek-R1 §2.1](https://arxiv.org/html/2501.12948)

$$
\begin{aligned}
J_{\mathrm{GRPO}}(\theta)
  &=\mathbb{E}\!\left[
     \frac{1}{G}\sum_{i=1}^{G}\frac{1}{T_i}\sum_{t=1}^{T_i}
     \bigl(f(r_{i,t},A_i)-\beta k(x_{i,t})\bigr)\right],\\
x_{i,t}&=\frac{\pi_{\mathrm{ref}}(y_{i,t}\mid h_{i,t})}
                  {\pi_\theta(y_{i,t}\mid h_{i,t})},
  \qquad k(x)=x-1-\log x.
\end{aligned}
$$

上式对题目与行为策略采样的组取期望。给定前缀且两策略具有相同支持集时，对当前策略采样的动作有 $\mathbb{E}[x\mid h]=1$，从而 $k(x)$ 的条件期望为 $D_{\mathrm{KL}}(\pi_\theta(\cdot\mid h)\Vert\pi_{\mathrm{ref}}(\cdot\mid h))$。固定行为样本直接反传时，$\nabla_\theta k(x)=(1-x)u_t$，这是固定样本代理。优势与行为概率保持固定时，远离裁剪边界的策略项梯度为

$$
\begin{aligned}
\nabla_\theta f(r,A)&=I(r,A)Ar\,u_t,\\
I(r,A)&=\mathbf{1}\!\left\{\neg\bigl[(A>0\land r>r_{\max})\lor(A<0\land r<r_{\min})\bigr]\right\}.
\end{aligned}
$$

正优势遇到过高的比率时停止强化，负优势遇到过低的比率时停止惩罚。负优势的大比率仍可产生大梯度。一次裁剪并不强制更新后的真实比率位于区间内。

### 4.3 Dr. GRPO：长度与难度偏差

记 $U_i=\sum_{t=1}^{T_i}u_{i,t}$ 为第 $i$ 条响应的 token score 之和。on-policy 起点上，等权响应平均中第 $i$ 条产生 $A_iU_i/T_i$。对相同优势和 score，短的正样本每 token 强化更大，长的负样本每 token 惩罚更小。实际长度依赖轨迹，乘以随机的倒数后，常数基线的零期望证明也不再成立。

对零一奖励和组成功率 $\hat p$，混合组的标准差为 $\sqrt{\hat p(1-\hat p)}$。忽略稳定项，正确样本的优势为 $\sqrt{(1-\hat p)/\hat p}$，错误样本为 $-\sqrt{\hat p/(1-\hat p)}$。八条响应仅一条答对时，正确样本的优势为 $\sqrt{7}$。低方差组的差异被放大，组内全对或全错仍无信号。Dr. GRPO 移除标准差和实际响应长度，使用与样本无关的预算 $L_0$。

$$
J_{\mathrm{Dr.GRPO}}^{\mathrm{policy}}(\theta)
=\mathbb{E}\!\left[
  \frac{1}{G L_0}\sum_{i=1}^{G}\sum_{t=1}^{T_i}
  f(r_{i,t},R_i-\bar{R})\right].
$$

有限组含样本自身，需单独核算。在 $G\ge 2$ 且给定题目独立同分布时，排除第 $i$ 条的组均值 $\bar{R}_{-i}$ 与该轨迹的 score 独立，且 $\mathbb{E}[U_i\mid q]=0$，故

$$
\begin{aligned}
R_i-\bar{R}&=\frac{G-1}{G}(R_i-\bar{R}_{-i}),\\
\mathbb{E}[(R_i-\bar{R})U_i\mid q]
  &=\frac{G-1}{G}\mathbb{E}[R_iU_i\mid q].
\end{aligned}
$$

leave-one-out 消除这项整体缩放，基线噪声的条件方差为 $\operatorname{Var}(R\mid q)/(G-1)$。共享同组奖励使各梯度项仍相关。给定题目，若单个梯度投影 Zᵢ 在组内可交换，则均值的条件方差为下式。它说明增加组大小时，不能只根据单轨迹方差按 1/G 外推。

$$
\operatorname{Var}\left(\frac1G\sum_i Z_i\mid q\right)=\frac{\operatorname{Var}(Z_1\mid q)}G+\frac{G-1}G\operatorname{Cov}(Z_1,Z_2\mid q).
$$

期望的无偏性分析限于无裁剪的 on-policy 起点，复用数据时仍受代理目标与裁剪影响。[Dr. GRPO §3、附录 A](https://arxiv.org/html/2503.20783)

### 4.4 DAPO：非对称裁剪、动态采样与超长塑形

Clip-Higher 放宽上界，论文取 $\varepsilon_{\mathrm{low}}=0.20$ 和 $\varepsilon_{\mathrm{high}}=0.28$。将 token 概率从 $p_{\mathrm{old}}$ 提高 $\Delta p$ 时，$r-1=\Delta p/p_{\mathrm{old}}$。低概率分支在相同绝对概率增量下更容易触发上界，放宽上界可延后其更新被门控。下界保持原值。

Dynamic Sampling 保留正确率严格位于 0 与 1 之间的题组。固定行为策略下，若同题响应独立且正确概率为 p(q)，则接受概率和筛选后的题目分布为

$$
\alpha(q)=1-p(q)^G-(1-p(q))^G,\qquad
P_{\mathrm{keep}}(q)=\frac{P(q)\alpha(q)}{\mathbb{E}_q[\alpha(q)]}.
$$

期望每收集一题需提议 $1/\mathbb{E}_q[\alpha(q)]$ 组。它减少学习器中的零信号组，同时改变题目分布。按正确性筛选与按塑形后奖励筛选有不同语义，因为全错组也可能存在长度惩罚差异。

DAPO §3.3 式 (12) 先在同一题组内按有效 token 取均值，再对通过筛选的题组取期望。记第 $i$ 条响应长度为 $T_i$，组内分母为 $S_q$，每条响应均值的组内权重为 $T_i/S_q$。原目标无参考 KL。

$$
\begin{aligned}
S_q&=\sum_{i=1}^{G}T_i,\\
J_{\mathrm{DAPO}}(\theta)
  &=\mathbb{E}_{\mathrm{keep}}\!\left[
    \frac{1}{S_q}\sum_{i=1}^{G}\sum_{t=1}^{T_i}
    f(r_{i,t},A_i)\right].
\end{aligned}
$$

另一种归约可以令同一训练批的所有有效 token 等权。此时分母改为整个批次的有效 token 数，跨数据并行 rank 需要一起归约分子和分母，题组权重会随该组有效 token 数变化。下文伪代码采用这一批级归约。

超长过滤用于屏蔽因生成截断造成的噪声监督。Soft Overlong Punishment 再用一个缓冲区给长度施加连续惩罚，软区间在论文实验中为 16,384 至 20,480 tokens。奖励塑形先于组标准化。

$$
R=R_{\mathrm{correct}}+R_{\mathrm{len}},\qquad
R_{\mathrm{len}}(T)=-\min\left(1,\max\left(0,\frac{T-(L_{\max}-L_{\mathrm{cache}})}{L_{\mathrm{cache}}}\right)\right).
$$

过滤时要同步处理响应 mask、损失分母与组统计。[DAPO §3、式 8–13、§4.1](https://arxiv.org/html/2503.14476)

### 4.5 GSPO：长度归一化的序列比率

GSPO 使用整条轨迹概率比的几何均值。将其代入裁剪项，链式法则给出同条响应所有 token 共享的更新系数。

$$
\begin{aligned}
s_i(\theta)&=\exp\!\left(\frac{1}{T_i}\sum_{t=1}^{T_i}\log r_{i,t}(\theta)\right)
  =\rho_\theta(y_i\mid q)^{1/T_i},\\
J_{\mathrm{GSPO}}(\theta)
  &=\mathbb{E}\!\left[\frac{1}{G}\sum_{i=1}^{G} f(s_i,A_i)\right],\\
\nabla_\theta f(s_i,A_i)
  &=I(s_i,A_i)A_i s_i\,\frac{1}{T_i}\sum_{t=1}^{T_i}u_{i,t}.
\end{aligned}
$$

初始比率全为 1 且优势、归约相同时，GSPO 与无 KL 的 GRPO 有相同的一阶梯度。偏离后，GSPO 门控整个响应。例如 token 比率 1.25 和 0.8 的几何平均为 1，逐 token 门控仍能观察到两次偏移。省略样本下标 $i$，令 $D_t=\log r_{i,t}$，并限定 $T_i=T$，则

$$
\begin{aligned}
T^2\operatorname{Var}(\log s_i\mid T_i=T)
  &=\sum_{t=1}^{T}\operatorname{Var}(D_t\mid T_i=T)\\
  &\quad+2\sum_{1\le t<j\le T}\operatorname{Cov}(D_t,D_j\mid T_i=T).
\end{aligned}
$$

独立同方差时缩小至单 token 方差的 $1/T$，完全相关时不会缩小。几何平均可抑制长度带来的尺度膨胀，也会允许局部偏移抵消。它是序列级代理，完整轨迹换测度仍须用 $\rho_\theta$。GSPO-token 冻结序列 log-ratio，再加上当前 token log-ratio 与其停止梯度副本之差，使前向系数相同、反向仅流向当前 token，便于使用位置相关优势。[GSPO §4、式 5–14](https://arxiv.org/html/2507.18071)

### 4.6 CISPO：截断权重并停止梯度

MiniMax-M1 §3.1 式 (4) 使用题组内 token 均值和优势 $\hat{A}_{i,t}$，只有结果奖励时可令 $\hat{A}_{i,t}=A_i$。$\operatorname{sg}$ 表示停止梯度，原论文实验仅启用 IS 上界。

$$
\begin{aligned}
w_{i,t}
  &=\operatorname{clip}\bigl(r_{i,t},1-\varepsilon_{\mathrm{low}}^{\mathrm{IS}},
    1+\varepsilon_{\mathrm{high}}^{\mathrm{IS}}\bigr),\\
J_{\mathrm{CISPO}}(\theta)
  &=\mathbb{E}\!\left[
    \frac{1}{S_q}\sum_{i=1}^{G}\sum_{t=1}^{T_i}
    \operatorname{sg}(w_{i,t})\hat{A}_{i,t}\log\pi_\theta(y_{i,t}\mid h_{i,t})\right],\\
\nabla_\theta J_{\mathrm{CISPO}}(\theta)
  &=\mathbb{E}\!\left[
    \frac{1}{S_q}\sum_{i=1}^{G}\sum_{t=1}^{T_i}w_{i,t}\hat{A}_{i,t}u_{i,t}\right].
\end{aligned}
$$

若 $r=2$、上界为 $1.2$、$A>0$，PPO 式裁剪使策略梯度为零，CISPO 仍产生 $1.2Au_t$。停止梯度避免对权重额外反传。以单 token 的 $X=Au_t$ 为例，上界 $c$ 改变均值的量为 $-\mathbb{E}[(r-c)_+X]$，其范数不超过 $\mathbb{E}[(r-c)_+\lVert X\rVert]$。二阶矩满足

$$
\mathbb{E}[\lVert\min(r,c)X\rVert^2]
\le \min\left\{\mathbb{E}[r^2\lVert X\rVert^2],c^2\mathbb{E}[\lVert X\rVert^2]\right\}.
$$

该界约束二阶矩，方差还与均值变化有关。移除裁剪可恢复相同前缀下未截断的 token 比率代理，整条轨迹仍受 §4.1 的换测度条件约束。[MiniMax-M1 §3.1、式 3–5](https://arxiv.org/html/2506.13585)

## 5. 算法流程（含 SVG 流程图）

![从同题采样、验证与优势估计到策略更新](/llms/diagrams/topics/reasoning-rl-flow.svg)

图 1．分组 rollout、验证与策略学习。基于 DeepSeekMath §4.1、DAPO §3、GSPO §4 与 MiniMax-M1 §3.1 绘制。（资料检索日期 2026-12-03）。

冻结并记录行为策略版本，生成时保存行为 log-prob。验证、可选筛组、计算优势后，在学习器对响应做 teacher forcing。必须核对温度、top-p 与 EOS 的概率语义，采用截断采样后还需注意目标策略和行为策略的支持集差异。每次复用同批 rollout，分母继续对应原策略。

## 6. 关键代码实现（区分官方源码、HF 实现与内核伪代码/Triton/CUDA 实现）

下面是 PyTorch 风格伪代码，log-prob 和响应 mask 的形状为 [B, G, T_max]。DAPO 在外层补采后传入塑形奖励。DAPO 与 CISPO 分支示例采用全批 token 均值。上下界 `upper` 与 `lower` 随算法单独配置。

~~~python
# 输入中每条保留响应至少包含一个有效 token
length = mask.sum(-1)
delta = torch.where(mask, logp.float() - old_logp.detach().float(), 0.0)
reward = reward.detach().float()
adv = reward - reward.mean(dim=1, keepdim=True)
if mode != "dr_grpo":
    adv = adv / (reward.std(dim=1, unbiased=False, keepdim=True) + eps)

def clipped(ratio, advantage):
    return torch.minimum(ratio * advantage,
                         ratio.clamp(lower, upper) * advantage)

if mode == "gspo":
    objective = clipped((delta.sum(-1) / length).exp(), adv).mean()
elif mode == "cispo":
    # M1 的单侧封顶在 log 空间执行
    weight = delta.detach().clamp(max=math.log(upper)).exp()
    valid_logp = torch.where(mask, logp.float(), 0.0)
    objective = (weight * adv[..., None] * valid_logp).sum() / mask.sum()
else:
    terms = clipped(delta.exp(), adv[..., None])
    if mode == "grpo" and beta > 0:
        x = torch.where(mask, ref_logp.detach().float() - logp.float(), 0.0)
        terms = terms - beta * (x.expm1() - x)
    seq_sum = torch.where(mask, terms, 0.0).sum(-1)
    if mode == "grpo":
        objective = (seq_sum / length).mean()
    elif mode == "dr_grpo":
        objective = seq_sum.mean() / fixed_token_budget
    else:  # DAPO
        objective = seq_sum.sum() / mask.sum()

loss = -objective
~~~

官方算法对应 DeepSeekMath Algorithm 1、Dr. GRPO 作者的 Oat 实验、DAPO 官方训练配方以及 Qwen、MiniMax 论文目标。Hugging Face TRL 的 GRPOTrainer 是独立适配入口，可用 loss_type、scale_rewards、importance_sampling_level 等配置选择归约、奖励缩放和比率粒度。复现时还要核对 KL、截断 mask、分布式分母和数据版本。实现需监测异常 log-ratio，避免 exp 溢出使有效位置的损失失真。[Oat Zero](https://github.com/sail-sg/oat-zero) · [DAPO 官方仓库](https://github.com/BytedTsinghua-SIA/DAPO) · [TRL GRPOTrainer](https://huggingface.co/docs/trl/grpo_trainer)

## 7. 时间和空间复杂度分析

设 B 为保留题数、G 为同题样本数、S 为有效生成 token 总数。组统计为 O(BG)，代理损失与比率归约为 O(S)。响应、旧 log-prob 和 mask 额外占 O(S)，按定长填充时为 O(BGT_max)。朴素词表投影为生成位置物化 O(SV) 个 logits，V 是词表大小。参考 KL 还需参考前向或预计算缓存。

对于 prompt 长 P、生成长 T 的响应，使用 KV cache 后稠密 attention 的解码扫描位置数为 TP+T(T−1)/2，另加 prompt prefill。KV 空间随并发未释放的总上下文长度线性增长，同题前缀缓存可减少重复占用。每批复用 U 轮使学习器前反向工作量约乘 U。DAPO 提议组数的期望为 $B/\mathbb{E}_q[\alpha(q)]$，受当前 rollout 策略和题目难度共同影响。

## 8. 优势与局限

移除 critic 节省训练状态，极简单或极难题仍需要足量采样才能得到混合组。Dr. GRPO 修正样本依赖的归一化，长序列相关 token 的梯度仍会累积。DAPO 用更多生成换取有效组，并通过奖励塑形改变长度偏好。GSPO 将门控对齐到响应，局部异常可能被平均掩盖。CISPO 限制异常权重并保留分支 token 的梯度，截断偏差随策略滞后和比率尾部变化。所有结果监督方法都受验证器覆盖率、解析错误和奖励投机限制。

## 9. 实际使用该技术的代表性模型

| 模型或实验 | 原文依据 |
| --- | --- |
| DeepSeekMath-RL 7B | DeepSeekMath §4.2 的 GRPO |
| DeepSeek-R1-Zero | DeepSeek-R1 §2 的规则奖励与 GRPO |
| Qwen2.5-1.5B 实验模型 | Dr. GRPO §3.2 与附录 G |
| DAPO 的 Qwen2.5-32B-Base 实验 | DAPO §4 的数学训练与消融 |
| Qwen3 系列的开发 | GSPO §5–6 |
| MiniMax-M1 | MiniMax-M1 §3.1，另有 Qwen2.5-32B-Base 上的算法比较 |

## 10. 后续技术发展

GSPO-token 展示了序列裁剪与 token 信用分配如何结合。在异步长序列训练中，可按行为策略版本差分桶，区分正负优势裁剪率、响应级裁剪率和截断率。对于非负权重，权重和的平方除以权重平方和可度量有效样本量，它反映权重集中，梯度方差还取决于组相关、优势与 score 的分布。

## 11. 原始论文及源码链接

- DeepSeekMath，§4.1、Algorithm 1、§4.2。[论文](https://arxiv.org/abs/2402.03300)
- DeepSeek-R1，§2–3。[论文](https://arxiv.org/abs/2501.12948) · [官方模型仓库](https://github.com/deepseek-ai/DeepSeek-R1)
- Understanding R1-Zero-Like Training，§3、附录 A/G。[论文](https://arxiv.org/abs/2503.20783) · [作者代码](https://github.com/sail-sg/oat-zero)
- DAPO，§3–4。[论文](https://arxiv.org/abs/2503.14476) · [官方训练配方](https://github.com/BytedTsinghua-SIA/DAPO)
- Group Sequence Policy Optimization，§4–5。[论文](https://arxiv.org/abs/2507.18071)
- MiniMax-M1，§3.1、式 3–5。[论文](https://arxiv.org/abs/2506.13585) · [官方模型仓库](https://github.com/MiniMax-AI/MiniMax-M1)
- Hugging Face TRL 适配实现。[GRPOTrainer](https://huggingface.co/docs/trl/grpo_trainer)
