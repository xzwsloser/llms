---
title: "Scaling Laws 与新一代优化器演进：Kaplan/Chinchilla、muP、Muon/MuonClip/Polar Express 与调度"
description: "推导训练与部署算力约束下的模型和数据分配，并追踪宽度迁移、矩阵更新、注意力稳定性与分布式调度。"
---

> **资料检索日期**：2026-12-03（四份模型技术报告按本地文本核对）  
> **溯源范围**：原始 Scaling Laws 与 μP 论文、Muon 参考实现、模型技术报告及分布式优化器论文。

## 1. 技术背景与研究动机

大模型预训练要同时决定参数量、训练 token 数、宽度迁移规则、优化器与调度。Kaplan 和 Chinchilla 给出算力预算下的经验分配；Maximal Update Parametrization（μP）规定如何跨宽度保持各层的特征学习尺度；Muon 为矩阵参数设计更新方向，MuonClip、分头 Muon 和 Polar Express 分别处理注意力稳定性、矩阵分块和数值逼近。Canzona 将矩阵级算子映射到分片训练系统的通信与计算资源。

本文用 $N$ 表示参数规模，$D$ 表示训练期间处理的 token 总数，$C$ 表示浮点运算预算，$t$ 表示更新步，$H$ 表示头数。稠密 Transformer 常用 $C\approx kND$、$k\approx6$ 作近似，来自一次前向及两项反向矩阵乘；长上下文注意力、词表投影、稀疏路由和优化器的额外算力要按实际运行条件另计。MoE 的主干 FLOPs 与每 token 激活参数有关，拟合容量时仍应保留总参数量、专家数与稀疏率等变量。

## 2. 原有方法存在的问题

- 单独的 $L(N)$ 或 $L(D)$ 曲线无法给出固定预算下的联合分配。有限数据重复训练、不同停止点和不同学习率曲线会改变拟合对象。
- 标准参数化下直接沿用小模型学习率，宽度改变后可能出现隐藏状态更新过小或过大。即使同样的宽度规则成立，深度、批量和优化器的改变也需要重新验证。
- AdamW 逐元素维护一阶与二阶矩。它没有显式利用矩阵奇异方向；Muon 则引入更重的矩阵算子，并要求选择与模型语义吻合的矩阵边界。
- 预训练损失、领域数据效用、后训练任务得分和线上推理成本是不同观测量。以单一预训练交叉熵或 FLOPs 排序，可能选出不同于全生命周期最优的模型。

## 3. 核心思想

沿等算力曲线搜索最低验证损失。分布、上下文长度、优化器和调度共同定义一条可复验的等算力前沿。跨宽度实验先固定参考网络与参数化，再迁移基准学习率。矩阵优化时用动量保留时间信息，用极分解方向重整奇异值，针对每个语义块计算更新尺度。训练运行时根据张量布局分配矩阵所有者，避免把分片边界直接当作优化边界。

## 4. 数学公式与推导

### 4.1 Kaplan 与 Chinchilla 的等算力最优点

Kaplan 等在 §1、§6 所报告的算力有效前沿近似为 $N_{\mathrm{opt}}\propto C^{0.73}$、$D_{\mathrm{opt}}\propto C^{0.27}$。这里的 $D$ 指该训练前沿消费的 token。论文结合早停、临界批量与计算效率来构造前沿。若记参考预算 $C_0$ 下的最优规模为 $N_0$，且采用 $C=kND$ 的统一口径，则对应归一化表达式为

$$
\begin{aligned}
N_{\mathrm{opt}}(C) &= N_0 (C/C_0)^{0.73},\\
D_{\mathrm{opt}}(C) &= \frac{C_0}{k N_0}(C/C_0)^{0.27}.
\end{aligned}
$$

$N_0$ 由参考预算 $C_0$ 下的实验确定。Kaplan §4 的另一条曲线描述给定有限数据和模型下的损失，可写为 $\big[(N_c/N)^{\alpha_N/\alpha_D}+D_c/D\big]^{\alpha_D}$。若另行假设其中的 $D$ 直接等于预算式的消费 token，令 $p=\alpha_N/\alpha_D$，最小化单调内层 $N_c^pN^{-p}+kD_cN/C$，可得到

$$
N_\star=\left(\frac{pN_c^p C}{kD_c}\right)^{1/(1+p)},
\qquad D_\star=\frac{C}{kN_\star}.
$$

这项附加假设给出指数 $\alpha_D/(\alpha_N+\alpha_D)$ 和 $\alpha_N/(\alpha_N+\alpha_D)$。代入 Kaplan §4 的约 $0.076$ 与 $0.095$，模型指数约为 $0.556$。§6 的 $0.73$ 来自计算效率实验前沿，属于另一拟合对象。 [Kaplan 等，§4、§6](https://arxiv.org/abs/2001.08361)

Chinchilla §3.3 的 Approach 3 拟合 $L(N,D)=E+AN^{-\alpha}+BD^{-\beta}$，其中 $A,B,\alpha,\beta>0$。令 $c=C/k$，代入 $D=c/N$，对 $x=\log N$ 求导：

$$
\begin{aligned}
\frac{\mathrm dL}{\mathrm dx} &=-\alpha A N^{-\alpha}+\beta B D^{-\beta},\\
\frac{\mathrm{d}^2L}{\mathrm dx^2} &=\alpha^2 A N^{-\alpha}+\beta^2 B D^{-\beta}>0.
\end{aligned}
$$

因此唯一内点最优满足 $\alpha A N^{-\alpha}=\beta B D^{-\beta}$。解联立方程得

$$
\begin{aligned}
G &= \left(\frac{\alpha A}{\beta B}\right)^{1/(\alpha+\beta)},\\
N_{\mathrm{opt}} &= G c^{\beta/(\alpha+\beta)},\\
D_{\mathrm{opt}} &= G^{-1}c^{\alpha/(\alpha+\beta)}.
\end{aligned}
$$

最优点平衡的是对数尺度的边际收益。两项可约损失合计按 $C^{-\alpha\beta/(\alpha+\beta)}$ 衰减。论文 Approach 1/2 的规模指数分别约为 $0.50/0.50$、$0.49/0.51$，Approach 3 用约 $\alpha=0.34,\ \beta=0.28$ 得约 $0.45/0.55$。$D/N\propto C^{(\alpha-\beta)/(\alpha+\beta)}$，常用的每参数约 20 token 来自 Chinchilla 的量级与配方。相较 Kaplan，该工作将模型与 token 的预算增量分得更均衡，并用为各个训练长度设计的调度和等算力剖面估计前沿。 [Hoffmann 等，§3、表 2、§4](https://arxiv.org/abs/2203.15556)

### 4.2 后训练、推理需求与数据质量

先考虑部署端累计工作量 $T$ 固定，后训练预算 $C_{\mathrm{post}}$ 预先锁定，推理总量近似为 $k_i NT$。定义 $C'=C_{\mathrm{total}}-C_{\mathrm{post}}>0$、$R=k_iT/k$。则 $D=C'/(kN)-R>0$，一阶条件变为

$$
\alpha A N^{-\alpha}=\beta B D^{-\beta}\left(1+\frac{R}{D}\right).
$$

右侧随 $N$ 增大而严格增大，左侧严格减小，且在预算允许的开区间两端异号，因而有唯一根。固定 $C'$ 增大 $T$ 会将根推向更小的 $N$。将 $N=C'/[k(D+R)]$ 代入一阶条件，有 $D^{\beta+1}\propto(D+R)^{1-\alpha}$。在 Chinchilla 的 $0<\alpha<1$ 区间内，固定 $D$ 增大 $R$ 会抬高右侧，而 $D^{\beta+1}/(D+R)^{1-\alpha}$ 随 $D$ 严格递增，故新最优点的 $D$ 同时增大。$T$ 趋零时恢复 Chinchilla 式。$k_iNT$ 是示例口径，部署时可按 prefill、decode 与测试时采样分别记账；长上下文下还应记录延迟、KV cache 及带宽。 [Sardana 等，§2](https://arxiv.org/abs/2401.00448)

当后训练与测试时计算也参与优化，令 $P$ 表示后训练资源，$I$ 表示每请求推理资源，$Q$ 表示请求量，并以固定任务分布的风险 $\mathcal{R}$ 作为目标：

$$
\begin{aligned}
\min_{N,D,P,I}\;&\mathcal{R}(N,D,P,I)\\
\text{使得}\;&C_{\mathrm{used}}(N,D,P,I)\le C_{\mathrm{total}},\\
C_{\mathrm{used}}(N,D,P,I)&= kND+C_{\mathrm{post}}(N,P)+Q\,C_{\mathrm{inf}}(N,I).
\end{aligned}
$$

在满足约束资格条件的可微内点，一阶条件为 $-\partial_x\mathcal{R}=\lambda\,\partial_x C_{\mathrm{used}}$，其中 $x\in\{N,D,P,I\}$、$\lambda\ge0$，且 $\lambda(C_{\mathrm{used}}-C_{\mathrm{total}})=0$。在边际成本为正的方向，这要求每新增 FLOP 带来的边际风险降幅相等。SFT 的监督步、在线 RL 的 rollout 与策略更新、以及推理时搜索要分别计费；若测试时独立抽取 $s$ 个候选且单次成功率为 $p$，理想验证器下至少一次成功的概率为 $1-(1-p)^s$。候选相关性和验证错误会改变曲线，故 $P,I$ 的收益应按目标任务实测。 [Snell 等，§2–§4](https://arxiv.org/abs/2408.03314)

对数据质量可先做可证伪近似 $D_{\mathrm{eff}}=\sum_j q_jD_j$，其中 $q_j$ 是相对目标验证集拟合的每 token 效用。若混合固定且 $D_{\mathrm{eff}}=qD$，把 $BD_{\mathrm{eff}}^{-\beta}$ 代回前式相当于 $B\mapsto Bq^{-\beta}$：

$$
\frac{N_\star(q)}{N_\star(1)}=q^{\beta/(\alpha+\beta)},\qquad
\frac{D_\star(q)}{D_\star(1)}=q^{-\beta/(\alpha+\beta)}.
$$

在固定总训练 FLOPs、$q$ 与训练规模无关的模型里，质量提高使预算转向更大模型、较少原始 token。若语料需额外生成或重写，则在预算加上对应成本。重复语料的边际效用可能递减，领域间还会发生迁移与干扰；可改用各域和重复次数的有效数据函数，用多个验证集重新估计 $q_j$。Kimi K2 §2.2 报告知识与数学数据重写，支持把重写视为待测数据配方。 [Muennighoff 等，§3–§4](https://arxiv.org/abs/2305.16264)

### 4.3 μP 的初始化与 Adam 学习率

取宽度倍率 $m=n/n_0$，输入维度及输出类别数固定，隐藏通道一致扩宽。以下采用 μP 参考库的 **Adam + MuReadout** 约定，表内数值均相对基准宽度。实际初始化仍要使用基准网络约定的 fan-in 常数。

| 参数类型 | 稠密示例 | 初始化标准差倍率 | Adam 学习率倍率 | 前向倍率 |
| --- | --- | ---: | ---: | ---: |
| 固定输入映射 | $[n,d_{\mathrm{in}}]$ | $1$ | $1$ | $1$ |
| 双扩宽隐藏矩阵 | $[n,n]$ | $m^{-1/2}$ | $m^{-1}$ | $1$ |
| 单扩宽隐藏向量 | $[n]$ 偏置等 | $1$ | $1$ | $1$ |
| 固定输出读出 | $[d_{\mathrm{out}},n]$ | $1$，也可零初始化 | $1$ | $m^{-1}$ |

初始双扩宽隐藏预激活的方差约为 $n\,\mathrm{Var}(W_{ij})\,\mathbb{E}[h_j^2]$，所以权重方差要随 $1/n$ 缩放。训练中，在 Adam 的归一化方向近似量级为一且与输入相关的分量上，$\Delta W h$ 的和可以相干累积至 $O(n\eta)$，故双扩宽矩阵取 $\eta\propto n^{-1}$。固定输入映射每输出通道的求和长度固定。读出采用 $m^{-1}Wh$，在独立初始化下随机预激活典型量级为 $O(m^{-1/2})$，而训练后相关增量可达 $O(1)$。这些量级解释了为什么既要守住初始化前向，也要守住每层训练更新；它们是该参数化下的推导，依赖 Adam 归一化及相应宽度极限。Transformer 采用 μP 论文的注意力配方时，还需按头维的扩宽方案校准 logits 标度，论文使用 $1/d_{\mathrm{head}}$ 量级；保持基准模型数值时可加固定基准常数。学习率迁移需同时保留读出倍率、参数组和例外项。 [Yang 等，§3 与 Transformer 配方](https://arxiv.org/abs/2203.03466)

### 4.4 Muon 的五步 Newton–Schulz 与更新 RMS

对权重 $W\in\mathbb{R}^{a\times b}$，梯度 $G_t$ 和动量 $M_t$ 的形状均为 $[a,b]$。例如用 $M_t=\mu M_{t-1}+G_t$，普通动量直接取 $Z_t=M_t$，一种 Nesterov 约定取 $Z_t=G_t+\mu M_t$。将 $Z_t$ 必要时转置成短边在前，再用 Frobenius 范数归一化，得到 $X_0\in\mathbb{R}^{r\times s}$，$r=\min(a,b)$、$s=\max(a,b)$。从薄 SVD $X_0=U\Sigma V^{\top}$ 出发。逐个奇异方向代入多项式得到下式，奇异值需取绝对值，若按大小编号则需重新排序：

$$
\begin{aligned}
P_j&=X_jX_j^{\top},\\
X_{j+1}&=(a_j I_r+b_jP_j+c_jP_j^2)X_j,\\
p_j(z)&=a_jz+b_jz^3+c_jz^5,\\
\sigma_i(X_{j+1})&=\bigl|p_j(\sigma_i(X_j))\bigr|
\quad\text{（按原奇异方向对应）}.
\end{aligned}
$$

原始 Muon 参考函数 `zeropower_via_newtonschulz5` 中，五步都用 $(3.4445,-4.7750,2.0315)$。这组系数使零附近斜率大，让小非零奇异值快速增大；$p_j(1)=0.701$，所以它并没有把 1 设计成固定点。零奇异值在精确算术中保持为零；归一化只能限制谱上界，极小奇异值经过五步仍可能明显偏离 1。对比标准三次式 $p(x)=(3x-x^3)/2$，其在 1 附近误差二次收敛。Polar Express 在设计谱区间内按每一步的输入区间选取奇五次多项式，最小化最坏误差并更新下一步所覆盖的区间；逐步系数比重复使用固定多项式更适合固定步预算下的逼近。Qwen3.8-Next §3.1 使用八步，并在压力实验中观察到梯度范数尖峰减少。 [Muon 参考实现](https://github.com/KellerJordan/Muon) · [Polar Express](https://arxiv.org/abs/2505.16932) · [Qwen3.8-Next，§3.1](https://arxiv.org/abs/2608.30320)

对满秩理想极因子 $O=UV^\top$，有 $\|O\|_F^2=r$，按元素定义的 RMS 为 $1/\sqrt{s}$。K2 与 Qwen 的 Adam 风格 RMS 对齐取 $\gamma(a,b)=0.2\sqrt{s}$：

$$
\begin{aligned}
W_{t+1} &= (1-\eta_t\lambda)W_t-\eta_t\gamma(a,b)O_t,\\
\operatorname{RMS}\bigl(\gamma(a,b)O_t\bigr)
&=0.2\sqrt{\frac{1}{r}\sum_{i=1}^{r}\sigma_i(O_t)^2}.
\end{aligned}
$$

这里 $O_t$ 是第 $t$ 步数值逼近结果，若为实现计算曾转置矩阵，在更新前先还原形状。满秩理想情形中更新方向的 RMS 为 $0.2$，实际参数步幅还乘以学习率。低秩或不精确逼近会改变该值。这里缩放的是更新量；参数本身由解耦 weight decay 缩放。对高矩阵，Muon 参考实现另有 $\sqrt{\max(1,a/b)}$ 的比例规则，换用 K2 的 RMS 对齐时应一并检查学习率约定。 [Kimi K2，§2.1、算法 1](https://arxiv.org/abs/2507.20534) · [Muon 参考实现](https://github.com/KellerJordan/Muon)

### 4.5 注意力稳定性与分头更新

**Kimi K2 MuonClip。** 从训练前向取得各头未掩码有效位置的最大 attention logit $s_h$，聚合覆盖同一逻辑头的训练数据，在优化器更新后对投影权重操作。触发时 $\gamma_h=\tau/s_h$，其余取 $1$。普通 MHA 可分别将 Q/K 乘 $\gamma_h^\rho,\gamma_h^{1-\rho}$。K2 的 MLA 将每头 logit 分为 content 与 rotary 两项，$d_{\mathrm{score}}$ 为两部分拼接后的打分维度。

$$
\begin{aligned}
\ell_{h,i,j}
&=\frac{(\mathbf{q}_{h,i}^{\mathrm{C}})^{\top}\mathbf{k}_{h,j}^{\mathrm{C}}
     +(\mathbf{q}_{h,i}^{\mathrm{R}})^{\top}\mathbf{k}_j^{\mathrm{R}}}{\sqrt{d_{\mathrm{score}}}},\\
\bigl(W_{q,h}^{\mathrm{C}},W_{k,h}^{\mathrm{C}}\bigr)
&\mapsto\bigl(\sqrt{\gamma_h}\,W_{q,h}^{\mathrm{C}},\sqrt{\gamma_h}\,W_{k,h}^{\mathrm{C}}\bigr),\\
\bigl(W_{q,h}^{\mathrm{R}},W_k^{\mathrm{R}}\bigr)
&\mapsto\bigl(\gamma_h W_{q,h}^{\mathrm{R}},W_k^{\mathrm{R}}\bigr).
\end{aligned}
$$

同一权重快照及输入下，两项都按 $\gamma_h$ 缩放；实际统计早于参数更新，也只覆盖已见 batch，因此 $\tau=100$ 是训练控制阈值，未来前向仍可能测得更高 logit。算法 1 的动量更新采用普通动量写法。 [Kimi K2，§2.1、算法 1、附录](https://arxiv.org/abs/2507.20534)

**GLM-5 Muon Split 与 DeepSeek-V4.1-Flash Head-wise Muon。** 将语义为 $[H d_h,d_{\mathrm{in}}]$ 的投影从输出维还原为 $[H,d_h,d_{\mathrm{in}}]$，每个 $M_h$ 单独计算极因子。满行秩时，整体做法应用 $(MM^\top)^{-1/2}M$，其中行 Gram 的跨头块为 $M_hM_j^\top$；分头做法应用 $(M_hM_h^\top)^{-1/2}M_h$，产生头局部的预条件器。GLM-5 报告拆分 MLA 的 $W^{UQ},W^{UK},W^{UV}$，表 1 中缩小与 GQA-8 的性能差距并达到相近水平，训练中观察到 attention logits 稳定。DeepSeek-V4.1-Flash §2.5 用 Query 解释动机，随后 Basic Configurations 将 Query 和 Key 都列入 head-wise Muon。对共享或打包张量，分块依据实际逻辑布局与共享关系。 [GLM-5，§2.1 Multi-latent Attention、表 1](https://arxiv.org/abs/2602.15763) · [DeepSeek-V4.1-Flash，§2.5](https://arxiv.org/abs/2609.19969)

### 4.6 学习率、批量与分布式调度

学习率调度作用于训练进度，Polar Express 的系数调度作用于单次矩阵更新内部。令 $u$ 为累计训练 token，且 $0<u_w\le u_s<u_f$ 分别为 warmup 结束点、稳定段结束点和训练终点。一种带余弦退火的 warmup–stable–decay（WSD）为

$$
\eta(u)=
\begin{cases}
\eta_{\mathrm{peak}}\,u/u_w, & 0\le u<u_w,\\
\eta_{\mathrm{peak}}, & u_w\le u<u_s,\\
\eta_{\mathrm{floor}}+\frac{\eta_{\mathrm{peak}}-\eta_{\mathrm{floor}}}{2}
\left[1+\cos\!\left(\pi\frac{u-u_s}{u_f-u_s}\right)\right], & u_s\le u\le u_f .
\end{cases}
$$

固定 token 预算下，若第 $t$ 步的全局批量为 $B_t$，则 $u=\sum_t B_t$。因此批量 warmup 会改变步数与累计 weight decay，比较曲线需明确按步还是按 token 对齐。K2 报告固定 67M token 批量、500 步 warmup，前 10T token 段峰值为 $2\times10^{-4}$，后 5.5T 余弦降到 $2\times10^{-5}$。Qwen3.8-Next §3.2 在 4T token 的批量实验中选到约 25.2M token，批量渐增版本多用 18.8% 的优化步且末段损失未改善，量产配方仍保留学习率 warmup。 [Kimi K2，§2.5](https://arxiv.org/abs/2507.20534) · [Qwen3.8-Next，§3.2、图 8](https://arxiv.org/abs/2608.30320)

Qwen 的优化器混合分配以参数语义为边界。Attention、GDN、专家 FFN 与 n-gram 的 K/V 投影等线性映射使用 Muon；输入 embedding、输出头、MoE router 与 GR 的两处低秩投影使用 AdamW；n-gram embedding 表使用不衰减的 Adam。融合 qkv 和 GDN 输入按头拆，SwiGLU fc1 按 gate/up 拆；GDN 的 decay、beta 属于每头标量，输出 gate 等按报告消融采用 AdamW。Canzona 将逻辑优化归属与物理参数布局解耦，以 NS FLOPs 估算做 DP 整张量静态分配，TP 通过异步 Micro-Group 的融合 All-to-All 重构矩阵；所有者计算完整逻辑更新，并保留 ZeRO-1 bucket 的 Reduce-Scatter 与反向重叠。大量小矩阵的 launch 开销由 CUDA Graph 缓解。 [Qwen3.8-Next，§3.1](https://arxiv.org/abs/2608.30320) · [Canzona](https://arxiv.org/abs/2602.06079)

## 5. 算法流程（含 SVG 流程图）

![等算力拟合、宽度迁移、矩阵优化与注意力稳定性流程图，标注隐藏状态、动量、分头投影和 logits 形状](/llms/diagrams/topics/scaling-laws-and-optimizers.svg)

*图 1　预算拟合、参数组配置、Muon 更新与 K2 更新后稳定性控制。点击图片可放大。图源依据为 Chinchilla §3、μP §3、Kimi K2 §2.1、GLM-5 表 1、Qwen3.8-Next §3.1 与 DeepSeek-V4.1-Flash §2.5，检索日期 2026-12-03。*

先用多组训练预算拟合等算力剖面，明确终点调度与验证集。准备参考宽度下的坐标检查与超参数扫描，按参数语义建立优化器分组。每步完成梯度归约与动量更新，按逻辑算子恢复或拆出矩阵，执行多项式迭代并恢复物理布局。启用 MuonClip 时再应用本步前向观测触发的权重缩放。调度器按累计 token 或步数推进。

## 6. 关键代码实现（区分官方源码、HF 实现与内核伪代码/Triton/CUDA 实现）

**官方论文与公开参考实现。** μP 库的 `set_base_shapes`、`MuReadout` 和 `MuAdam` 分别负责基准形状、读出与参数分组；可在 `mup/shape.py`、`mup/layer.py`、`mup/optim.py` 对照。Muon 参考仓库的 `muon.py` 含五步函数与更新逻辑。四份模型报告提供其训练配方依据，尤其是 K2 算法 1 和 Qwen §3.1 Implementation。 [μP 官方参考库](https://github.com/microsoft/mup) · [Muon 官方参考库](https://github.com/KellerJordan/Muon)

**Hugging Face 适配与权重。** Checkpoint 和推理模块可核对投影形状与融合布局。训练优化器的状态、系数和分片归属需从训练代码或技术报告取证。本文对四个模型的训练细节使用下节链接所列报告的本地文本。 [Kimi K2](https://huggingface.co/moonshotai/Kimi-K2-Base) · [GLM-5](https://huggingface.co/zai-org/GLM-5) · [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)

**矩阵内核伪代码。** 可按同形状逻辑块做 batched GEMM。下面用短边 Gram、RMS 对齐与可变系数展示单块，常系数重复五次对应五步路径。

~~~python
# Z 为动量或 Nesterov 方向。coefficients 由训练配方提供。
def matrix_direction(Z, coefficients, eps):
    rows, cols = Z.shape
    X = Z.T if rows > cols else Z
    X = X / (frobenius_norm(X) + eps)
    for a, b, c in coefficients:
        gram = X @ X.T
        X = a * X + (b * gram + c * (gram @ gram)) @ X
    X = X.T if rows > cols else X
    return 0.2 * sqrt(max(rows, cols)) * X
~~~

低精度实现需明确范数归约与 GEMM 的累加精度。先用 FP32 参考比较块级 RMS、奇异值范围与更新误差，再按形状评估 tensor core 利用率；通信侧要保持同一逻辑矩阵的更新与参数复制一致。

## 7. 时间和空间复杂度分析

对短边 $r$、长边 $s$ 的单矩阵，按伪代码形式每步两次 $r^2s$ 级 GEMM 和一次 $r^3$ 级 GEMM，按一次乘加计两 FLOPs，主项约为 $4r^2s+2r^3$。$K$ 步时间为 $\Theta(Kr^2s)$，工作区为 $O(rs+r^2)$。构造式也可选择对 $X$ 连乘两次 Gram，其 GEMM 组合不同。Muon 持久动量状态为 $O(rs)$（单缓冲），AdamW 的一阶及二阶状态合计也是 $O(rs)$（双缓冲）；参数、梯度、主权重和通信缓冲需单列。

统一输入宽度 $d$，每头输出宽度 $h$ 时，整体更新 $Hh\times d$ 的主项为 $\Theta(K\min(Hh,d)^2\max(Hh,d))$；按头拆分变为 $\Theta(KH\min(h,d)^2\max(h,d))$。当 $Hh\le d$ 时，主项降到整体的约 $1/H$；小矩阵仍可能受启动、占用率和通信延迟限制。QK-Clip 若在 attention kernel 中顺带提取 max，仅需每层 $O(H)$ 的持久统计及必要的跨 rank max 归约；对被触发头重缩放的开销与其投影元素数成正比。TP 重构需要传输相关逻辑矩阵的分片，聚合流量与布局、TP 组规模和流水策略相关。 [Qwen3.8-Next，§3.1 Implementation](https://arxiv.org/abs/2608.30320)

## 8. 优势与局限

Scaling law 给出预算附近可验证的选点与敏感性，外推受拟合区间、数据分布、上下文和训练配方影响。μP 能减少跨宽度调参成本，迁移前应确认扩宽轴、参数组、优化器和批量约定。Muon 的极分解方向压缩奇异值尺度差异，同时对低秩方向、投影分块以及数值精度敏感。分头更新降低跨头耦合，也移除了整体 Gram 中的跨头信息。QK-Clip 直接干预已观测到的头部 logit 增长，受统计时序和数据覆盖限制。Polar Express 提高有限步逼近精度，但增加步数或采用较高精度时，需要以训练时间与稳定性收益共同评估。

## 9. 实际使用该技术的代表性模型

| 模型 | 公开配方 | 主要出处 |
| --- | --- | --- |
| Chinchilla | 约 70B 参数、1.4T token；验证等算力分配 | Hoffmann 等 §4 |
| Kimi K2 | MuonClip、MLA 逐头 QK-Clip、WSD | K2 §2.1、算法 1、§2.5 |
| GLM-5 | MLA 的 Q/K/V 上投影分头 Muon Split | GLM-5 Multi-latent Attention、表 1 |
| Qwen3.8-Flash-Next | Nesterov Muon、八步 Polar Express、分块与 Muon/AdamW/Adam 混合、Canzona | Qwen3.8-Next §3.1–§3.2 |
| DeepSeek-V4.1-Flash | Query/Key 的 Head-wise Muon；Engram embedding 表、token embedding 与 prediction head 用 Sinkhorn-balanced momentum；非矩阵参数用 AdamW | DeepSeek-V4.1-Flash §2.5 |

## 10. 后续技术发展

可复验的优化器比较应在相同数据顺序与算力预算下，分别扫描参数化、优化器组、NS 迭代和调度。针对矩阵更新，应同时记录头级 logit 分位数及最大值、更新 RMS、奇异值逼近误差、每步 wall-clock 与各 rank 的拖尾。随数据配方、稀疏率、推理架构和后训练目标改变，需重估整个前沿；DeepSeek-V4.1-Flash §2.5 将部分大表改为 Sinkhorn-balanced momentum，提供了可与逐元素 Adam 二阶矩和 NS 极分解分别对照的优化器设计点。

## 11. 原始论文及源码链接

- Scaling Laws for Neural Language Models，§4、§6。 [Kaplan 等](https://arxiv.org/abs/2001.08361)
- Training Compute-Optimal Large Language Models，§3–§4、表 2。 [Hoffmann 等](https://arxiv.org/abs/2203.15556)
- 推理需求修正、重复数据、测试时算力。 [Sardana 等](https://arxiv.org/abs/2401.00448) · [Muennighoff 等](https://arxiv.org/abs/2305.16264) · [Snell 等](https://arxiv.org/abs/2408.03314)
- Tensor Programs V: Tuning Large Neural Networks via Zero-Shot Hyperparameter Transfer。 [论文](https://arxiv.org/abs/2203.03466) · [Microsoft μP 参考源码](https://github.com/microsoft/mup)
- Muon 与 Polar Express。 [原始 Muon 参考源码](https://github.com/KellerJordan/Muon) · [Muon is Scalable for LLM Training](https://arxiv.org/abs/2502.16982) · [The Polar Express](https://arxiv.org/abs/2505.16932)
- Kimi K2，本地摘录 `research/kimi/papers/k2.txt`。 [技术报告](https://arxiv.org/abs/2507.20534)
- GLM-5，本地摘录 `research/glm/papers/glm-5.txt`。 [技术报告](https://arxiv.org/abs/2602.15763)
- Qwen3.8-Next，本地摘录 `research/qwen/papers/qwen3-8-next.txt`。 [技术报告](https://arxiv.org/abs/2608.30320) · [Canzona](https://arxiv.org/abs/2602.06079)
- DeepSeek-V4.1-Flash，本地摘录 `research/deepseek/deepseek-v4-1-flash/paper_extracted.txt`。 [技术报告](https://arxiv.org/abs/2609.19969)
