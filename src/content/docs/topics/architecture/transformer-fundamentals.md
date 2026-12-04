---
title: "Transformer 基础组件演化：LayerNorm/RMSNorm、SwiGLU、RoPE/YaRN、QK-Norm 与 Gated Residual"
description: "从雅可比、参数预算和频域推导现代 Transformer 的归一化、门控前馈、位置编码与残差读写。"
---

> **资料检索日期**：§11 所列本地论文、配置与源码快照于 **2026-12-03** 核对。  
> **溯源范围**：Transformer 奠基论文、结构改进论文、Qwen 和 DeepSeek 技术报告、官方参考推理代码及 Hugging Face Transformers 适配实现。

## 1. 技术背景与研究动机

原始 Transformer 在每个子层的残差相加后使用 LayerNorm，前馈层使用两层线性变换与 ReLU，位置编码加到输入表示上。现代解码器把控制信号分散到了多个位置。残差主路负责跨层传递，归一化控制子层所读的尺度，SwiGLU 控制通道更新，RoPE 把位置差写入注意力相位，QK-Norm 直接控制投影后的头内尺度。Qwen3.8-Flash-Next 又把单路残差扩为多支路，分别学习怎样读和写。

全文记批大小为 `B`，序列长为 `L`，隐藏宽度为 `d`，Q/K 头宽为 `d_h`，旋转宽度为偶数 `d_r≤ d_h`。残差公式按列向量写，省略批与序列维。对自注意力子层，`F` 的完整雅可比还可跨 token 耦合，逐 token 的归一化雅可比在序列轴上则为分块对角矩阵。

## 2. 原有方法存在的问题

- **残差与归一化位置**：Post-Norm 的主路每经过一个子层都乘一次归一化雅可比。深度累积的梯度尺度取决于各层的状态、权重和方向。Pre-Norm 保留加法主路，但残差幅度仍可能随深度累积。
- **前馈通道与离群值**：普通两矩阵 FFN 每个中间通道由单个激活控制。引入乘法门后，线性支路和门支路的离群值可相乘，高幅值会传播到下投影和后续残差。
- **长上下文与打分**：位置差进入训练未覆盖的相位范围时，模型需要处理新的跨频率组合。即使子层输入已归一化，Q/K 投影仍可放大头向量；大幅值 logit 会让 softmax 接近饱和。
- **残差表示容量**：单路累加后，后续子层只能从同一宽度的状态读取不同深度的信息。多支路增加读写自由度，同时增加状态搬运和门投影开销。

## 3. 核心思想

| 组件 | 改动位置 | 直接控制的量 |
| --- | --- | --- |
| Pre / Post / Sandwich-Norm | 残差相加与子层变换的两侧 | 主路是否经过归一化、分支更新尺度 |
| LayerNorm / RMSNorm / Zero-Centered RMSNorm | 单 token 或单头通道轴 | 居中与二阶矩、逐通道增益的参数化 |
| SwiGLU | FFN 中间宽度 | 两路投影的逐元素乘积 |
| RoPE / ABF / NTK-aware / YaRN | Q/K 的旋转子空间 | 相对相位、频率分布与打分尺度 |
| QK-Norm | Q/K 投影后、RoPE 前 | 每个头的查询与键尺度 |
| Gated Residual | 多路残差的子层入口和回写 | 逐通道读门和逐支路标量写门 |

## 4. 数学公式与推导

### 4.1 LayerNorm 与 RMSNorm 的雅可比

令 $P=I-\mathbf{1}\mathbf{1}^\top/d$ 为去均值投影，$D_\gamma=\operatorname{diag}(\gamma)$ 为增益矩阵。LayerNorm 的分母来自中心化后的平方均值，RMSNorm 的分母来自原向量。对 `v/ρ` 求微分得到 `dv/ρ-v dρ/ρ^2`，LayerNorm 再用 `dv=P dx`。

$$
\begin{aligned}
v&=Px,\qquad \rho_L=\sqrt{v^\top v/d+\epsilon},\\
N_L(x)&=D_\gamma v/\rho_L+\beta,\\
J_L&=D_\gamma\left(P/\rho_L-vv^\top/(d\rho_L^3)\right),\\[0.35em]
\rho_R&=\sqrt{x^\top x/d+\epsilon},\\
N_R(x)&=D_\gamma x/\rho_R,\\
J_R&=D_\gamma\left(I/\rho_R-xx^\top/(d\rho_R^3)\right).
\end{aligned}
$$

LayerNorm 对全一方向的导数精确为零。以 RMSNorm 为例，在增益矩阵之前，径向 `x` 的系数是 `ε/ρ_R^3`，正交方向的系数是 `1/ρ_R`；LayerNorm 在中心化子空间上有同样的径向结论。非均匀增益可改变输出方向，因此这些系数描述的是乘以 `D_γ` 之前的算子。RMSNorm 保留均值分量，两者在 `ε>0` 时对整体缩放均只有近似不变性。依据 Layer Normalization §3、RMSNorm §3。

Zero-Centered RMSNorm 存储的是增量 `w`，初始化为零，初始有效增益为一。用 $t$ 标识共享参数的使用位置，设 $\bar x_t=x_t/\rho_R(x_t)$，上游梯度为 $g_t$。

$$
\begin{aligned}
y_t&=(\mathbf{1}+w)\odot\bar x_t,\\
\nabla_w\mathcal{L}&=\sum_t g_t\odot\bar x_t,\\
\nabla_{x_t}\mathcal{L}&=J_R(x_t)^\top g_t,
\qquad \gamma=\mathbf{1}+w.
\end{aligned}
$$

在前向映射上，`γ=1+w` 与普通 RMSNorm 一一对应。若优化器对存储参数施加 AdamW 衰减，衰减 `w` 会把有效增益拉向一，衰减 `γ` 会把增益拉向零。具体效果取决于归一化参数是否参与衰减；可学习增益仍可变号或超过一。Qwen3.8-Next 报告 §2.1 说明沿用 Qwen3-Next 的 zero-centered 设定。

### 4.2 Pre-Norm、Post-Norm 和 Sandwich-Norm 的梯度

将 Sandwich-Norm 定义为 **分支内** 前后各做一次归一化，再加回主路，这是 NormFormer 的分支控制思路和 Gemma 2 双侧 RMSNorm 的抽象。若实现把外层归一化移到加法之后，应按 Post-Norm 的外层链式因子计算。令 `A=J_F`，`P_N=J_{N_in}`，`Q_N=J_{N_out}`，各因子在对应的前向输入处取值。指向下一层的梯度记为 `g_+`。

$$
\begin{aligned}
x_+^\mathrm{Pre}&=x+F(N_\mathrm{in}(x)),\\
g^\mathrm{Pre}&=g_+ + P_N^\top A^\top g_+,\\[0.35em]
x_+^\mathrm{Post}&=N_\mathrm{out}(x+F(x)),\\
g^\mathrm{Post}&=(I+A)^\top Q_N^\top g_+,\\[0.35em]
x_+^\mathrm{Sandwich}&=x+N_\mathrm{out}(F(N_\mathrm{in}(x))),\\
g^\mathrm{Sandwich}&=g_+ + P_N^\top A^\top Q_N^\top g_+.
\end{aligned}
$$

对 `D` 个子层，列向量梯度为 `J₀ᵀ J₁ᵀ … J_(D−1)ᵀ g_D`。Pre 与上述 Sandwich 的展开中都有纯恒等项，但其余路径仍可能叠加或抵消它，且最终输出归一化仍影响 `g_D`。若各层分支雅可比 `E_l` 满足 `‖ E_l‖_2<1`，每层 `I+E_l` 的奇异值落在 `[1-‖ E_l‖_2,1+‖ E_l‖_2]`，跨层上下界是对应端点的乘积，深层稳定仍取决于分支大小。Post 的纯跳连路径则包含每层的 `Q_N^ᵀ`，其 LayerNorm 因子具有平移零方向。Xiong 等人在 §3 的初始化分析进一步发现，Post-LN 靠近输出的参数存在较大的期望梯度，并据此解释学习率 warmup 的作用。这个结论讨论参数梯度，和上面的状态梯度公式互补。

### 4.3 SwiGLU 的宽度与非对称限幅

设普通 FFN 中间宽度为 `m_0`。去掉 bias，普通 FFN 有 `2dm_0` 参数，SwiGLU 的门、线性上投影和下投影共 `3dm` 参数。令两者相等得到中间宽度取原宽的三分之二。若原宽为 `4d`，对齐目标为 `8d/3`，实际宽度可按张量并行与矩阵对齐要求取整。

$$
\begin{aligned}
a&=W_gx,\qquad u=W_ux,\\
\operatorname{SiLU}(a)&=a\odot\sigma(a),\\
y&=W_d\bigl(\operatorname{SiLU}(a)\odot u\bigr),\\
m&=\tfrac23 m_0=\tfrac83 d\qquad(m_0=4d).
\end{aligned}
$$

DeepSeek-V4 报告的 **SwiGLU Clamping** 段及 Flash/Pro 的 `swiglu_limit: 10.0` 对应下式。DeepSeek-V4.1-Flash 报告 §4.2.1 也给出阈值 10。夹紧在激活与乘法之前进行。

$$
\tilde u=\operatorname{clip}(u,-10,10),\qquad
\tilde a=\min(a,10),\qquad
z=\operatorname{SiLU}(\tilde a)\odot\tilde u.
$$

对单通道且远离夹紧端点，两个输入的导数分别为：

$$
\begin{aligned}
\frac{\partial z}{\partial u}
 &=\mathbf{1}_{\lvert u\rvert<10}\operatorname{SiLU}(\tilde a),\\
\frac{\partial z}{\partial a}
 &=\mathbf{1}_{a<10}\,\tilde u\,[\sigma(\tilde a)+\tilde a\,\sigma(\tilde a)(1-\sigma(\tilde a))].
\end{aligned}
$$

门输入的负尾依靠 SiLU 衰减，正尾由硬封顶截断。中间乘积幅度至多 `100`，下投影输出仍取决于权重；饱和区对应支路的局部梯度为零。

### 4.4 RoPE 的相对相位与长上下文扩展

令 `b` 为 RoPE 底数，把旋转子空间按两实维组成一个复数，频率索引 `j=0,…,d_r/2-1`。`p,q` 是 token 位置，`z_j,v_j` 是未旋转的查询和键的复分量。实内积等于复内积的实部：

$$
\begin{aligned}
\omega_j&=b^{-2j/d_r},&
z'_{p,j}&=z_j e^{ip\omega_j},&
v'_{q,j}&=v_j e^{iq\omega_j},\\
\langle z'_p,v'_q\rangle_{\mathbb{R}}
 &=\sum_j\Re\!\left(z_j\overline{v_j}\,e^{i(p-q)\omega_j}\right).
\end{aligned}
$$

未旋转维继续做普通实数点积。每对旋转是正交变换，保留二范数；相对相位只依赖 `p-q`，内容投影 `z_j,v_j` 仍随 token 改变。相邻配对和两半配对都能表达同一旋转，前提是缓存、通道排列和检查点一致。依据 RoFormer §3.2 与 DeepSeek-V3 官方 `apply_rotary_emb`。

设原上下文 `L_0`，目标比例 `s>1`。位置插值（PI）把位置除以 `s`，即所有频率除以 `s`。ABF 直接增大底数，Qwen3 §3.2 在长上下文预训练阶段把 `10^4` 改为 `10^6`。常用静态 NTK-aware scaling 可从“最高频保持，最低频恰好除以 `s`”求出新底数。最高索引 `j_max=d_r/2-1`，因此需要 `d_r>2`。

$$
\begin{aligned}
\omega_j^{\mathrm{PI}}&=\omega_j/s,\\
\omega_j^{\mathrm{ABF}}&=(b_{\mathrm{new}})^{-2j/d_r},\\
(b_{\mathrm{NTK}}/b)^{-(d_r-2)/d_r}&=1/s
\quad\Rightarrow\quad b_{\mathrm{NTK}}=b\,s^{d_r/(d_r-2)},\\
\omega_j^{\mathrm{NTK}}&=\omega_j\,s^{-2j/(d_r-2)}.
\end{aligned}
$$

YaRN 的 NTK-by-parts 用训练窗口内的旋转圈数 `r_j=L_0ω_j/(2π)` 区分频段。论文的分段权重在圈数上插值，高频权重为一，低频为零。DeepSeek-V3 的实现先反解频率索引并取整，再对索引线性插值。两种过渡区的权重曲线不同，频段端点的意图一致。

$$
\begin{aligned}
\gamma_j^\mathrm{paper}
 &=\operatorname{clip}\left(\frac{r_j-\beta_\mathrm{slow}}{\beta_\mathrm{fast}-\beta_\mathrm{slow}},0,1\right),\\
j(\beta)&=\frac{d_r\log(L_0/(2\pi\beta))}{2\log b},\\
j_f&=\lfloor j(\beta_\mathrm{fast})\rfloor,\qquad j_s=\lceil j(\beta_\mathrm{slow})\rceil,\\
\gamma_j^\mathrm{code}
 &=1-\operatorname{clip}\left(\frac{j-j_f}{j_s-j_f},0,1\right),\\
\omega_j'&=\gamma_j\omega_j+(1-\gamma_j)\omega_j/s .
\end{aligned}
$$

上式末行的 $\gamma_j$ 代入论文值或代码值即可得到各自的混频。实际实现夹紧索引边界，并在上下端点重合时给分母加小量。DeepSeek-V3 发布配置使用 `L_0=4096`、`s=40`、`β_fast=32`、`β_slow=1`。频率只改相位；YaRN 另用经验打分尺度调节注意力熵。对全部维度都旋转的情况，把旋转后的 Q 和 K 各乘 `m(s)`，等效于把 logit 乘 `m^2=1/t`，其中 $\tau$ 为相对于原 logit 的 softmax 温度，$Q^{\mathrm{rot}},K^{\mathrm{rot}}$ 表示旋转后、幅值缩放前的查询与键。

$$
m(s)=1+0.1\log s,\qquad
\mathrm{logits}=\frac{Q^{\mathrm{rot}}(K^{\mathrm{rot}})^\top}{\tau\sqrt{d_h}},\qquad\tau=m(s)^{-2}.
$$

部分旋转时，直接放大正余弦只会放大旋转部分的内积。DeepSeek-V3 的官方 MLA 对完整打分乘 `m(s)^2`；本地 HF 适配对旋转部分使用 `m(s;a)/m(s;c)` 的幅度，对完整分数乘 `m(s;c)^2`，其中 `m(s;k)=1+0.1kln s`，`a=mscale`，`c=mscale_all_dim`，此处 `s>1`。因此旋转部分的最终因子为 `m(s;a)^2`，内容部分为 `m(s;c)^2`。发布配置两者皆为 1，因而与官方推理代码在打分放置上对齐。来源为 YaRN 论文的 NTK-by-parts 与 Attention Scaling 段，以及两份 DeepSeek-V3 实现。

### 4.5 Qwen3 的 QK-Norm

Qwen3 §2 的 QK-Norm 在 Q/K 投影并拆头后，分别沿最后一维做 RMSNorm。Qwen3-32B 的 Q、K 形状分别为 `[B,L,64,128]` 和 `[B,L,8,128]`。各有一组长度为 128 的增益，在各自的头和 token 间广播，V 走原有投影。随后施加 RoPE，再按 GQA 的 8:1 分组计算注意力。$g(h)$ 是查询头 $h$ 对应的 KV 头，键侧以同样方式归一化并使用独立增益。

$$
\begin{aligned}
\hat q_{p,h} &= D_{\gamma_q}q_{p,h}/\sqrt{\lVert q_{p,h}\rVert_2^2/d_h+\epsilon},\\
\ell_{pq,h} &= \frac{\langle R_p\hat q_{p,h},R_q\hat k_{q,g(h)}\rangle}{\sqrt{d_h}}.
\end{aligned}
$$

由正交性与 Cauchy–Schwarz，有 `|ℓ|≤√d_h‖γ_q‖_∞‖γ_k‖_∞`。因此固定增益时，单纯增大投影向量的幅度无法任意放大 logit；可学习增益仍会改变上界。Henry 等人的 Query-Key Normalization 使用 L2 单位向量与可学习打分尺度，Qwen3 使用带增益的 RMSNorm，并保留标准头宽缩放。归一化先于旋转也影响语义：非均匀的 `D_γ` 一般与 `R_p` 不交换。

### 4.6 Qwen3.8-Flash-Next 的 Gated Residual

按技术报告 §2.2 式 (29)–(34)，每 token 的状态为 `R ∈ ℝ^(n_r × d)`，Flash-Next 的 `n_r=4,d=2560,r=d/8=320`。各支路独立归一化，读门从全部归一化后的支路预测，注意力与 MLP 各有自己的 GR。令 `v=vec(R̂)`，模块 `F` 包含实际的 token 混合或前馈计算，GR 的读操作承担其入口归一化。

$$
\begin{aligned}
\hat R_i &=\operatorname{RMSNorm}(R_i;\gamma_i),\\
G&=\operatorname{unvec}\left(\sigma(W_u\,\operatorname{SiLU}(W_d v/n_r))\right),\\
x&=\frac1{n_r}\sum_i G_i\odot\hat R_i,\qquad y=F(x),\\
s&=2\sigma(W_w v/n_r),\qquad R_i'=R_i+s_i y,\\
W_d&\in\mathbb{R}^{r\times n_r d},\quad W_u\in\mathbb{R}^{n_r d\times r},
\quad W_w\in\mathbb{R}^{n_r\times n_r d}.
\end{aligned}
$$

读门 `G_i` 逐通道，写门 `s_i` 逐支路且随 token 变化。读门和写门均使用独立 sigmoid；读门跨支路之和无需归一到一。堆叠后每支路是历史输出的加权累加。对写回求微分，`ds_i` 来自写门，`dx` 同时反传到读门和支路归一化，由此得到输入相关的跨支路梯度。

$$
dR_i'=dR_i+s_i\,J_F\,dx+y\,ds_i,\qquad
dx=\frac1{n_r}\sum_j\bigl(G_j\odot d\hat R_j+\hat R_j\odot dG_j\bigr).
$$

全部支路的直接相加形成恒等主路，门控路径仍能耦合任意两支路。报告对比的 mHC 在主路使用跨支路的混合矩阵，其稳定性约束作用在该混合上。GR 把跨支路条件依赖放在读写函数内。

## 5. 算法流程（含 SVG 流程图）

[![Transformer 子层的归一化、注意力、SwiGLU 与多路残差读写](/llms/diagrams/topics/transformer-fundamentals.svg)](/llms/diagrams/topics/transformer-fundamentals.svg)

*图 1。A 区展示 Qwen3 的 Q/K 路径与通用 SwiGLU 分支；B 区展示 Qwen3.8-Flash-Next 的 GR 读写。两区独立示意，B 区的子层可为注意力或 MoE。依据 Qwen3 技术报告 §2、Qwen3.8-Next 技术报告 §2.2 式 (30)–(34)、DeepSeek-V3 官方 `MLP.forward`。点击放大。 原始编码器–解码器布局见 [Attention Is All You Need，论文图 1](https://papers.neurips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf)（检索日期 2026-12-03）。*

1. 单路残差读取先按子层选定的顺序执行归一化；GR 则独立归一化各支路，再聚合为单个宽度 `d` 的子层输入。
2. Attention 将输入投影为 Q/K/V。启用 QK-Norm 时先处理 Q/K，随后在指定通道施加 RoPE。打分时将因果 mask 与 softmax 作用到相应的 Q/K 头组。
3. FFN 或 MoE 专家把上投影拆为门与线性支路。可选限幅后逐元素相乘，再下投影回宽度 `d`。
4. 子层输出与原状态相加；GR 将同一子层输出按支路写门分别缩放后相加。下一个子层从更新后的残差读取。

## 6. 关键代码实现（区分官方源码、HF 实现与内核伪代码/Triton/CUDA 实现）

| 来源 | 入口 | 复核要点 |
| --- | --- | --- |
| DeepSeek-V3 官方参考推理，`research/deepseek/deepseek-v3/official_model.py` | `RMSNorm.forward`、`Block.forward`、`MLP.forward` | 归一化后分别进入注意力与 FFN，再各自加回主路。MLP 用 `w1` 计算 SiLU 门、`w3` 计算线性支路、`w2` 下投影 |
| 同一官方参考推理 | `precompute_freqs_cis`、`apply_rotary_emb`、`MLA.__init__` | 复数相位缓冲、按旋转维分频、完整打分缩放；频率生成按配置的最大序列长度判断是否启用扩展 |
| DeepSeek-V3 HF 适配，本地 `hf_modeling_deepseek.py` | `DeepseekV3YarnRotaryEmbedding._set_cos_sin_cache`、`DeepseekV3Attention.__init__` | 分开处理旋转幅度比与 softmax 全维缩放 |
| Hugging Face Transformers 的 Qwen3 适配 | `Qwen3Attention.forward`、`Qwen3RMSNorm.forward`、`Qwen3MLP.forward` | Q/K 拆头后沿头宽归一化再旋转，RMSNorm 计算采用 FP32 中间值，MLP 为三投影 SwiGLU |
| Qwen3.8-Next 官方论文与 Flash-Next 模型卡 | §2.2 式 (30)–(34)、模型卡 Gated Residual、发布 `config.json` | 公式给出读写图，模型卡与配置给出发布规格，此处据公式描述算子语义 |

SwiGLU 的逐元素阶段可融合在同一个 kernel，以下伪代码表达 DeepSeek-V4 报告的限幅语义。投影可用矩阵乘内核执行；合并门、上投影权重在输出维上的布局应与检查点一致。

~~~text
gate, up = split(project_gate_up(x))   # 两路各为 [B, L, m]
gate = minimum(gate, 10)
up = clip(up, -10, 10)
hidden = gate * sigmoid(gate) * up
return project_down(hidden)           # [B, L, d]
~~~

RMSNorm 的内核可用 FP32 规约平方和，在同一行内应用逆均方根与增益。融合 RoPE 或 QK-Norm 时，仍须保留完整头宽的 RMS 规约，即使只有部分维参与旋转。训练反向需要按实现约定处理夹紧端点，并保存或重算反向需要的量。

## 7. 时间和空间复杂度分析

令 `T=BL`，省略 bias，表中为每子层的数量级。矩阵乘按乘加次数计；激活规模取直接物化时的主要中间张量，融合与重算会改变峰值。

| 操作 | 计算量 | 参数与额外状态 |
| --- | --- | --- |
| LayerNorm / RMSNorm | `Θ(Td)` 每次 | LayerNorm 通常 `2d` 参数，RMSNorm 为 `d`；统计量 `Θ(T)`，Sandwich 每分支两次归一化 |
| SwiGLU | `3Tdm+Θ(Tm)` | `3dm` 权重，门和线性投影及乘积各为 `Θ(Tm)` |
| QK-Norm | `Θ(T(H_q+H_kv)d_h)` | Qwen3 增益共 `2d_h`，无新增 KV 分量 |
| RoPE / YaRN | `Θ(T(H_q+H_kv)d_r)` | 可共用 `Θ(L_max · d_r)` 的正余弦表；频率修正不改变已旋转 K 的形状 |
| GR | `Θ(T(2n_rdr+n_r^2d+n_rd))`，另加 `F` | `2n_rdr+n_r^2d+n_rd` 参数，活跃残差状态 `Θ(Tn_rd)`，读门同阶 |

对于 Flash-Next，按 §4.6 四个张量的规模且忽略 bias，单个 GR 为 `2×4×2560×320+4^2×2560+4×2560=6,604,800` 个参数。注意力和 MLP 分别使用 GR 时，每层合计 `13,209,600`。GR 展宽的是残差状态，子层本身仍读取宽度 `d`。QK-Norm 和 YaRN 也保留注意力互作的复杂度：标准密集实现的 QK 和 AV 为 `Θ(BL^2H_qd_h)`，标准 GQA 的 KV cache 为 `Θ(BLH_kvd_h)`，MLA 或稀疏注意力的缓存和互作量由各自表示与访问模式决定。融合可降低中间存取，实际延迟还取决于显存带宽、张量布局和 kernel 调度。

## 8. 优势与局限

- **归一化**：Pre 与分支内 Sandwich 提供直接梯度路径，额外分支归一化可约束更新输入到加法前的尺度。深度稳定性仍受分支雅可比、增益和初始化影响。RMSNorm 简化统计，但不执行 LayerNorm 的去均值操作。
- **SwiGLU**：乘法门使每个中间通道具有输入相关的选择性。参数对齐时两路中间投影仍影响激活存取，硬限幅还会使饱和支路梯度消失。DeepSeek-V4 的稳定性结论来自报告所述训练条件。
- **RoPE 与 QK-Norm**：频率扩展与 logit 尺度控制可分别分析。YaRN 重新安排相位与温度，长距离检索表现还取决于训练数据与注意力机制；改变已缓存序列的频率策略时需要维持 K 和后续 Q 的相位约定。QK-Norm 的 RMS 规约也会增加每个 token 的处理开销。
- **GR**：读门可给同一支路的不同通道分配不同权重；写回共享子层输出，保留各支路的恒等映射。宽状态和门网络增加带宽与计算。报告 §2.2 中，仅保留门分数最高的两个支路在短程预训练损失上代价很小，继续训练后出现退化，说明读门稀疏化需要更长的对照实验。

## 9. 实际使用该技术的代表性模型

| 模型 | 已公开使用的相关设计 | 依据 |
| --- | --- | --- |
| 原始 Transformer、Gemma 2 | 前者使用 Post-LayerNorm；后者在子层输入与输出使用 RMSNorm | Transformer §3.1、Gemma 2 §2 |
| Qwen2.5、Qwen3 | RMSNorm、SwiGLU、RoPE；长上下文阶段使用 ABF，并报告 YaRN 与 DCA；Qwen3 加入 QK-Norm | Qwen2.5 与 Qwen3 技术报告的架构及长上下文训练章节；Qwen3 §2、§3.2 |
| DeepSeek-V3 | Pre-RMSNorm、SwiGLU、MLA 的解耦 RoPE 与 YaRN | 官方 `Block`、`MLP`、`MLA` 与技术报告 §4.3 |
| DeepSeek-V4-Flash / Pro、V4.1-Flash | MoE 专家使用 SwiGLU clamping，V4 明确线性支路双边限幅、门支路单边封顶 | V4 报告 §4.2 的 SwiGLU Clamping 段、Flash/Pro 配置；V4.1 报告 §4.2.1 |
| Qwen3-Next、Qwen3.8-Flash-Next | 后者采用前者的 Zero-Centered RMSNorm，并在 attention / MLP 使用四支路 GR | Qwen3.8-Next §2.1–2.2，Flash-Next 模型卡 |

## 10. 后续技术发展

位置频谱、打分幅度和深度状态分别对应三个实验轴。长上下文验证可以固定检查点，分别比较仅重设底数、分频插值、以及打开全局打分缩放后的短窗与长窗表现，同时检查增量解码时的相位一致性。归一化比较可以记录逐层残差 RMS、末层参数梯度与 Q/K logit 分布，再按层分离分支增益与投影幅度。对多路残差，Qwen3.8-Next §2.2 与 §3.3 提供了具体对照：固定支路数并更换读写门粒度，比较主路混合与仅加法写回，再联合检查训练后期的损失、任务指标和显存流量。相关模型组合的收益需要用配对消融验证，尤其是优化器和残差结构同时变化的情况。

## 11. 原始论文及源码链接

- Transformer §3.1–3.5、Layer Normalization §3、RMSNorm §3 与 Xiong 等人的 Pre/Post-LN 梯度分析 §3。[Attention Is All You Need](https://arxiv.org/abs/1706.03762) · [Layer Normalization](https://arxiv.org/abs/1607.06450) · [Root Mean Square Layer Normalization](https://arxiv.org/abs/1910.07467) · [On Layer Normalization in the Transformer Architecture](https://proceedings.mlr.press/v119/xiong20b.html)
- NormFormer 与 Gemma 2 §2 的分支归一化，Shazeer 的 GLU 变体与同预算宽度。[NormFormer](https://arxiv.org/abs/2110.09456) · [Gemma 2](https://arxiv.org/abs/2408.00118) · [GLU Variants Improve Transformer](https://arxiv.org/abs/2002.05202)
- RoFormer §3.2、Position Interpolation、ABF 的长上下文预训练及 YaRN 的 NTK-aware、NTK-by-parts、Attention Scaling。[RoFormer](https://arxiv.org/abs/2104.09864) · [Position Interpolation](https://arxiv.org/abs/2306.15595) · [Effective Long-Context Scaling of Foundation Models](https://arxiv.org/abs/2309.16039) · [YaRN](https://arxiv.org/abs/2309.00071)
- QK-Norm 原论文与 Qwen3 的架构、训练和适配。本地材料为 `research/qwen/papers/{qwen2-5,qwen3}.txt` 和 `research/qwen/qwen3-32b/config.json`。[Query-Key Normalization](https://aclanthology.org/2020.findings-emnlp.379/) · [Qwen2.5 Technical Report](https://arxiv.org/abs/2412.15115) · [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) · [Qwen3-32B 配置](https://huggingface.co/Qwen/Qwen3-32B/blob/main/config.json) · [Transformers Qwen3 适配](https://github.com/huggingface/transformers/blob/v4.51.3/src/transformers/models/qwen3/modeling_qwen3.py)
- Qwen3.8-Next 的 GR 公式与规格。本地材料为 `research/qwen/papers/qwen3-8-next.txt` 和 `research/qwen/qwen3-8-flash-next/{README.md,config.json}`。[Qwen3.8-Next 技术报告](https://arxiv.org/abs/2608.30320) · [Qwen3.8-Flash-Next 模型卡](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)
- DeepSeek 官方技术报告、参考推理与模型仓库适配。本地 V3 材料为 `research/deepseek/deepseek-v3/{paper_extracted.txt,official_model.py,hf_modeling_deepseek.py,config.json}`。V4 与 V4.1-Flash 使用各自研究目录下的报告摘录和配置。[DeepSeek-V2](https://arxiv.org/abs/2405.04434) · [DeepSeek-V3](https://arxiv.org/abs/2412.19437) · [DeepSeek-V3 官方参考推理](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py) · [DeepSeek-V3 HF 适配](https://huggingface.co/deepseek-ai/DeepSeek-V3/blob/main/modeling_deepseek.py) · [DeepSeek-V4](https://arxiv.org/abs/2606.19348) · [DeepSeek-V4.1-Flash 模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)
