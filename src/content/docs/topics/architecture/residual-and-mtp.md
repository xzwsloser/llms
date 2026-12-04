---
title: "残差连接与多 Token 预测演进：MTP、mHC 与新架构信号传播"
description: "推导 DeepSeek-V3 因果链 MTP 与 DeepSeek-V4 mHC，并比较多流混合、残差缩放和循环权重复用的梯度与成本。"
---

> **资料检索日期**：`2026-12-03`  
> **溯源范围**：DeepSeek-V3 §2.2、DeepSeek-V4 §2.2 / §3.4.2 / §4.2.1，及多 token 预测、Hyper-Connections、mHC、残差缩放与共享深度的原始工作。

## 1. 技术背景与研究动机

语言模型可以在两个方向扩展计算图：让同一前缀收到更远位置的训练监督，或让相邻层之间传递更丰富的状态。DeepSeek-V3 的 MTP 采用逐深度展开的预测链，额外监督会回传到主模型的隐藏状态。DeepSeek-V4 的 mHC 在主干中维护多个残差流，以输入相关的映射读出、混合并写回状态。残差缩放和循环复用分别提供控制更新幅度、共享深度参数的其他设计选择。

## 2. 原有方法存在的问题

标准下一 token 目标只直接监督当前位置对下一词的分布。远期 token 仍会通过后续位置的损失及因果注意力影响前缀表示。额外预测头可缩短这条监督路径，但若各头从相同前缀独立预测多个距离的 token，后续头无法直接利用其间已知的真实 token。

普通 Pre-Norm 残差子层只有一条流，依靠恒等路径传递未更新状态。扩展成多流 HC 后，纯残差路径由多个输入相关矩阵相乘组成。每层略微扩增的奇异值若在深度上持续沿同一方向作用，乘积可能迅速放大。分支初始化的权重、残差矩阵的范数和完整网络的雅可比都应单独审视。

## 3. 核心思想

| 技术 | 修改对象 | 新增状态或参数 | 推理使用 |
| --- | --- | --- | --- |
| 因果链 MTP | 训练监督与附加预测模块 | 深度特定投影和 Transformer 块，复用词嵌入和输出头 | 主模型可独立运行，MTP 可作为草稿提议器 |
| mHC | 子层之间的残差通道 | 多条全宽残差流和每 token 混合系数 | 运行于主干 |
| 残差缩放 | 残差分支或残差主路的幅度 | 标量或通道系数，具体取决于方法 | 随主干运行 |
| 循环复用 | 深度方向的参数共享 | 共享块与多步中间状态，可结合步编码 | 每个深度步都需执行 |

## 4. 数学公式与推导

### DeepSeek-V3 的逐深度因果链 MTP

使用 1 起始下标，输入为 `t₁…t_T`，下一 token 的监督延伸到 `t_{T+1}`。主干位置 `i` 的 `h_i^0[d]` 基于前缀至 `t_i`，预测 `t_{i+1}`。第 `k` 个额外模块将前一深度在同一位置的状态和已知的 `t_{i+k}` 合并：

$$
\begin{aligned}
u_i^k &= M_k
\begin{bmatrix}
\operatorname{RMSNorm}(h_i^{k-1})\\
\operatorname{RMSNorm}(\operatorname{Emb}(t_{i+k}))
\end{bmatrix}, \qquad M_k\in\mathbb{R}^{d\times 2d},\\
h_{1:T-k}^{k}&=\operatorname{TRM}_k(u_{1:T-k}^k),\qquad
p_{i+k+1}^{k}=\operatorname{softmax}(W_\mathrm{out}h_i^k).
\end{aligned}
$$

批量拼接得到 `[B,T-k,2d]`，投影和块输出是 `[B,T-k,d]`，共享词表头给出 `[B,T-k,V]`。深度归纳可验证因果性。假设上一深度在位置 `j` 最多依赖至 `t_{j+k-1}`，新增嵌入允许看到 `t_{j+k}`。块内位置 `i` 只访问 `j≤i`，所以任何依赖至多到 `t_{i+k}`，监督目标 `t_{i+k+1}` 尚不可见。例子中位置 1 的主干预测 `t₂`，深度 1 输入真实 `t₂` 后预测 `t₃`，深度 2 再输入 `t₃` 预测 `t₄`。

V3 报告 Eq. (24) 的单序列形式以主输入长度 `T` 为分母，虽然第 `k` 层只供给 `T-k` 个有效目标。Eq. (25) 对额外深度取平均并乘权重。对有监督的固定长单序列：

$$
\mathcal{L}=\mathcal{L}_0+
 \frac{\lambda}{D}\sum_{k=1}^{D}\mathcal{L}_k,\qquad
\mathcal{L}_k=-\frac{1}{T}\sum_{i=1}^{T-k}\log p_{i+k+1}^{k}[t_{i+k+1}].
$$

如果改用每深度有效目标平均，同一深度的梯度会乘 `T/(T-k)`。打包样本需同时对齐块内样本级掩码、shifted embedding 的有效范围和监督目标掩码，避免预测链或注意力跨样本。MTP 训练用真实中间 token，解码中的连续提议要用已提议 token，通常还需要主模型验证才能得到目标模型分布。[DeepSeek-V3 §2.2、Fig. 3](https://arxiv.org/abs/2412.19437)

### mHC 的多流映射与双随机约束

用 DeepSeek-V4 报告的记号。每 token 的状态 `X_l[n,d]` 包含 `n` 条流，每流宽 `d`。`A_l[1,n]` 读出子层输入，`B_l[n,n]` 混合残差路径，`C_l[n,1]` 将子层输出分发回各流：

$$
X_{l+1}=B_l X_l+C_l F_l(A_l X_l).
$$

`F_l` 是正常宽度的注意力或 FFN 子层，接收整段序列的读出状态。将每 token 的状态展平并 RMSNorm 成 `[1,nd]`，乘以三个权重矩阵 `[nd,n]`、`[nd,n²]`、`[nd,n]`。各投影乘自己的标量门控、加静态偏置，得到形状为 `[1,n]`、`[n,n]`、`[n,1]` 的原始系数。实现可把三个投影拼成 `[nd,n²+2n]`。约束如下：

$$
A_l=\sigma(\widetilde A_l),\qquad
C_l=2\sigma(\widetilde C_l),\qquad
B_l\in\{M\ge0:M\mathbf1=\mathbf1,\ \mathbf1^{\top}M=\mathbf1^{\top}\}.
$$

该集合是 Birkhoff 多面体。对任意双随机矩阵，最大绝对列和与行和均为 1，因此谱范数至多 1。全 1 向量还是特征值 1 的右特征向量，故谱范数恰为 1。两个这样的矩阵相乘仍保持非负和两种单位和。于是给定混合系数时，纯残差链在 Frobenius 范数下非扩张，同时保持各流之和：

$$
\|B_l\|_2\le\sqrt{\|B_l\|_1\|B_l\|_\infty}=1,\quad
\|B_{L-1}\cdots B_0 X_0\|_F\le\|X_0\|_F,\quad
\mathbf1^{\top}B_l X_l=\mathbf1^{\top}X_l.
$$

完整微分还有 $\bigl(\mathrm{d} B_l(X_l)[\Delta X_l]\bigr)X_l$ 型动态系数项，以及子层与读写映射的导数，纯残差结论无法直接界定整网梯度。即便系数固定，多次平均也可能衰减流间差异。V4 技术报告 §2.2 采用 Sinkhorn-Knopp，将原始 logits 逐元素指数化，并交替归一化列与行：

$$
M^{(0)}_{ij}=\exp(\widetilde B_{l,ij}),\quad
N^{(s)}_{ij}=\frac{M^{(s-1)}_{ij}}{\sum_a M^{(s-1)}_{aj}},\quad
M^{(s)}_{ij}=\frac{N^{(s)}_{ij}}{\sum_b N^{(s)}_{ib}},\quad
B_l=M^{(20)}.
$$

正矩阵在交替归一化极限中达到双随机约束。有限迭代的最后一步将行和归一为 1，列和只近似为 1，极端 logits 与低精度还会影响收敛。若行和为 1 且最大列和不超过 `1+δ`，单层谱界可放宽为 `sqrt(1+δ)`，因此应按层监测行列和误差。

### 残差缩放与深度循环复用

考虑 Pre-Norm 子层 `x_{l+1}=x_l+α_l F_l(N(x_l))`，标量 `α_l` 控制分支。单层和跨层雅可比为：

$$
\begin{aligned}
J_l &= I+\alpha_l J_{F_l\circ N}(x_l),\\
J_{L:0} &= J_{L-1}\cdots J_0,\\
\lVert J_{L:0}\rVert_2
 &\le \exp\!\left(\sum_{l=0}^{L-1}|\alpha_l|\,\lVert J_{F_l\circ N}(x_l)\rVert_2\right).
\end{aligned}
$$

上界来自次乘性和 `1+x≤eˣ`，仅约束放大，不能保证最小奇异值或避免梯度衰减。DeepNorm 的做法是在 Post-Norm 结构中缩放主路后再归一化，并配套按深度调整初始化。它和上面的 Pre-Norm 分支缩放有不同的雅可比。[DeepNet §3](https://arxiv.org/abs/2203.00555)

若将整块共享为 `F_θ` 并在深度方向反复作用，状态可写作 `x^{r+1}=x^r+α_r F_θ(N(x^r),e_r)`，`e_r` 是可选步编码。反向时每次使用共享参数产生一项，沿深度累加到同一参数张量。参数存储对迭代次数近似不变，计算随步数增长。自回归全注意力中，即使投影权重共享，输入状态仍可逐步改变，通常需要独立保存各计算深度的历史 KV，或另行加入共享机制。Universal Transformer §2 给出按深度迭代和可选停机的先例。V4 报告 §2.2 和 §4.2.1 公布的是多流残差映射、MTP 深度和逐层架构配置，本文将循环权重复用作为独立设计讨论。[Universal Transformers §2](https://arxiv.org/abs/1807.03819)，[DeepSeek-V4 官方报告](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash)

## 5. 算法流程（含 SVG 流程图）

![mHC 主干状态和 MTP 预测深度上的数据流](/llms/diagrams/topics/residual-and-mtp.svg)

*图 1. 上半部分为 mHC 主干子层，下半部分为因果链 MTP 的目标对齐。来源为 DeepSeek-V4 §2.2 和 DeepSeek-V3 §2.2。*

mHC 在每个子层先从流状态计算混合系数，再读出单宽状态执行子层并写回。MTP 独立沿预测深度向前推进，从主模型最后一层表示发出额外监督。两种图中的“深度”分别是主干子层和额外预测步。

## 6. 关键代码实现（区分官方源码、HF 实现与内核伪代码/Triton/CUDA 实现）

**官方推理与 Hugging Face 适配。** DeepSeek-V3 官方 `inference/model.py::Transformer.forward` 只执行主干和词表输出。仓库留存的 HF `hf_modeling_deepseek.py::DeepseekV3ForCausalLM.forward` 同样走主模型的 causal LM 路径。MTP 权重布局可查官方模型卡中的权重说明。下面的 MTP 核心是根据报告写的训练示意，示例限定为等长、无 padding、每条一段的序列：

```python
# tokens: [B, T+1]，hidden: [B, T, d]，模块数小于 T
extra = hidden.new_zeros((), dtype=torch.float32)
for k, module in enumerate(mtp_modules, start=1):
    shifted = embedding(tokens[:, k:-1])
    pair = torch.cat((module.norm_h(hidden[:, :-1]), module.norm_e(shifted)), dim=-1)
    hidden = module.block(module.proj(pair), causal=True)
    logits = lm_head(hidden)
    target = tokens[:, k + 1:]
    loss = F.cross_entropy(logits.flatten(0, 1).float(), target.flatten(), reduction="sum")
    extra = extra + loss / (tokens.shape[0] * (tokens.shape[1] - 1))
loss = main_loss + mtp_weight * extra / len(mtp_modules)
```

**mHC 张量参考实现。** 下例对应 V4 报告的列后行归一化。用 FP32 的 logsumexp 计算每步缩放，避免先对原始 logits 直接取指数。`X[B,T,n,d]`，`raw_a/raw_c[B,T,n]`，`raw_b[B,T,n,n]`，`layer` 接受 `[B,T,d]`：

```python
log_mix = raw_b.float()
for _ in range(20):
    log_mix = log_mix - log_mix.logsumexp(dim=-2, keepdim=True)
    log_mix = log_mix - log_mix.logsumexp(dim=-1, keepdim=True)

read = raw_a.float().sigmoid()
write = 2.0 * raw_c.float().sigmoid()
u = torch.einsum("btn,btnd->btd", read, X.float())
y = layer(u.to(X.dtype))
carry = torch.einsum("btij,btjd->btid", log_mix.exp(), X.float())
return (carry + write.unsqueeze(-1) * y.float().unsqueeze(-2)).to(X.dtype)
```

**融合与重算。** 内核可以按隐藏维度分块，把同一 token 的小矩阵放在寄存器，合并残差混合、系数投影和读写中的共享访存。V4 §3.4.2 报告采用融合 kernel、选择性激活重算和调整 DualPipe 1F1B 的重叠策略，报告给出的 6.7% 是该重叠流水阶段的开销。V4.1-Flash §2.4.1 进一步把生成下一层读系数的计算移至当前残差更新之后的同一次遍历，并结合 Mega-mHC 融合存取路径。具体地，第 l 个子层使用由前一块生成的 Aₗ₋₁ 来读出 Xₗ，当前 Xₗ 同时生成下一块使用的 Aₗ。这样读出无需等待当前系数投影跨隐藏维归约。

## 7. 时间和空间复杂度分析

MTP 深度 `k` 的额外投影约需 `2B(T-k)d²` MAC，另付出一个相应序列长度的 Transformer 块和 `B(T-k)dV` 词表头 MAC。共享词表头省去独立权重，计算仍随额外深度增加。直接物化每一深度的 logits 会占用 `B(T-k)V` 个元素，逐深度使用融合交叉熵可降低峰值。V3 §3 的训练实现还在主任务及 MTP 之间复用嵌入和输出层。

mHC 每个 token 的系数投影占 `nd(n²+2n)` MAC，残差混合占 `n²d`，读写各占 `nd`。Sinkhorn `s` 次迭代需 `O(sn²)` 标量操作。流状态为 `[B,T,n,d]`，与标准残差相比，跨流水边界若直接发送全部流，状态载荷扩大 `n` 倍。以 V4-Pro 的 `n=4,d=7168` 为例，系数投影输出 24 个数，权重共有 688,128 个元素，每 token 残差状态为 28,672 个元素，残差混合约 114,688 MAC。实际训练显存还取决于保存哪些张量、精度和通信重叠方案。[DeepSeek-V4 §3.3、§3.4.2、§4.2.1](https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro)

## 8. 优势与局限

MTP 把对更远位置的训练信号施加到主干并可复用作草稿模块，效果依赖额外深度、损失权重、草稿接受率和验证代价。mHC 允许按 token 动态路由多条流，双随机约束为纯残差乘积提供稳定边界。代价是宽状态、跨流水站点的载荷和额外归一化。残差缩放控制更新速度，过小会压低有效分支信号。共享深度减少参数副本，但同步迭代会增加延迟，共享权重也限制各深度独立形成专门变换的自由度。

## 9. 实际使用该技术的代表性模型

| 模型或实验 | 已披露设置 |
| --- | --- |
| DeepSeek-V3 | 因果链 MTP，深度 1，即下一 token 之外再预测一个。见 §2.2、§4.2 |
| DeepSeek-V4 Flash / Pro | MTP 深度 1，mHC 扩展因子 4，Sinkhorn-Knopp 20 次。Flash 43 层、宽 4096，Pro 61 层、宽 7168。见 §4.2.1 |
| DeepSeek-V4.1-Flash | Single-Pass mHC，扩展因子 4、迭代 20 次。见 §2.4.1 与模型设置 |
| Universal Transformer | 在深度方向迭代更新 token 状态，块参数随步复用。见 §2 |

## 10. 后续技术发展

V4.1-Flash 的 Single-Pass mHC 将读系数的生成和流状态遍历耦合，展示了改变算子数据流后对激活读写的影响。MTP 研究可以分别考察附加监督对主模型的收益，以及草稿接受率对推理吞吐的收益。循环共享模型则应同时报告展开步数、训练重算成本和每步的 KV 存储，便于比较等计算和等参数预算下的效果。

## 11. 原始论文及源码链接

- [Better & Faster Large Language Models via Multi-token Prediction，§2](https://arxiv.org/abs/2404.19737) · [DeepSeek-V3，§2.2、§4.2、§4.5.1](https://arxiv.org/abs/2412.19437) · [V3 官方推理 model.py](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py) · [V3 模型卡与 HF 适配](https://huggingface.co/deepseek-ai/DeepSeek-V3)
- [Hyper-Connections](https://arxiv.org/abs/2409.19606) · [mHC，方法与基础设施章节](https://arxiv.org/abs/2512.24880) · [DeepSeek-V4 官方报告入口](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) · [DeepSeek-V4.1-Flash，§2.4.1](https://arxiv.org/abs/2609.19969)
- [DeepNet，§3](https://arxiv.org/abs/2203.00555) · [Universal Transformers，§2](https://arxiv.org/abs/1807.03819)
