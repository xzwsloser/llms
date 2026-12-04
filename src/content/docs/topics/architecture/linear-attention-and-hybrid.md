---
title: "线性注意力与混合架构演进：Linear Attention、DeltaNet、GDN、KDA、SSM/Mamba 与 3:1 混布"
description: "从核化前缀状态、误差擦除与通道门控推导分块三角求解和状态空间对偶，比较混合骨干的全局层设计。"
---

> **资料检索日期**：2026-12-02  
> **溯源范围**：奠基论文、仓库内保存的技术报告与配置，以及论文关联的公开实现入口。

## 1. 技术背景与研究动机

因果 softmax attention 为每个查询保留通往历史各位置的直接边。长序列预填充需要计算所有因果位置对，解码则反复读历史 KV。线性注意力把前缀压缩成固定大小的矩阵，把序列建模变成三个操作：读出、更新和遗忘。SSM 从动态系统出发，也能导出一个下三角的序列算子。两条路线都利用这一结构将块内计算组织为 GPU 擅长的矩阵乘。

## 2. 原有方法存在的问题

FlashAttention 降低了分数矩阵的显存 I/O，稠密全局层的配对运算仍随长度平方增长。朴素线性注意力的前缀和解决了缓存随长度增长的问题，但重复键的写入会叠加。分母归一化能控制输出尺度，无法保证重复查询返回新值。逐 token 更新又使训练难以充分使用张量核心。MiniMax-01 §2.2.1–2.2.2 分别讨论了累积和开销及 Lightning Attention 的检索局限。

## 3. 核心思想

| 机制 | 历史传播 | 写入 |
| --- | --- | --- |
| 核化线性注意力 | 恒等 | 键和值外积累加 |
| Lightning Attention-2 | 每头按距离衰减 | 外积累加，块内显式求衰减交互 |
| DeltaNet | 擦除当前键方向的旧预测 | 按当前键写回误差 |
| Gated DeltaNet（GDN） | 先作每头标量衰减，再按键擦除 | 以衰减后状态构造误差 |
| Kimi Delta Attention（KDA） | 先作逐键通道衰减，再按键擦除 | 写入键与擦除方向绑定，支持特化分块 |
| Mamba / Mamba-2 | 输入条件化的状态转移 | 输入条件化的系数控制写入与读出 |

## 4. 数学公式与推导

### 4.1 核化特征映射与线性状态

统一用列向量表示 token，令特征维为 `r`、值头宽为 `d_v`，可分离的核为 `κ(q,k)=φ(q)ᵀφ(k)`。将求和移入内积：

$$
S_t=S_{t-1}+\phi(k_t)v_t^\top\in\mathbb{R}^{r\times d_v},\qquad
z_t=z_{t-1}+\phi(k_t)\in\mathbb{R}^r .
$$

$$
o_t=\frac{\sum_{i\le t}\kappa(q_t,k_i)v_i}{\sum_{i\le t}\kappa(q_t,k_i)}
=\frac{S_t^\top\phi(q_t)}{z_t^\top\phi(q_t)}.
$$

初态为零，正特征可帮助控制分母，工程上可加稳定项。Linear Transformers §3.2 使用逐元素 `ELU(x)+1`。指数点积核的 Taylor 展开含任意阶张量特征，有限维特征通常改变核或引入近似。读写各用 `O(rd_v)` 运算，状态大小与序列长度无关。当 $r=d_v=d$ 时，单头每 token 读写及状态元素数均为 $\mathcal{O}(d^2)$。以下 Delta 系列采用未归一化读出，无需维护 `z_t`。

### 4.2 Lightning Attention-2 的块内与块间乘法

令块长 `C`，块内编号从 1 开始，入口状态 `S_0`，每头衰减 `λ ∈ (0,1]`。将 `S_i=λ S_[i-1]+k_iv_iᵀ` 展开：

$$
o_i=\lambda^i S_0^\top q_i+
\sum_{j\le i}\lambda^{i-j}(q_i^\top k_j)v_j,\qquad
S_C=\lambda^C S_0+\sum_{j=1}^{C}\lambda^{C-j}k_jv_j^\top .
$$

Q、K、V 以 token 为行。块内计算为 `((QKᵀ)⊙ M)V`，其中 `M_[ij]=1[i ≥ j] λ^(i-j)`。块间读出是按行缩放的 `QS_0`，块尾写入可用一次带权 `Kᵀ V`。因而预填充可通过块内稠密矩阵乘和块间状态传播完成，无需物化每个 token 的完整前缀矩阵。固定块长下总运算量随序列长度线性增长。此式沿用 MiniMax-01 §2.2.1 省略归一化、SiLU 和输出门的推导。

### 4.3 DeltaNet 的增量误差擦除与 GDN 标量门

令 `S ∈ ℝ^(d_k× d_v)`、`q_t,k_t ∈ ℝ^(d_k)`、`v_t ∈ ℝ^(d_v)`。将一个 token 的写入视为关联回归的一步梯度下降：

$$
\ell_t(S)=\tfrac12\|S^\top k_t-v_t\|_2^2,\qquad
\nabla_S\ell_t=k_t(k_t^\top S-v_t^\top).
$$

$$
S_t=S_{t-1}+\beta_t k_t(v_t-S_{t-1}^\top k_t)^\top
=(I-\beta_t k_tk_t^\top)S_{t-1}+\beta_t k_tv_t^\top .
$$

读出为 `S_tᵀ q_t`。在当前键方向重新读取得到

$$
S_t^\top k_t-v_t=(1-\beta_t\|k_t\|_2^2)(S_{t-1}^\top k_t-v_t).
$$

当键已 L2 归一化且 `β_t=1` 时，旧关联在当前键方向被完整擦除，输出恰为新值，正交补保持原样。一般键下，`0<β_t‖k_t‖_2²<2` 时误差收缩。其他查询上的改变量与其同当前键的内积成正比，因此近似键也可能受干扰。

GDN 先做整头权重衰减，可视为对 `½‖S‖_F²` 作一步梯度更新，再在衰减后的点拟合当前键值：

$$
\bar S_t=\alpha_t S_{t-1},\qquad
S_t=\bar S_t+\beta_t k_t(v_t-\bar S_t^\top k_t)^\top,\qquad 0<\alpha_t\le1 .
$$

故旧状态矩阵乘以 `α_t(I-β_t k_tk_tᵀ)`，新值写入仍为 `β_t k_tv_tᵀ`。`α_t` 控制整头的历史保留率，`β_t` 控制当前更新。出处见 DeltaNet 的 Delta Rule 与 Parallel Algorithm、Gated Delta Networks §2–3、Kimi Linear §2.2。

### 4.4 KDA 对角通道门、DPLR 和分块 UT

KDA 令 `D_t=diag(α_t) ∈ ℝ^(d_k× d_k)`，每个键通道独立衰减。其误差写入和对角减秩一（DPLR）转移为

$$
\bar S_t=D_t S_{t-1},\qquad
u_t=\beta_t(v_t-\bar S_t^\top k_t),\qquad
S_t=\bar S_t+k_tu_t^\top .
$$

$$
P_t=(I-\beta_t k_tk_t^\top)D_t=D_t-k_t(\beta_tD_tk_t)^\top .
$$

秩一项两侧共享基础键；把遗忘门吸收到右因子后，该因子为 `β_t D_t k_t`。一般情况下 `D_t` 与键外积不可交换，必须保留先衰减再擦除的顺序。所有通道衰减相等时退化为 GDN，`D_t=I` 时退化为 DeltaNet。

令 `G_[ij]=D_iD_[i-1]… D_[j+1]`，且 `G_[ii]=I`。块内状态展开为

$$
S_i=G_{i0}S_0+\sum_{j\le i}G_{ij}k_ju_j^\top .
$$

删去 `j=i` 即得到写入前的 `S̄_i`。代入 `u_i` 并移项：

$$
u_i^\top+\sum_{j<i}\beta_i(k_i^\top G_{ij}k_j)u_j^\top
=\beta_i v_i^\top-\beta_i k_i^\top G_{i0}S_0 .
$$

因此 `T ∈ ℝ^(C× C)` 是单位下三角矩阵，严格下三角元素为 `β_i k_iᵀ G_[ij]k_j`。将 `u_iᵀ,v_iᵀ` 堆成 `U,V`，定义 `E_[i,:]=β_i k_iᵀ G_[i0]` 和 `B_β=diag(β)`。把块入口状态从三角系统中提出来：

$$
TU=B_\beta V-ES_0,\qquad
F=T^{-1}B_\beta V,\qquad W=T^{-1}E,\qquad U=F-WS_0 .
$$

这里 `F ∈ ℝ^(C× d_v)`，`W ∈ ℝ^(C× d_k)`。若分成两个子块，三角逆由对角子块的逆与一个交叉项组成：

$$
\begin{bmatrix}T_{11}&0\\ T_{21}&T_{22}\end{bmatrix}^{-1}
=\begin{bmatrix}
T_{11}^{-1}&0\\ -T_{22}^{-1}T_{21}T_{11}^{-1}&T_{22}^{-1}
\end{bmatrix}.
$$

这给出 UT 分块求解的矩阵乘路径。令 `H_[:,j]=G_[Cj]k_j`、`R_[i,:]=q_iᵀ G_[i0]`、`J_[ij]=1[i ≥ j] q_iᵀ G_[ij]k_j`，其中 `H ∈ ℝ^(d_k× C)`、`R ∈ ℝ^(C× d_k)`、`J ∈ ℝ^(C× C)`。最终

$$
O=RS_0+JU,\qquad S_C=(G_{C0}-HW)S_0+HF .
$$

无门控时块转移是 `I-HW`，即广义 Householder 积的紧凑 WY 形式。对角门控下，它成为对角项加最多秩 `C` 的修正。局部系数可独立并行计算，块间传递入口状态。仿射变换可按 `(A_2,b_2) ∘ (A_1,b_1)=(A_2A_1,A_2b_1+b_2)` 做前缀组合，但显式组合稠密转移会增加计算。

实现上令 `g_i=Σ(s ≤  i) ln α_s`，则 `G_[ij]` 的对角元素为 `exp(g_i-g_j)`。对于满足 `j ≤  m ≤  i` 的严格下方子块，使用共同边界 `m` 把衰减拆为两侧缩放 `exp(g_i-g_m)` 和 `exp(g_m-g_j)`，再用矩阵乘计算点积。这避免用可能下溢的长前缀积作除数。近对角区域使用二级分块与高精度计算。共享键使误差交互与输出路径复用门控键。Kimi Linear §3.2、§6.2 Listing 8 给出的对照中，二级分块矩阵计算由四项减为两项，块间与输出路径约少三次矩阵乘。Fig. 2 在被测至 64K 的序列范围内，KDA 算子速度接近通用 DPLR 对照的 2 倍，即速度约增加 100%。整模型吞吐另见 §5.6、§6.3。

### 4.5 Mamba 选择性 SSM 与 Mamba-2 的 SSD

取单个输入通道和 `N` 维状态，连续系统为 `ḣ=Ah+B_t x_t`，读出为 `y=C_t h`。步内保持输入与系数常量，积分得到零阶保持：

$$
\bar A_t=e^{\Delta_t A},\qquad
\bar B_t=\left(\int_0^{\Delta_t}e^{sA}\,ds\right)B_t,\qquad
h_t=\bar A_t h_{t-1}+\bar B_t x_t,\quad y_t=C_t h_t.
$$

Mamba 通过输入产生 `Δ_t,B_t,C_t`，分别参与保留、写入与读取，参考 selective scan 使用 `exp(Δ_t A)` 和简化写入系数 `Δ_t B_t`。对角转移使 scan 的仿射组合可用逐元素乘法。输入条件化后，展开得到的位置对系数随两端位置变化。出处见 Mamba §2–3、Algorithm 2 及官方 selective scan。

Mamba-2 让一头内的 `P` 个值通道共享标量离散转移 `a_t I_N`。将写入缩放并入 `b_t`，设 `b_t,c_t ∈ ℝ^N`、`x_t ∈ ℝ^P`，省略独立直连项：

$$
S_t=a_t S_{t-1}+b_t x_t^\top\in\mathbb{R}^{N\times P},\qquad y_t=S_t^\top c_t .
$$

零初态展开后，令 `X,ℬ,𝒞` 以 token 为行：

$$
\begin{aligned}
y_t&=\sum_{j\le t}\left(\prod_{s=j+1}^{t}a_s\right)(c_t^\top b_j)x_j,\\
Y&=\bigl[M\odot(\mathcal{C}\mathcal{B}^\top)\bigr]X,\\
M_{tj}&=\begin{cases}
\prod_{s=j+1}^{t}a_s,&j\le t,\\
0,&j>t.
\end{cases}
\end{aligned}
$$

令块入口为 $S_0$，并记 $p_{ij}=\prod_{s=j+1}^{i}a_s$，空积为 $1$。块尾写入、块间更新及输出分别为

$$
Z_C=\sum_{j=1}^{C}p_{Cj}b_jx_j^\top,\qquad
S_C=p_{C0}S_0+Z_C,\qquad
y_i=p_{i0}S_0^\top c_i+\sum_{j\le i}p_{ij}(c_i^\top b_j)x_j .
$$

对跨过切分点 `m` 的区间，衰减积可拆为 `(∏(s=m+1…t) a_s)(∏(s=j+1…m) a_s)`。所以衰减矩阵的跨段块至多秩一，乘上内容系数后跨段块至多秩 `N`。这给出 SSD 四阶段分块：计算块内输出，算每块输入对块尾的贡献，传播块间状态，从块入口状态补齐块间输出。块内走矩阵乘，块间扫描 `N× P` 状态。该形式与 Lightning 的块内外分解相近，SSD 的衰减取决于输入。KDA 的额外低秩反馈则使块内写入依赖先前写入误差，需要求解三角系统。出处见 Mamba-2 §3–6 的半可分矩阵与 SSD 算法。

## 5. 算法流程（含 SVG 流程图）

[![KDA 分块预填充、解码与 3:1 混合骨干](/llms/diagrams/topics/linear-attention-and-hybrid.svg)](/llms/diagrams/topics/linear-attention-and-hybrid.svg)

*图 1　块内并行计算、块间状态递推及周期全局层。点击放大。来源为 Kimi Linear §3、§4、§6 与 Kimi K3 §2.1。*

训练或预填充在各块构造三角系数，再结合入口状态生成输出和块尾状态。解码时逐 token 更新同一状态。周期全局层仍需读取自己的历史缓存。

## 6. 关键代码实现（区分官方源码、HF 实现与内核伪代码/Triton/CUDA 实现）

- **作者发布**。MoonshotAI/Kimi-Linear 是项目入口，报告关联的 FLA 的 **fla/ops/kda** 提供 **chunk_kda** 和 **fused_recurrent_kda** 路径。Mamba 官方仓库的 **selective_scan_interface.py** 对应选择性 scan，**ssd_minimal.py** 的 **ssd_minimal_discrete** 实现 SSD 四阶段分块。Qwen3-8-Next §2.1.1 指向 FlashQLA 的 TileLang 算子。
- **HF 适配**。Transformers 的 **modeling_qwen3_next.py** 中 **Qwen3NextGatedDeltaNet** 集成短卷积、状态缓存与分块、递推算子调用。Qwen3-8-Next 的模型级排布单独依据其报告。GLM 的本地 JSON 支持核对层类型与 NoPE 标志，实际缓存布局和算子分派要由运行时实现确认。
- **内核伪代码**。使用本文键维在前的布局。GPU 训练实现可分块重用缩放后的 Q/K 和三角系数；解码直接算 `u_t` 并更新状态。打包训练在序列边界需同时重置递归状态和短卷积历史。

~~~python
# T、E、H、R、J 从块内 Q/K 与门控区间积构造
F = solve_unit_lower(T, beta[:, None] * V)
W = solve_unit_lower(T, E)
U = F - W @ state
output = R @ state + J @ U
next_state = gate_to_chunk_end[:, None] * state + H @ U
~~~

## 7. 时间和空间复杂度分析

记序列长 `L`，块长 `C`，且 `d_k,d_v=Θ(d)`。忽略投影、短卷积和 FFN，以下为单头单层主要代价。

| 算子 | 预填充前向 | 单步解码 | 常驻状态或 KV |
| --- | --- | --- | --- |
| 稠密全局注意力 | `O(L²d)` | `O(Ld)` | `O(Ld)`，MQA/MLA 降低每位置字节 |
| 线性核或 Delta 递推 | `O(Ld²)` | `O(d²)` | `O(d²)` |
| KDA 分块 | `O(Ld²+LCd)` | `O(d²)` | `O(d²)` |
| Mamba-2 SSD | `O(LNP+LC(N+P))` | `O(NP)` | `O(NP)` |

KDA 每块构造交互并求解 `O(d)` 列三角系统要 `O(C²d)`，状态交互要 `O(Cd²)`。若额外用稠密矩阵乘构造显式 UT 逆，上界再加 `O(LC²)`。每块注意力工作区含 `O(C²)` 系数。训练若保留全部边界状态，另花 `O((L/C)d²)`，还需要按 token 保存投影与门控或在反向重算。SSD 每块乘 K/Q 与值需 `O(C²(N+P))`，入口读出和尾部写入需 `O(CNP)`。

混合网络的常驻缓存字节可写成 `n_r b_S+n_g L b_[KV]`，其中 `n_r,n_g` 是循环层和全局层数，`b_S` 是每循环层所有头的状态及短卷积缓存，`b_[KV]` 是每全局层每 token 的缓存字节。相同全局缓存布局下，3:1 让随长度增长的缓存项约减 75%，实际总节省仍要计入固定状态。保留稠密全局层时，预填充仍含 `O(n_gL²d)` 项。若使用 DSA 或 QSA，还需核算候选索引和稀疏注意力的各自预算。

## 8. 优势与局限

Delta 写入改善重复键覆盖，GDN 能整头清理旧状态，KDA 能给不同通道学习不同保留速率。固定精度、固定大小的状态会压缩历史，面对大量相似键时会出现干扰。周期全局层恢复直接的 token 级检索，读出的上下文可以经残差传给后续层。实际收益取决于序列分布、状态精度、缓存布局和 GPU 算子利用率。KDA 的通道门还要求处理长前缀下溢与混合精度。3:1 是 Kimi Linear §5.2 所测条件下的消融结果；MiniMax-01 §2.2.2 的实验采用不同排布。

## 9. 实际使用该技术的代表性模型

| 模型 | 排布与机制 | 依据 |
| --- | --- | --- |
| MiniMax-Text-01 | 每 7 个 Lightning Attention 层后 1 个 softmax 层 | MiniMax-01 §2、§2.2.1–2.2.2 |
| Kimi Linear | 3 个 KDA 层加 1 个全局 NoPE MLA 层 | Kimi Linear §4、§5.2 |
| Kimi K3 | 3 个 KDA 层加 1 个全局 NoPE Gated MLA 层，骨干末端额外加 1 个 Gated MLA 层 | Kimi K3 §2.1 |
| Qwen3-8-Next | 3 个 GDN 层加 1 个 RoPE 全局层；继续预训练将周期全局层替换为 QSA | Qwen3-8-Next §2.1.1–2.1.2 |
| GLM-5.3-Flash | 45 层中含 34 个线性层和 11 个 DSA 层。第 4、8、…、44 层为 DSA，第 45 层为线性层，按 1 编号。配置包含 **kda_layers** 与 **mla_use_nope: true** | 本地 research/glm/glm-5-3-flash/config.json 的 text_config |
| Mamba / Mamba-2 | 主要序列混合器分别为选择性 scan 与 SSD | Mamba §3、Mamba-2 §6–7 |

### NoPE 全局层怎样利用顺序

NoPE MLA 的查询与键不施加显式位置编码。因果掩码仍约束可见前缀，输入隐藏状态也已通过顺序敏感的 KDA 递推和短卷积，同一个 token 在不同历史下可以得到不同表示。设第 `h` 头的键值从共享潜变量 `c_i` 恢复为 `W_hᴷ c_i,W_hⱽ c_i`，NoPE 允许直接吸收投影：

$$
q_h^\top W_h^K c_i=((W_h^K)^\top q_h)^\top c_i,\qquad
\sum_{i\le t}p_{hi}W_h^V c_i=W_h^V\sum_{i\le t}p_{hi}c_i.
$$

因此可用头特异的变换后查询访问共享潜变量，推理走纯 MQA 形式，且扩窗时无需改 RoPE 的频率或缩放。长上下文效果仍取决于训练与评测。Kimi Linear §4、§5.2、§6.1 及 Kimi K3 §2.1 采用这种搭配。Qwen3-8-Next §2.1.1 则报告预训练阶段 RoPE 与 NoPE 差异较小，但后训练后的 NoPE 变体更易持续生成，因此保留 RoPE。

## 10. 后续技术发展

混合骨干沿两条轴演进。一条轴增加循环层的写入和遗忘自由度，如从 GDN 到 KDA；另一条轴压低周期检索层的开销，如 Qwen3-8-Next 的 QSA 和 GLM-5.3-Flash 配置中的 DSA。比较两者需要同时测长程检索、输出终止、预填充吞吐和解码缓存。块级仿射结构也支持上下文并行，主要代价取决于状态交换的体积及它能否和块内计算重叠，Kimi K3 系统章节的 KDA Context Parallelism 给出了实例。

## 11. 原始论文及源码链接

- 核化递推与前缀状态见 §3.2。[Transformers are RNNs](https://arxiv.org/abs/2006.16236)
- Delta 写入、并行算法与标量门控。[Parallelizing Linear Transformers with the Delta Rule](https://arxiv.org/abs/2406.06484) · [Gated Delta Networks](https://arxiv.org/abs/2412.06464)
- Lightning 分块及 7:1 混合实验。[Lightning Attention-2](https://arxiv.org/abs/2401.04658) · [MiniMax-01](https://arxiv.org/abs/2501.08313)
- KDA 的推导、内核和混合骨干。[Kimi Linear](https://arxiv.org/abs/2510.26692) · [MoonshotAI/Kimi-Linear](https://github.com/MoonshotAI/Kimi-Linear) · [FLA KDA](https://github.com/fla-org/flash-linear-attention/tree/main/fla/ops/kda) · [Kimi K3](https://arxiv.org/abs/2607.24653)
- 选择性 SSM 与 SSD。[Mamba](https://arxiv.org/abs/2312.00752) · [Mamba-2](https://arxiv.org/abs/2405.21060) · [Mamba 官方仓库](https://github.com/state-spaces/mamba)
- GDN、RoPE 与 QSA 混合路径。[Qwen3-8-Next](https://arxiv.org/abs/2608.30320) · [FlashQLA](https://github.com/QwenLM/FlashQLA) · [Transformers Qwen3-Next 适配](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_next/modeling_qwen3_next.py)
