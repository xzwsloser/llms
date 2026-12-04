---
title: "分布式并行与显存优化演进：DP、ZeRO-1/2/3/FSDP、TP/SP、PP、CP、EP 与 5D 协同"
description: "从混合精度 AdamW 的逐字节账本出发，推导集合通信、流水线气泡与长上下文及专家并行的拓扑约束。"
---

> **资料检索日期**：`2026-12-03`  
> **溯源范围**：ZeRO、Megatron、GPipe、Ring Attention、Ulysses 等论文，训练框架上游实现及模型官方技术报告。

## 1. 技术背景与研究动机

大模型训练有三类随规模增长的资源账单。模型状态随本地参数数增长，中间激活随每卡 token 数和驻留微批数增长，跨卡依赖随布局转换产生通信。增加数据并行副本可以提高全局吞吐，但纯 DP 每卡仍持有完整模型状态。ZeRO 复用 DP 组存放互斥的状态分片，TP 和 PP 改变单卡负责的算子或层，CP 和 EP 分别处理长序列依赖与专家路由。它们能否叠加取决于同一张量在每个阶段的所有权。 [ZeRO §3、§5](https://arxiv.org/abs/1910.02054) · [Megatron 大规模训练 §2–3](https://arxiv.org/abs/2104.04473)

## 2. 原有方法存在的问题

设 $\Psi$ 为全模型可训练标量数。标准 DP 每个 rank 前后向所需权重相同，局部梯度归约后还会各自计算同样的 AdamW 更新。纯 TP 虽能减少本地矩阵尺寸，但每个 Transformer 层都有关键路径上的集合通信，而且 Norm、Dropout 与残差边界仍可能保存全序列激活。纯 PP 仍需容纳最大单层，并在同步更新前填充和排空流水线。即便用分块注意力去除显存中的完整注意力矩阵，全局 Softmax Attention 的稠密算术量仍随序列长度平方增长，专家路由的尾部负载也不会随之消失。 [Megatron-LM §3](https://arxiv.org/abs/1909.08053) · [GPipe §2–3](https://arxiv.org/abs/1811.06965) · [Ring Attention §3](https://arxiv.org/abs/2310.01889)

## 3. 核心思想

| 轴或策略 | 分区对象 | 必须恢复的依赖 |
| --- | --- | --- |
| DP / ZeRO | 样本；可进一步分片参数、梯度和优化器状态 | 梯度归约；参数分片按需物化 |
| TP / SP | 算子矩阵的行列；TP 组内逐 token 算子的序列维 | 线性层局部和相加；序列布局转换 |
| PP | 层与虚拟模型块 | 相邻阶段的激活与激活梯度 |
| CP | 同一条上下文的 token | Softmax 的跨段 KV，或递推注意力的边界状态 |
| EP | 专家及分派给专家的 token 副本 | Dispatch、Combine 及其反向；同一专家副本之间同步 |

一种五轴表示是 DP × TP × PP × CP × EP；SP 复用 TP 组，ZeRO 细化副本组的状态所有权。若五轴是独立笛卡尔坐标，总卡数才是 $d t p c e$。Megatron-Core 的 rank generator 支持稠密与专家分别建组：稠密层使用 $W=d\,t\,p\,c$，MoE 层可使用 $W=d_e\,t_e\,p\,e$，其中 $t_e$ 是专家 TP 度，$d_e$ 是专家副本组大小。两式共享同一个世界大小。例如 $W=64$、$p=2$、$t=2$、$c=2$ 时稠密 $d=8$；若 $t_e=1$、$e=8$，专家 $d_e=4$。每类权重只在其实际副本组内归约或分片。稠密权重的梯度还须汇入同一序列在各 CP rank 上的贡献，归约与缩放应与全局 token 损失定义一致。 [Megatron-Core `parallel_state.py` 的 `RankGenerator`、`initialize_model_parallel`](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/parallel_state.py)

## 4. 数学公式与推导

### 4.1 混合精度 AdamW 显存账本

采用两字节 BF16/FP16 工作权重 $w$ 与梯度 $g$，四字节 FP32 主权重 $\bar w$，以及 AdamW 的 FP32 一阶、二阶矩 $m_1,m_2$。每标量分别占 $2,2,4,4,4$ 字节。AdamW 更新先读梯度并维护两份指数滑动矩，再对主权重应用矩估计与解耦权重衰减，最后将主权重舍入到工作权重精度。权重衰减系数与步数不要求再分配逐参数张量。 [AdamW §2](https://arxiv.org/abs/1711.05101) · [ZeRO §3](https://arxiv.org/abs/1910.02054)

$$
M_{\mathrm{state}}=2\Psi+2\Psi+4\Psi+(4+4)\Psi=16\Psi\ \mathrm{B}.
$$

用 $n$ 表示 ZeRO 分片组大小。下表假定可均匀整除，梯度缓冲已分配，且无对齐填充、额外梯度副本和 offload。纯 DP 时每卡另加激活 $A$，其他阶段也须按实际布局和调度另计 $A$。

| 模式 | 工作权重 | 梯度 | 主权重 | 两份矩 | 每卡常驻状态（字节） |
| --- | ---: | ---: | ---: | ---: | ---: |
| DP | $2\Psi$ | $2\Psi$ | $4\Psi$ | $8\Psi$ | $16\Psi$ |
| ZeRO-1 | $2\Psi$ | $2\Psi$ | $4\Psi/n$ | $8\Psi/n$ | $4\Psi+12\Psi/n$ |
| ZeRO-2 | $2\Psi$ | $2\Psi/n$ | $4\Psi/n$ | $8\Psi/n$ | $2\Psi+14\Psi/n$ |
| ZeRO-3 | $2\Psi/n$ | $2\Psi/n$ | $4\Psi/n$ | $8\Psi/n$ | $16\Psi/n$ |

组合 TP、PP 和 EP 后，每个 rank 先按实际拥有的张量统计局部参数，再对各类参数套用它们自己的分片度。以 $\Psi=8\times 10^9$、$n=8$、仅使用 DP 组为例，四行分别是 128、44、30、16 GB（十进制）。FSDP 混合精度可保留 FP32 参数分片并临时物化低精度计算参数，此时应按其真实缓冲生命周期重算；Megatron 常见 BF16 参数加 FP32 主梯度配置也会改变梯度一栏。账面值之外仍有参数物化、梯度桶、优化器临时张量、工作区和 allocator 余量。 [ZeRO §5](https://arxiv.org/abs/1910.02054) · [FSDP2 API](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html)

### 4.2 ZeRO 的单步通信

约定 $X$ 是完整集合张量的字节大小，采用均匀 ring，每卡发送量单独计数，记 $f=(n-1)/n$。ReduceScatter（RS）发送 $n-1$ 个 $X/n$ 分块，AllGather（AG）再发送同样数量。若统计每卡收发之和，表中发送量翻倍；全组总注入量则乘 $n$。假设每步只有一次梯度同步，ZeRO-3 每个参数单元前向后立即重新分片，而且在反向前重新取齐。令完整梯度和工作权重载荷分别为 $G$ 和 $P$。 [ZeRO §5、图 1](https://arxiv.org/abs/1910.02054)

$$
C_{\mathrm{RS}}(X)=C_{\mathrm{AG}}(X)=fX,\qquad
C_{\mathrm{AR}}(X)=2fX.
$$

| 模式 | 一步的交换 | 每卡发送（字节） | 16-bit 两类载荷同宽时 |
| --- | --- | ---: | ---: |
| DP | 梯度 AllReduce | $2fG$ | $4f\Psi$ |
| ZeRO-1 | 梯度按所有者归约，更新后 AllGather 权重 | $f(G+P)$ | $4f\Psi$ |
| ZeRO-2 | 反向分桶 ReduceScatter 梯度并释放非本地梯度，更新后 AllGather 权重 | $f(G+P)$ | $4f\Psi$ |
| ZeRO-3 | 前向 AllGather 权重、反向 AllGather 权重、ReduceScatter 梯度 | $f(2P+G)$ | $6f\Psi$ |

因此 ZeRO 论文所用的 $2\Psi$ 和 $3\Psi$ 是按模型大小归一化的传输口径。对同宽张量除去 $f$ 后，分别是两遍和三遍参数规模的**元素数**。若用同一口径报字节，须乘每元素 2 B。8B 参数、8 卡时发送量是 28 GB 对 42 GB。ZeRO-1 若由具体配置执行完整梯度 AllReduce 再额外 AllGather 更新权重，则发送量为 $f(2G+P)$。如果把梯度降至或提升到不同线上精度，分别代入 $G$ 与 $P$。 [ZeRO §5](https://arxiv.org/abs/1910.02054) · [DeepSpeed ZeRO 配置与实现](https://github.com/deepspeedai/DeepSpeed/blob/master/deepspeed/runtime/zero/stage_1_and_2.py)

若 FSDP 前向后保留完整工作权重直到反向，常规路径只需一遍权重 AllGather，但增加驻留显存。若一次更新包含 $a$ 个前后向且每次都重新分片与归约，ZeRO-3 的理想发送量增至 $af(2P+G)$；延迟同步可减少梯度归约次数，同时可能保留完整局部梯度，权重通信仍取决于物化次数。Prefetch 可把第 $i+1$ 个单元的 AllGather 放到第 $i$ 个单元计算期间，隐藏的时间取决于带宽、算子时长、流依赖与并发，字节总量保持不变，且必须给预取单元预留空间。 [FSDP1 `BackwardPrefetch` 与 `ShardingStrategy`](https://docs.pytorch.org/docs/stable/fsdp.html) · [FSDP2 `fully_shard`](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html)

### 4.3 TP 的线性代数与 SP 的布局转换

令 $X\in\mathbb{R}^{B\times L\times H}$，将数学记号中的权重按输入维 × 输出维排列，$t=N_{\mathrm{TP}}$。ColumnLinear 将 $W_1\in\mathbb{R}^{H\times F}$ 沿输出维切为 $W_{1,j}\in\mathbb{R}^{H\times F/t}$。每卡算出 $U_j=XW_{1,j}$ 和局部激活 $V_j=\phi(U_j)$。RowLinear 将 $W_2\in\mathbb{R}^{F\times H}$ 沿输入维切为 $W_{2,j}\in\mathbb{R}^{F/t\times H}$。前向和输入梯度分别为

$$
Y=\sum_{j=1}^{t}V_jW_{2,j},\qquad
\nabla_X\mathcal{L}=\sum_{j=1}^{t}(\nabla_{U_j}\mathcal{L})W_{1,j}^{\top}.
$$

两项都是 $[B,L,H]$ 的跨卡求和，每个 **Column/Row 子层对**有前向一次、反向一次 AllReduce。标准 Transformer block 有 Attention 和 MLP 两对子层，通常是前向两次、反向两次。Attention 的 QKV 沿头切分，注意力结果经输出 RowLinear 求和；若启用 GQA，还须按实现处理 KV 头对 TP 度的整除或复制。代码中的线性权重一般按 $[\mathrm{out},\mathrm{in}]$ 存储，切分语义仍由输入或输出特征决定。 [Megatron-LM §3](https://arxiv.org/abs/1909.08053) · [Megatron-Core `ColumnParallelLinear`、`RowParallelLinear`](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/tensor_parallel/layers.py)

SP 在 RowLinear 输出使用 RS，将求和后的结果直接落到 $[B,L/t,H]$。LayerNorm/RMSNorm 只沿最后一维做统计，Dropout 和残差加法也可在本地序列片执行；下一次 ColumnLinear 输入先 AG 恢复 $[B,L,H]$。反向中 AG 的伴随是 RS，RS 的伴随是 AG。设每元素 $q_a$ 字节，$X_a=q_aBLH$，则每对子层在稳态中，TP 的两个 AllReduce 与 TP+SP 的两组 RS+AG 各发送 $4(t-1)X_a/t$；框架还需对复制的 Norm 参数同步梯度，并管理随机数状态。这里的 $t$ 倍显存缩减针对原本复制的序列边界激活，TP 内部张量、临时 AG 缓冲和其余激活应单列。 [Reducing Activation Recomputation §4](https://arxiv.org/abs/2205.05198) · [Megatron-Core `mappings.py`](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/tensor_parallel/mappings.py)

### 4.4 PP 气泡率及调度

设 $p$ 个等耗时物理阶段，每步有 $m$ 个微批，每物理阶段单微批前向、反向时长分别为 $F$ 与 $D$。忽略通信、重算、优化器及尾部不均衡。GPipe 前向跨度为 $(m+p-1)F$，反向为 $(m+p-1)D$。Flush 1F1B 交替前后向，稳态提早释放激活，理想消耗仍为 $(m+p-1)(F+D)$。以总时间作分母，两个调度的理想空闲比例是

$$
r_{\mathrm{bubble}}=
\frac{(p-1)(F+D)}{m(F+D)+(p-1)(F+D)}
=\frac{p-1}{m+p-1}.
$$

用每卡有效计算时间作分母时，空闲开销比为 $(p-1)/m$。GPipe 每阶段稳态前需缓存至多 $m$ 个微批的激活，常规非交错 1F1B 的峰值驻留与 $\min(m,p)$ 同阶，精确值随阶段和调度变化。Interleaved 1F1B 将每物理 rank 的层分成 $v$ 个均衡块，循环映射虚拟阶段。在 Megatron 的理想分析中，填排的 $p-1$ 项各只花一块的 $1/v$ 时间，整个微批每卡的有效计算仍是 $F+D$，所以

$$
T_v=m(F+D)+\frac{p-1}{v}(F+D),\qquad
r_v=\frac{p-1}{p-1+mv}.
$$

例如 $p=8,m=32$ 时，$v=1$ 的气泡率为 17.95%，$v=2$ 为 9.86%。循环放置的前后向跨卡边界数可由 $p-1$ 增至 $pv-1$，因而约多 $v$ 倍 P2P；实际可整除、消息聚合与收发配对约束由调度实现决定。 [GPipe §2–3](https://arxiv.org/abs/1811.06965) · [Megatron 大规模训练 §2.2、图 4–5](https://arxiv.org/abs/2104.04473)

对 $Y=XW$，输入梯度 $\nabla_X\mathcal{L}=(\nabla_Y\mathcal{L})W^{\top}$ 决定上游何时能开始反向，权重梯度 $\nabla_W\mathcal{L}=X^{\top}\nabla_Y\mathcal{L}$ 只须赶在本步更新前完成。Zero Bubble Pipeline Parallelism 将反向分成输入梯度任务 $B$ 与权重梯度任务 $W$，优先传递 $B$ 的输出，把有依赖约束但较灵活的 $W$ 填入空槽。零气泡需要调度、阶段时长、缓冲预算与优化器同步共同满足条件，延后 $W$ 也延长其输入的生存期。DualPipe 从流水线两端推进微批并安排前后向重叠，在阶段内切细 attention、All-to-All dispatch、MLP、combine 及 PP 通信；DeepSeek-V3 表 2 给出的 DualPipe 气泡项仍为 $(p/2-1)(F\&B+B-3W)$，其中 $F\&B$ 是一次重叠前后向的耗时，$B$ 是完整反向耗时，$W$ 是权重梯度耗时。该表采用与上述 Zero Bubble 段不同的 $B$ 记号，并计入双份参数。 [Zero Bubble Pipeline Parallelism §3–4](https://arxiv.org/abs/2401.10241) · [DeepSeek-V3 §3.2.1、表 2](https://arxiv.org/html/2412.19437)

### 4.5 CP 的 Ring、Ulysses 与递推状态

设 CP 度 $c$、总序列 $L$、批量 $B$，Q/K/V 的总特征宽度为 $D_Q,D_K,D_V$，输出总宽度为 $D_O$，元素宽度为 $q$。以下计前向、同精度、逻辑直接发送的每卡非自身流量。Ring Attention 固定本地 Q，形状为 $[B,L/c,D_Q]$；预留两块 KV 缓冲，把各 rank 的 KV 逐跳转发，与分块注意力重叠。经过 $c-1$ 次转发，每卡发送

$$
C_{\mathrm{ring}}=qB\frac{L}{c}(D_K+D_V)(c-1).
$$

每块用在线 Softmax 合并。以标量行最大值 $m$、指数和 $z$、未归一化加权值 $\mathbf{u}$ 表示块状态，两块合并取 $m=\max(m_a,m_b)$，并计算

$$
(z,\mathbf{u})=e^{m_a-m}(z_a,\mathbf{u}_a)+e^{m_b-m}(z_b,\mathbf{u}_b),
\qquad \mathbf{o}=\frac{\mathbf{u}}{z}\quad(z>0).
$$

全掩码块按空状态跳过。因果序列的连续切片容易导致不同 rank 的有效分块数失衡，实际实现可交错分配首尾片或采用变长感知的调度。反向还要访问远端 KV 并归还或归约远端 $\nabla_K\mathcal{L},\nabla_V\mathcal{L}$，具体卷绕、跳过和重算决定其字节数。 [Ring Attention §3](https://arxiv.org/abs/2310.01889)

Ulysses 用一次 All-to-All 把序列分片、全头布局 $[B,L/c,h,d_h]$ 转成全序列、头分片布局 $[B,L,h/c,d_h]$，本地执行注意力，再用一次反向布局转换恢复序列分片。均匀交换时每卡保留 $1/c$ 数据，所以

$$
C_{\mathrm{ulysses}}=
qB\frac{L}{c}(D_Q+D_K+D_V+D_O)\frac{c-1}{c}.
$$

同形状同精度时，这两次布局转换在反向各有一次伴随交换，故完整前后向的布局通信为 $2C_{\mathrm{ulysses}}$。当 $c>1$ 且四个张量的特征宽度均为 $H$ 时，有 $C_{\mathrm{ulysses}}/C_{\mathrm{ring}}=2/c$；固定 $L$ 时 Ulysses 的每卡发送量随 $c$ 下降，固定 $L/c$ 扩规模时则有界。GQA 下需考虑 KV 头复制或不均匀切分改变载荷，直接均分要求相应头集合可按 $c$ 切分。Ring 的 CP 度由 token 分块约束，也能直接受益于较小的 KV 宽度。All-to-All 的物理链路流量和完成时延还取决于交换拓扑。 [DeepSpeed-Ulysses §2–3](https://arxiv.org/abs/2309.14509)

递推注意力若每个序列片可写成仿射状态更新 $s_{i+1}=M_i s_i+b_i$，相邻片按顺序组合：

$$
(M_j,b_j)\circ(M_i,b_i)=(M_jM_i,\ M_jb_i+b_j).
$$

组合满足结合律。各 rank 可先在本地算片摘要，再交换摘要并按序列顺序取前缀，得到片入口状态。每片摘要若占 $U$ 字节，均匀 AllGather 每卡发送 $(c-1)U$，给定头数和状态规格时 $U$ 与片内 token 数无关。反向仍须传播边界伴随状态。Kimi K3 的 KCP 使用累积转换与零初态贡献；MiniMax-01 报告中的 LASP+ 利用 Lightning Attention 的衰减结构交换局部 KV 状态并解除逐 rank 串行依赖。 [Kimi K3 §5.1.2](https://arxiv.org/html/2607.24653v2) · [MiniMax-01 §3.1、LASP/LASP+ 对照图](https://arxiv.org/html/2501.08313)

LASP-2 §3.2–3.5 给出更具体的账本。设每样本有 $h$ 个头，每头的 key 和 value 维分别为 $d_k,d_v$，状态张量 $[B,h,d_k,d_v]$ 每片占 $U=qBhd_kd_v$ B。前向对片状态 AllGather 后做前缀聚合，反向对片状态梯度 AllGather 后累加后缀贡献。若两者同宽且运行两次 ring AllGather，每卡合计发送 $2(c-1)U$。两次 collective 的调用频率与片内长度无关，仍须计入 ring 内部跳数。LASP-2H 的标准注意力分支则对 KV token 做 AllGather，载荷继续随序列长度增长。 [LASP-2 §3.2–3.5](https://arxiv.org/html/2502.07563)

### 4.6 EP 的 token 副本与节点流量

每个 EP rank 在分派前有 $T$ 个 token，路由 Top-$k$。令 $L_r$ 为源 rank $r$ 保留在本机 GPU 的分派数，$R_r$ 为它作为专家 rank 收到的远端分派数。若每条分派单独传输，dispatch 宽度 $H_d$、combine 宽度 $H_o$，两者每元素字节数分别为 $q_d,q_o$，则 rank $r$ 的前向发送为

$$
C_r=q_d H_d(Tk-L_r)+q_o H_o R_r.
$$

均匀、无丢弃路由且 EP 度为 $e$ 时，有 $\mathbb{E}[Tk-L_r]=\mathbb{E}[R_r]=Tk(1-1/e)$。同宽同精度时每卡前向期望发送 $2qHTk(1-1/e)$，反向两次交换再加同量。路由索引、权重、量化元数据、padding 和冗余专家迁移另计。MoE 时间还受最忙 rank 的 token 副本数与最繁忙链路制约。

DeepSeek-V3 将一个 token 的路由限定到至多 4 个节点，跨节点通过 IB 到目的节点同编号 GPU，再经 NVLink 节点内转发。按 destination node 复用激活时，若 $u_x$ 是 token $x$ 实际访问的远端节点数，则跨节点前向 dispatch 的激活发送可按 $q_d H_d\sum_x u_x$ 建模，$u_x\le\min(k,4)$；节点内仍需覆盖所选专家，combine 的实际跨节点量由节点内是否先聚合及线上精度决定。节点限制控制的是目的地扇出。MoonEP 处理的是计算负载，按当前层与微批在线规划冗余专家，前向预取其权重，反向将临时专家梯度归还所有者。K3 报告对每卡原有 $E/e$ 个专家的设定证明，每卡预留至多 $E/e$ 个冗余槽即可使目标负载可行；固定的是每卡分派总数，各专家的 token 数仍可不同。 [DeepSeek-V3 §2.1.2、§3.2.2](https://arxiv.org/html/2412.19437) · [Kimi K3 §5.2.1、附录 MoonEP General Upper Bound Proof](https://arxiv.org/html/2607.24653v2)

## 5. 算法流程（含 SVG 流程图）

[![5D 分布式并行与显存切分架构图](/llms/diagrams/topics/parallelism-and-zero.svg)](/llms/diagrams/topics/parallelism-and-zero.svg)

*图 1　一个 PP 阶段内的布局与通信，以及 DP/ZeRO 参数生命周期。图中 $L$ 是总序列长度，$c,t$ 分别为 CP、TP 度，$H$ 为隐藏宽度，$F$ 为 FFN 中间宽度。按图可放大。来源为 ZeRO §5、Megatron 大规模训练 §2、Ring Attention §3、DeepSpeed-Ulysses §2 与 DeepSeek-V3 §3.2。*

1. 划分微批和序列，PP 阶段接收激活。FSDP 在本阶段子模块前向前按参数组物化工作权重。
2. Attention 使用 TP 局部头，同时在 CP 组中交换序列依赖。每个 TP 子层用 RS 把残差流落到序列片，进入下一子层前用 AG 恢复 TP 计算输入。
3. 对稠密层运行本地 FFN 分片。对 MoE 层由 Router 产生分派表，经 All-to-All 交付专家计算，再把加权输出归还原 token 所有者。PP 用 P2P 把本阶段的输出送到下一阶段。
4. 反向由后续 PP 阶段送回激活梯度。ZeRO-3 在需要时重取参数，按参数所有者 ReduceScatter 梯度，最终每个所有者用自己的 FP32 主权重和 AdamW 矩完成更新。

## 6. 关键代码实现（区分官方源码、HF 实现与内核伪代码/Triton/CUDA 实现）

| 上游实现 | 定位入口 | 语义与核对点 |
| --- | --- | --- |
| Megatron-Core | `tensor_parallel/layers.py` 的 `ColumnParallelLinear`、`RowParallelLinear`，`tensor_parallel/mappings.py` 的 `gather_from_sequence_parallel_region`、`reduce_scatter_to_sequence_parallel_region` | TP Gemm 的局部输入输出与 SP autograd 布局转换。检查 Norm 参数梯度的 TP 同步及序列整除。 |
| Megatron-Core | `pipeline_parallel/schedules.py` 的 `forward_backward_pipelining_with_interleaving`；`transformer/moe/token_dispatcher.py` 的 `MoEAlltoAllTokenDispatcher` | PP 由运行时调度微批及虚拟模型块；EP 把置换、跨 rank 分派和归位组合进 dispatcher。 |
| Megatron-Core 分布式优化器与 FSDP | `distributed/distributed_data_parallel.py`、`optimizer/distrib_optimizer.py`、`distributed/torch_fully_sharded_data_parallel.py` | 分布式优化器可分桶 ReduceScatter 梯度并 AllGather 更新后参数；原生 Megatron-FSDP 和调用 PyTorch FSDP2 的适配器是两条入口。 |
| PyTorch FSDP1 | `fully_sharded_data_parallel.py` 的 `FullyShardedDataParallel`，`_flat_param.py` 的 `FlatParamHandle` | 包装模块并管理展平缓冲及分片；`FULL_SHARD` 通常在前向后重分片，`SHARD_GRAD_OP` 将未分片参数保留到反向完成。 |
| PyTorch FSDP2 | `torch/distributed/fsdp/_fully_shard/_fully_shard.py` 的 `fully_shard`、`_fsdp_param_group.py` | 按原参数维度分片并以 DTensor 管理；通常自底向上逐层套用，设置 `reshard_after_forward` 控制参数生命周期，构建优化器时使用分片后的参数。二维 mesh 可在一维分片、另一维复制。 |
| DeepSpeed ZeRO | `runtime/zero/stage_1_and_2.py` 的 `DeepSpeedZeroOptimizer`，`stage3.py` 的 `DeepSpeedZeroOptimizer_Stage3`，`partition_parameters.py` | Stage 1/2 共享优化器入口并按配置决定梯度归约路径；Stage 3 跟踪参数可用性、按模块收集工作权重并管理梯度与优化器分片。 |

Megatron、PyTorch 和 DeepSpeed 的上述入口均为各自官方训练框架源码。Transformers 模型实现和 HF 仓库的 `config.json` 可核对架构、权重形状及模型侧 TP 计划；训练中 ZeRO/FSDP 的分组、预取和归约应回到后端。类似地，DeepSeek-V3 官方开源仓库的 `inference/model.py` 给出推理布局，训练时的 DualPipe 与跨节点路由应以技术报告及单独发布的通信/调度仓库为依据。 [Megatron-Core 官方源码](https://github.com/NVIDIA/Megatron-LM/tree/main/megatron/core) · [PyTorch FSDP 官方源码](https://github.com/pytorch/pytorch/tree/main/torch/distributed/fsdp) · [DeepSpeed ZeRO 官方源码](https://github.com/deepspeedai/DeepSpeed/tree/master/deepspeed/runtime/zero) · [DeepSeek-V3 官方推理源码](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py)

以下是通信与权重所有权的调度伪代码。实际的 autograd hook 会按桶管控生命周期与数据依赖。

```text
前向（按子模块顺序）：
    工作权重 = AllGather(本地工作权重分片)
    输出 = 子模块前向(输入, 工作权重)
    释放完整工作权重

反向（按依赖逆序）：
    工作权重 = AllGather(本地工作权重分片)
    输入梯度, 局部梯度 = 子模块反向(工作权重, 输出梯度)
    本地梯度分片 = ReduceScatter(局部梯度)
    释放完整工作权重和已归约的临时梯度

更新：
    本地主权重, 本地矩 = AdamW(本地主权重, 本地矩, 本地梯度分片)
    本地工作权重分片 = 转为计算精度(本地主权重)
```

## 7. 时间和空间复杂度分析

设第 $i$ 个物化单元有 $u_i$ 个标量，执行时同时驻留的单元集合为 $\mathcal{U}(s)$，梯度桶、内核工作区和临时缓冲总计 $B_{\mathrm{tmp}}(s)$。按独立分配完整低精度参数缓冲的实现，峰值估算为

$$
M_{\mathrm{peak}}\approx
\max_s\left[M_{\mathrm{state}}(s)+A(s)+2\!\sum_{i\in\mathcal{U}(s)}u_i+B_{\mathrm{tmp}}(s)\right].
$$

这里 $M_{\mathrm{state}}(s)$ 使用当时实际已分配的常驻分片。若物化只补齐远端片或缓冲可复用，应按独立分配字节改写相应项。分组粒度减小会降低单组物化峰值，同时增加 collective 启动次数。ring 的一阶模型为 $T_{\mathrm{AG}}(X)\approx(n-1)\alpha+fX/\beta$，其中 $\alpha$ 为每跳启动延迟、$\beta$ 为有效单向带宽。若下一组 AG 与独立计算可并行，且二者分别耗时 $T_{\mathrm{AG}}$、$T_{\mathrm{compute}}$，理想新增可见等待为 $\max(0,T_{\mathrm{AG}}-T_{\mathrm{compute}})$，首组、共享链路竞争和反向依赖须单计。 [ZeRO §5–6](https://arxiv.org/abs/1910.02054) · [PyTorch FSDP2 的流水与预取](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html)

| 路径 | 每卡计算或空间 | 易进入关键路径的通信 |
| --- | --- | --- |
| TP+SP 稠密 FFN | 成对 GEMM 前向约 $4BLHF/t$ FLOPs；单个序列边界张量 $q_aBLH/t$ B | 每对子层前后向合计 $4(t-1)q_aBLH/t$ B |
| 经典 PP | 单阶段对约 $1/p$ 的层执行 $m$ 次前后向；阶段时长受最慢块限制 | 单向边界每微批发激活，反向同边界另发梯度。无 SP、CP、TP 切片时，同宽度双向合计 $2mq_aBLH$ B |
| Ring / Ulysses Softmax CP | 固定头配置下每卡前向 $\Theta(BL^2H/c)$；流式 Softmax 时额外注意力存储可避开完整分数矩阵 | 从 §4.5 代入实际 KV 和 Q/O 宽度；Ring 串接 $c-1$ 步，Ulysses 取决于两次全互换 |
| 状态式 CP | 固定头数与状态维时，本地线性注意力计算随 $L/c$ 线性增长，需加摘要与前缀计算 | 摘要大小固定，直接 AllGather 的每卡发送随 $c-1$ 增长 |
| EP | 均匀时每 rank 约 $Tk$ 条专家输入，实际 GEMM 工作量由局部专家计数和 padding 决定 | All-to-All 等最慢 rank，跨节点应进一步核算每个 token 的节点扇出 |

这里 TP/PP 表中的 $L$ 指单个计算输入的序列长度；组合 CP 后应以每个 CP 片的长度代入，再按 SP 布局核算边界激活。

## 8. 优势与局限

ZeRO-1/2 在等宽线上精度下能维持 DP 的理想通信字节量，但工作权重保持复制。ZeRO-3 让常驻模型状态随分片度下降，按子模块物化的峰值和 AG 暴露时间会决定大分片组是否仍划算。TP 缩小每卡 GEMM，通常优先布置在低延迟高带宽域。SP 主要节省复制的激活；CP 才能把同一条长上下文的注意力工作拆给更多 rank。PP 允许层分置于较慢链路，但层耗时不均、P2P 或优化器屏障都可能抵消理论气泡收益。EP 的网络与计算峰值取决于路由分布；平均 token 数相同的两层仍可能出现不同的最慢 rank。 [Megatron 大规模训练 §3](https://arxiv.org/abs/2104.04473) · [DeepSeek-V3 §3.2](https://arxiv.org/html/2412.19437)

## 9. 实际使用该技术的代表性模型

| 模型或实验 | 报告披露的组合 | 工程解释 |
| --- | --- | --- |
| Megatron 大规模训练实验 | TP、PP、DP 与 interleaved 1F1B | 层内高频通信与层间单邻居通信分配到不同链路。 [Megatron §2–3](https://arxiv.org/abs/2104.04473) |
| DeepSeek-V3 | 16 路 PP、64 路跨 8 节点 EP、ZeRO-1 DP，报告说明训练未使用 TP | 节点限制路由控制 IB 扇出；DualPipe 把 EP 和 PP 传输嵌入前后向交错。 [DeepSeek-V3 §3.2](https://arxiv.org/html/2412.19437) |
| Kimi K3 | PP/VP、EP、ZeRO-1 DP、Pipeline ZeRO-2 梯度分片与 CP；KDA 层采用 KCP | CP 发递推摘要；MoonEP 在线规划冗余专家，等长本地输入设定下把目标定为每 rank 恰好 $Tk$ 条分派，并为迁移及反向归还梯度预留空间。 [Kimi K3 §5.1.2、§5.2](https://arxiv.org/html/2607.24653v2) |
| MiniMax-01 | Lightning Attention 路径使用 LASP+，Softmax GQA 路径使用 Varlen Ring Attention | 同一混合模型按层选择状态交换或 KV 交换。独立的 LASP-2 论文系统化比较状态聚合，并提出适用于混合注意力的序列并行方案。 [MiniMax-01 §3.1](https://arxiv.org/html/2501.08313) · [LASP-2](https://arxiv.org/abs/2502.07563) |

## 10. 后续技术发展

分层分片将参数 AG/RS 留在高速域，再同步外层副本的梯度分片。假设域内大小 $n_s$、外层大小 $n_r$，通信与 §4.2 采用同一 ring 口径，则外层 AllReduce 为每卡额外发送 $2(n_r-1)G/(n_r n_s)$，域内参数 AG 的常驻分片度仍是 $n_s$。循环 PP、状态式 CP 和分层 EP 则分别在调度图、递推代数与通信拓扑上缩短关键路径。联合设计需要以同一 token 负载下的峰值显存、最慢阶段时长、最忙链路字节和同步等待衡量收益。 [FSDP2 二维 mesh](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html) · [DeepSeek-V3 §3.2](https://arxiv.org/html/2412.19437)

## 11. 原始论文及源码链接

- **状态分片与优化器**。状态字节与分片通信见 ZeRO §3、§5–6。 [ZeRO](https://arxiv.org/abs/1910.02054) · [AdamW](https://arxiv.org/abs/1711.05101) · [DeepSpeed ZeRO 文档](https://deepspeed.readthedocs.io/en/latest/zero3.html) · [PyTorch FSDP1](https://docs.pytorch.org/docs/stable/fsdp.html) · [PyTorch FSDP2](https://docs.pytorch.org/docs/stable/distributed.fsdp.fully_shard.html)
- **TP、SP 与 PP**。TP 对偶通信见 Megatron-LM §3，SP 见激活重算论文 §4，交错调度见大规模训练论文 §2.2。 [Megatron-LM](https://arxiv.org/abs/1909.08053) · [Reducing Activation Recomputation](https://arxiv.org/abs/2205.05198) · [Megatron 大规模训练](https://arxiv.org/abs/2104.04473) · [GPipe](https://arxiv.org/abs/1811.06965) · [Zero Bubble Pipeline Parallelism](https://arxiv.org/abs/2401.10241) · [Megatron PP 源码](https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/pipeline_parallel/schedules.py)
- **上下文并行**。块级传输与序列/头重分布分别见 Ring Attention §3 与 Ulysses 的方法及通信分析。 [Ring Attention](https://arxiv.org/abs/2310.01889) · [DeepSpeed-Ulysses](https://arxiv.org/abs/2309.14509) · [LASP-2](https://arxiv.org/abs/2502.07563) · [MiniMax-01](https://arxiv.org/html/2501.08313)
- **专家并行与双向流水线**。训练拓扑及节点限制见 DeepSeek-V3 §2.1.2、§3.2；KCP 与 MoonEP 见 Kimi K3 §5。 [DeepSeek-V3](https://arxiv.org/html/2412.19437) · [DeepEP](https://github.com/deepseek-ai/DeepEP) · [DualPipe](https://github.com/deepseek-ai/DualPipe) · [Kimi K3](https://arxiv.org/html/2607.24653v2) · [MoonEP](https://github.com/MoonshotAI/MoonEP)
