---
title: "注意力内核与推理引擎优化：FlashAttention-1/2/3/4、PagedAttention、Continuous Batching、PD 分离与投机采样"
description: "沿 GPU 存储层级推导在线 Softmax、KV 分页、推理调度和无损投机采样。"
---

> **资料检索日期**：全文统一为 2026-12-03。  
> **溯源范围**：原始论文、官方模型报告、NVIDIA 产品规格和 PTX ISA、代表性开源实现。

## 1. 技术背景与研究动机

Roofline 用跨 HBM 的算术强度 $I=F/D$ 表示每传输一字节完成的 FLOP 数。给定计算峰值 $\Pi$ 和带宽 $\beta$，时间下界及转折点为

$$
T\ge\max(F/\Pi,D/\beta),\qquad I_\star=\Pi/\beta.
$$

使用 SXM 产品峰值、稠密 Tensor Core 和十进制带宽，一次乘加计 2 FLOP。片上容量用 KiB，Shared Memory 上限按 SM 计，实际还受每 CTA 上限、寄存器和驻留数约束。

| GPU | HBM 容量 / 带宽 | Shared Memory/SM | 稠密 BF16 / FP8（TFLOP/s） | 转折点 BF16 / FP8（FLOP/B） |
| --- | --- | --- | --- | --- |
| A100 80 GB SXM | 80 GB / 2.039 TB/s | 164 KiB | 312 / 无原生 FP8 | 153 / — |
| H100 SXM | 80 GB / 3.35 TB/s | 228 KiB | 约 989 / 1,979 | 295 / 591 |

H100 的 BF16 峰值约增长 3.17 倍，HBM 带宽约增长 1.64 倍。FP8 减少操作数的字节数，同时提高计算峰值，因此喂满 Tensor Core 仍需要提高复用率。HBM 经 L2 向 SM 供数，Shared Memory 暂存 tile，寄存器保存线程和 warp 局部状态。B200 另有每 SM 256 KiB TMEM，由 128 lanes × 512 columns × 32 bits 组成，供 Tensor Core 累加结果等经专用指令读写。TMEM、Shared Memory、指数执行单元与 HBM 各有独立吞吐约束。[A100 规格](https://www.nvidia.com/en-us/data-center/a100/) · [H100 规格](https://www.nvidia.com/en-us/data-center/h100/) · [Ampere 调优指南 §1.4.1](https://docs.nvidia.com/cuda/ampere-tuning-guide/) · [Hopper 调优指南 §1.4.1](https://docs.nvidia.com/cuda/hopper-tuning-guide/) · [PTX ISA 9.3，Tensor Memory](https://docs.nvidia.com/cuda/parallel-thread-execution/) · [FA-4 §2–3](https://arxiv.org/html/2603.05451v1)

## 2. 原有方法存在的问题

对单头 $L\times L$ 注意力，头维 $d$，每标量 $b$ 字节。拆成 GEMM、Softmax、GEMM，分数矩阵 $S$ 和概率矩阵 $P$ 各写读一次。工作集超过 L2 且这些访问落到 HBM 时，忽略额外 mask、归约和布局转换，有

$$
\begin{aligned}
F &\simeq 4L^2d,\qquad D\simeq 4bLd+4bL^2,\\
I &\simeq \frac{Ld}{b(L+d)}\underset{L/d\to\infty}{\longrightarrow} \frac{d}{b}.
\end{aligned}
$$

以 BF16、$d=128,L=16384$ 为例，两个中间矩阵共占 1 GiB，读写约 2 GiB/头，强度约 63.5 FLOP/B，低于 A100 与 H100 的 BF16 转折点。因果内核若真正跳过上三角，计算和二次流量均可减少；事后应用掩码仍可能物化完整矩阵。[FA-1 §2–3](https://arxiv.org/abs/2205.14135)

在服务端，按最大长度预留连续 KV 会留下未使用的槽位，不同长度的连续分配还会造成外部碎片。固定批次的短请求结束后，槽位要等最慢请求完成才释放给下一批。迭代级调度可以补位，但若允许一次完整长 Prefill 占用一轮，仍会拖长其他请求的 token 间隔。[PagedAttention §3–4](https://arxiv.org/abs/2309.06180) · [Orca §4](https://www.usenix.org/conference/osdi22/presentation/yu) · [Sarathi-Serve §3–4](https://arxiv.org/abs/2403.02310)

## 3. 核心思想

- **FA-1** 前向 Algorithm 1 外层遍历 KV tile，内层遍历 Q tile，一个 KV tile 给多个 Q tile 复用；相应的 Q、输出与行统计量随 KV 外循环反复加载或写回。每个分数 tile 完成在线归约后即可丢弃。反向通过保存的行统计量重算概率 tile，省去训练中长期保存注意力矩阵的开销。[FA-1 §3.1，Algorithms 1–2](https://arxiv.org/abs/2205.14135)
- **FA-2** 前向反转循环，把一个 Q tile 交给一个 CTA，CTA 在内层循环扫描 KV。输出累加器与行统计量持续驻留片上，最后只写回一次；不同 Q tile 也为小 batch 或少 head 的任务提供更多并行 CTA。代价是多个 CTA 重新读取 KV，部分流量可由 L2 承接。FA-1 的 CTA 内 split-K 按 key 位置给 warp 分工，部分输出贡献必须经共享内存交换与归并。归并在实数下满足结合律，但重复加一份贡献会改变分子或分母，具有非幂等性。FA-2 的 split-Q 给 warp 分配互不重叠的 query 行，让 warp 共享读取 K/V，各自完成对应行的归约，消除这类跨 warp 的部分输出合并。反向的梯度贡献归并另有调度。[FA-2 §3.1–3.3，Algorithms 1–2、Figure 2](https://arxiv.org/abs/2307.08691)
- **FA-3** 在 Hopper 上让生产 warp 通过 TMA 把后续 K/V tile 搬到环形 Shared Memory 缓冲。消费 warpgroup 等待 tile 就绪后发出异步 WGMMA，共四个 warp 参与一个 warpgroup；缓冲的就绪与复用须由 barrier 跟踪。Ping-Pong 让两个消费 warpgroup 的 GEMM 与 Softmax 交错，减少 Tensor Core 等待指数和归约的空档。组内软件流水还能将后续 tile 的 $QK^\top$ 与当前 Softmax 重叠；$PV$ 依赖该块概率以及输出累加器的重缩放。第三项改进用 Blockwise FP8 定标和随机 Hadamard 旋转降低离群值导致的量化误差。[FA-3 §3–4](https://arxiv.org/html/2407.08608) · [PTX ISA，WGMMA 与 TMA](https://docs.nvidia.com/cuda/parallel-thread-execution/)
- **FA-4** 在 B200 上利用 `tcgen05.mma` 将异步 MMA 结果写入 TMEM，并重排更大 tile 的流水。Tensor Core 提速快于共享内存和指数单元，论文通过软件模拟部分指数运算分摊硬件指数单元负载，并降低不必要的 Softmax 基准更新频率。反向使用 TMEM 和 2-CTA MMA 减少共享内存流量及全局原子加。官方实现采用 Python 嵌入式 CuTe DSL。[FA-4 §2–4](https://arxiv.org/html/2603.05451v1) · [官方实现](https://github.com/Dao-AILab/flash-attention/tree/main/flash_attn/cute)
- **服务栈**用页表把逻辑 KV 位置与物理分配解耦，用 Continuous Batching 在每次迭代重新组织活动请求，再通过 Chunked Prefill 限制单轮插入的 Prefill 工作。PD 分离进一步独立配置两个资源池，代价是要传输状态并管理两侧队列。投机采样让一次目标验证提交多个 token，利用同一轮内权重和部分历史 KV 的复用机会。[PagedAttention §4](https://arxiv.org/abs/2309.06180) · [Sarathi-Serve §4](https://arxiv.org/abs/2403.02310) · [DistServe §3–4](https://arxiv.org/abs/2401.09670) · [Speculative Decoding §2–3](https://proceedings.mlr.press/v202/leviathan23a.html)

## 4. 数学公式与推导

### 4.1 分块 Safe Softmax

对一个 query 行，分数为 $s_t=\mathbf{q}^{\top}\mathbf{k}_t/\sqrt{d}+a_t$，$a_t=-\infty$ 对应无效位置。令 $U_j$ 为前 $j$ 块的有效 key 集合，保存最大值、指数和、未归一化输出三个状态：

$$
\begin{aligned}
m^{(j)} &= \max_{t\in U_j}s_t,\\
\ell^{(j)} &= \sum_{t\in U_j}\exp\!\bigl(s_t-m^{(j)}\bigr),\\
\mathbf{u}^{(j)} &= \sum_{t\in U_j}\exp\!\bigl(s_t-m^{(j)}\bigr)\,\mathbf{v}_t.
\end{aligned}
$$

初态是 $(-\infty,0,\mathbf{0})$。加入新的有效索引集合 $J_j$ 时，旧指数项满足 $e^{s_t-m^{(j)}}=e^{s_t-m^{(j-1)}}e^{m^{(j-1)}-m^{(j)}}$。分母与加权和都能提取同一个重缩放系数，于是

$$
\begin{aligned}
m^{(j)}&=\max(m^{(j-1)},\max_{t\in J_j}s_t),\\
r_j&=e^{m^{(j-1)}-m^{(j)}},\quad w_{j,t}=e^{s_t-m^{(j)}},\\
\ell^{(j)}&=r_j\ell^{(j-1)}+\sum_{t\in J_j}w_{j,t},\\
\mathbf{u}^{(j)}&=r_j\mathbf{u}^{(j-1)}+\sum_{t\in J_j}w_{j,t}\,\mathbf{v}_t.
\end{aligned}
$$

跳过全掩码块；首个有效块的旧贡献直接置零，避免 $-\infty-(-\infty)$。最终输出 $\mathbf{o}=\mathbf{u}^{(J)}/\ell^{(J)}$，可保存 $\mathrm{LSE}=m^{(J)}+\log\ell^{(J)}$ 并在反向以 $p_t=e^{s_t-\mathrm{LSE}}$ 重建概率。整行全掩码须使用内核定义的边界策略，例如输出零。若存归一化输出 $\mathbf{o}^{(j-1)}$，如 FA-1 Algorithm 1，旧分子要以 $r_j\ell^{(j-1)}\mathbf{o}^{(j-1)}$ 恢复，且每块后还需除以新分母。两个不相交的 KV 分片可以先分别归约，再按共同最大值缩放其 $\ell,\mathbf{u}$ 并相加，这也给出 Decode split-KV 的最终归并。实数下等价，浮点舍入随归并顺序变化。FA-4 条件缩放允许在增量较小时继续使用旧基准，只要两项统计保持同一基准并满足指数动态范围约束。[Online Normalizer Algorithms 2–3](https://arxiv.org/abs/1805.02867) · [FA-1 Algorithm 1](https://arxiv.org/abs/2205.14135) · [FA-2 Algorithm 1](https://arxiv.org/abs/2307.08691) · [FA-4 §3.1.4](https://arxiv.org/html/2603.05451v1)

### 4.2 Blockwise FP8 与 Hadamard 旋转

在支持快速 Hadamard 变换的维度上，令 $R=D_\pm H_d$，其中 $D_\pm$ 是随机符号对角矩阵，$H_d$ 是归一化 Hadamard 矩阵。量化前有

$$
RR^\top=I,\qquad (QR)(KR)^\top=QK^\top.
$$

一个固定输入行 $x$ 的旋转坐标是随机符号加权和，二阶矩为 $\|x\|_2^2/d$，单一尖峰被摊到各坐标。设 $X$ 为待量化数据块，取逐元素最大绝对值 $a_X=\max_{m,n}|X_{m,n}|$，尺度为 $s_X=a_X/c_{\mathrm{FP8}}$。$c_{\mathrm{FP8}}$ 是格式的最大有限值，零块单独处理。将 $X/s_X$ 转为 FP8 后记作 $X_f$，则

$$
Q_iK_j^\top\approx s_{Q_iR}s_{K_jR}(Q_iR)_f(K_jR)_f^\top.
$$

Q/K 的缩放因子在对应分数 tile 应用，V 也可分块定标，计算 $PV$ 时计入其尺度和概率操作数的低精度表示。正交恒等式发生在量化前，FP8 仍有舍入和下溢误差。[FA-3 §4，Algorithm 3](https://arxiv.org/html/2407.08608)

### 4.3 页表与 PD 传输

页大小为 $P_b$ 个 token，请求 $r$ 的位置 $t$ 从零计数，页表记为 $\pi_r$，对应物理页及页内偏移

$$
(p,o)=(\pi_r[\lfloor t/P_b\rfloor],\, t\bmod P_b).
$$

固定大小池内任意空页都能满足单块分配，消除了这类块分配的外部碎片。单条活跃请求不考虑共享时恰好需要 $P_b\lceil L/P_b\rceil$ 个槽位，内部浪费局限在尾页且少于 $P_b$。当 $L=1,P_b=16$ 时单请求仍浪费 93.75%。vLLM 官方发布文给出的实践观察为 KV 浪费低于 4%，比例取决于请求长度分布和统计口径。并行采样或 beam 的共同前缀页用引用计数共享；向仍共享的未满页写入时，Copy-on-Write 为写入者复制旧有效槽位并更新其映射。满页之后可直接分配新页。现代 vLLM 的自动跨请求前缀缓存还可按完整块哈希复用。[PagedAttention §4.2–4.4、§7.2](https://arxiv.org/pdf/2309.06180) · [vLLM 发布文](https://vllm.ai/blog/2023-06-20-vllm) · [vLLM V1 Prefix Caching](https://docs.vllm.ai/en/latest/design/prefix_caching/)

对 $N$ 层同构 GQA，全量逻辑快照为 $D_{\mathrm{KV}}=LNh_{kv}(d_k+d_v)b$ 字节。实际传输以接收端缺失的页计费，加入尺度、填充和元数据。MLA 按实际存放的 latent 和解耦 RoPE key 维数计，混合循环层还须恢复同一边界的递归状态。设链路 $e$ 有效带宽 $\beta_e$、启动时延 $\tau_e$、承载字节 $D_e$，串行与充分切片流水的近似分别为

$$
\begin{aligned}
T_{\mathrm{serial}}&\approx T_{\mathrm{pack}}+\sum_e(\tau_e+D_e/\beta_e)+T_{\mathrm{install}},\\
T_{\mathrm{pipeline}}&\approx T_{\mathrm{pack}}+T_{\mathrm{fill}}+\max_e(D_e/\beta_e)+T_{\mathrm{install}}.
\end{aligned}
$$

跨节点可经 IB/RoCE RDMA，节点内可用 NVLink；若跨节点收包后再经 NVLink 重分发，两跳各自有流量和带宽，只有充分重叠时才接近瓶颈项。$T_{\mathrm{fill}}$ 含启动和流水首尾开销，$T_{\mathrm{install}}$ 含页映射安装和就绪同步。若 $N=32,h_{kv}=8,d_k=d_v=128,b=2,L=8192$，快照为 1 GiB。40 GB/s 的有效瓶颈带宽仅线速项就约 26.8 ms，200 GB/s 则约 5.4 ms。这些是模型估算。若 Decode 侧产出首 token，串行 TTFT 约为 $W_P+T_P+T_{\mathrm{xfer}}+W_D+T_{D,1}$；若 Prefill 侧已发出首 token，交接常反映在首个 ITL。

Prefill 一次处理许多 token，可在较大的 GEMM 中复用权重，通常更偏计算受限；长序列注意力仍可能受片上带宽、指数或 HBM 限制。小 batch Decode 的权重读取难摊薄，且每条请求要读各自的历史 KV；对单 query、$d_k=d_v$ 的 GQA，理想头间复用下注意力 KV 强度约 $2h_q/(b h_{kv})$ FLOP/B。混部的 Prefill 可能占据 Tensor Core、HBM 和整个迭代时间；分池要成本化处理跨节点交接和两阶段负载不均。[DistServe §2–4](https://arxiv.org/abs/2401.09670) · [Mooncake 系统设计](https://arxiv.org/abs/2407.00079) · [DeepSeek-V3 §3.4](https://arxiv.org/abs/2412.19437) · [Kimi K3 §5.4.1](https://github.com/MoonshotAI/Kimi-K3/blob/main/k3_tech_report.pdf)

### 4.4 无损投机采样与期望收益

固定已提交前缀，目标分布和草稿分布记为 $p,q$，均已应用实际采样变换并归一化。先抽 $X\sim q$，以 $\min(1,p(X)/q(X))$ 接受，满足 $q(x)=0$ 的位置不会被抽到。接受并输出 $x$ 的概率为 $\min(p(x),q(x))$，接受率为 $\alpha=\sum_x\min(p(x),q(x))=1-\frac12\sum_x|p(x)-q(x)|$。拒绝时从 $r(x)=[p(x)-q(x)]_+/(1-\alpha)$ 抽样，$\alpha=1$ 时无需构造剩余分布。边缘分布满足

$$
\Pr(Y=x)=\min(p(x),q(x))+(1-\alpha)r(x)=p(x).
$$

目标模型并行计算草稿路径上的条件分布，按顺序验证 $\gamma$ 个候选。首个拒绝处补一个 token 并丢弃该候选之后的草稿；全部通过后可从目标末位置额外采一个 bonus token。每步只使用其已通过的共同前缀，按条件概率逐步应用上式得到目标联合分布。实际还须处理 EOS、logits 处理与 KV 回滚。分布一致允许同一个随机种子生成不同序列。[Leviathan 等，§2–3、Algorithm 1](https://proceedings.mlr.press/v202/leviathan23a.html)

忽略 EOS 和生成预算，令 $\alpha_i$ 为前 $i-1$ 位均接受时第 $i$ 位的条件接受率。一次提交数等于连续接受数加一，因此

$$
G_\gamma=1+\sum_{k=1}^{\gamma}\prod_{i=1}^{k}\alpha_i.
$$

若各位置的条件接受率都等于 $\alpha<1$，上式化为 $G_\gamma=(1-\alpha^{\gamma+1})/(1-\alpha)$。若 $\alpha=1$，则 $G_\gamma=\gamma+1$。用 $T_1,D_1$ 表示目标单步时间和 HBM 字节数；下标 $d,v,o$ 分别表示草稿单步、目标整轮验证和其余整轮开销。串行成本模型给出

$$
\begin{aligned}
S_T &\simeq \frac{G_\gamma T_1}{\gamma T_d+T_v(\gamma)+T_o},\\
D_{\mathrm{token}}^{\mathrm{spec}} &\simeq \frac{\gamma D_d+D_v(\gamma)+D_o}{G_\gamma},\\
S_D &\simeq \frac{D_1}{D_{\mathrm{token}}^{\mathrm{spec}}}.
\end{aligned}
$$

$S_D$ 衡量每个提交 token 的 HBM 字节节省倍数，只有有效带宽近似相同且均带宽受限时才近似等于吞吐增益。验证把目标权重读取摊到多位置，历史 KV 是否同样摊薄取决于内核跨 query 复用的程度；拒绝的候选也可能已写过 KV。以 $\alpha=0.8,\gamma=4$ 为例，$G_\gamma=3.3616$。若 $T_d=0.08T_1,T_v=1.35T_1,T_o=0.05T_1$，$S_T\approx1.95$；若 $D_d=0.05D_1,D_v=1.20D_1,D_o=0.02D_1$，$S_D\approx2.37$。再多一位的期望提交增量是 $\alpha^{\gamma+1}$，但成本通常继续增长。树形草稿要按分支验证方案计算期望，整轮产生候选的 MTP 实现则应使用实测草稿时间取代 $\gamma T_d$。[Leviathan 等，§3](https://proceedings.mlr.press/v202/leviathan23a.html) · [EAGLE-3 §3](https://arxiv.org/abs/2503.01840)

## 5. 算法流程（含 SVG 流程图）

[![注意力内核与推理引擎优化全景图](/llms/diagrams/topics/attention-and-inference-kernels.svg)](/llms/diagrams/topics/attention-and-inference-kernels.svg)

图 1 展示从 HBM tile、片上归约和 KV 页映射到 PD 交接及验证的路径。块大小记作 $B_q,B_k$，页大小记作 $P_b$。图中按单头标注注意力 tile，KV 页按单层标注。点击可放大。[FA-2 Algorithm 1](https://arxiv.org/abs/2307.08691) · [FA-3 §3](https://arxiv.org/html/2407.08608) · [PagedAttention Figure 5](https://arxiv.org/pdf/2309.06180) · [DistServe Figure 6](https://arxiv.org/abs/2401.09670)

1. 调度器准备 query、位置和块表。内核为 query tile 建立状态，按 KV 索引取连续 tile，或通过页表定位物理页，再算分数、更新在线 Softmax 并写回结果。
2. 每轮 Continuous Batching 回收已结束的请求并补位。Sarathi-Serve 让正在生成的请求消耗本轮 Decode 槽位，再将有界 Prefill 块放进可用预算。TTFT 测请求到首 token 的时间，ITL 测相邻输出 token 的间隔，TPOT 通常按首 token 之后的耗时除以其余 token 数。平均 TPOT 会掩盖个别长 Prefill 引起的 ITL 尖峰。块过大会拖长混批迭代，块过小会增加迭代开销、降低 GEMM 效率并可能延长 TTFT。
3. PD 模式下，Prefill 侧可逐块产生可交接状态，传输端按目标布局复制缺失页。Decode 侧安装映射并等待相应范围就绪后才读取。投机验证若启用，提交接受的前缀，回收候选后缀，并按解码约定把纠正或 bonus token 纳入下一轮上下文。[Sarathi-Serve §4](https://arxiv.org/abs/2403.02310) · [DistServe §3–4](https://arxiv.org/abs/2401.09670) · [Speculative Decoding Algorithm 1](https://proceedings.mlr.press/v202/leviathan23a.html)

## 6. 关键代码实现（区分官方源码、HF 实现与内核伪代码/Triton/CUDA 实现）

| 来源 | 入口和阅读路径 |
| --- | --- |
| FlashAttention 作者官方 CUDA 实现 | `flash_attn/flash_attn_interface.py` 的 `flash_attn_func` 是 Python 入口；FA-2 的 `csrc/flash_attn/src/flash_fwd_kernel.h` 可沿 `compute_attn_1rowblock` 阅读 CTA 的 Q 行块。Hopper 实现查 `hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp`；FA-4 查 `flash_attn/cute/flash_fwd_sm100.py` 的前向结构。 |
| vLLM 官方引擎 | V1 的 `vllm/v1/core/kv_cache_manager.py` 中 `KVCacheManager.allocate_slots` 处理槽位分配；`vllm/v1/core/sched/scheduler.py` 中 `Scheduler.schedule` 分配迭代预算；历史 CUDA 内核可从 `csrc/attention/attention_kernels.cuh` 的 `paged_attention_kernel` 理解逻辑块索引。V1 会按后端选择内核。 |
| Hugging Face Transformers 适配 | `src/transformers/modeling_flash_attention_utils.py` 的 `_flash_attention_forward` 处理张量布局、变长路径并调用后端。模型选项 `attn_implementation` 属于框架路由层，CTA 分块和实际页布局由选中的后端实现。 |
| DeepSeek 官方参考推理 | `inference/model.py` 的 `MLA.forward` 可检查朴素和 absorb 路径的缓存组织。分离资源池与线上拓扑见技术报告 §3.4。 |

源码定位随版本演进，链接指向公开实现。[FlashAttention](https://github.com/Dao-AILab/flash-attention) · [vLLM](https://github.com/vllm-project/vllm) · [Transformers](https://github.com/huggingface/transformers/blob/main/src/transformers/modeling_flash_attention_utils.py) · [DeepSeek-V3 官方 inference/model.py](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py)

以下为 FA-2 式前向伪代码，省略布局变换和异步流水。按单头示意，Q tile 为 `[Bq,d]`，K/V tile 为 `[Bk,d]`，行向量按列广播，分数 tile 为 `[Bq,Bk]`。

~~~text
并行为每个 Q 行块运行一个 CTA：
    载入 Q 块；初始化 m、ell、acc
    对该块可见的每个 KV 块：
        载入 K、V；分页后端可通过块表解析 K、V 地址
        S = Q @ K.T / sqrt(d)，应用因果和长度掩码
        对有有效分数的行：
            更新 m_new；令旧状态系数 r = exp(m - m_new)
            P = exp(S - m_new)
            ell = r * ell + 按行求和(P)
            acc = r * acc + P @ V
            m = m_new
    写出有效行 acc / ell 及可选的 logsumexp
~~~

## 7. 时间和空间复杂度分析

| 路径 | 计算与数据移动 |
| --- | --- |
| 标准注意力 | 前向 $\Theta(L^2d)$ FLOP，物化中间张量 $\Theta(L^2)$ 元素。 |
| FlashAttention | 稠密前向仍为 $\Theta(L^2d)$ FLOP；输出与保存的统计量总空间为 $O(Ld+L)$。若以元素数计片上预算 $M$，FA-1 论文在其模型的适用范围给出 $O(L^2d^2/M)$ HBM 元素访问上界。 |
| FA-2 的 Q 外循环 | 忽略 L2 命中，设每 CTA 持有 $B_q$ 行，KV 读取上界约 $2Ld\lceil L/B_q\rceil$ 元素，另有 $O(Ld)$ 的 Q/O 及行统计量访问。有效 tile 受累加器、分数缓冲、共享内存和 occupancy 共同约束。 |
| 分页 Decode | 每个 query 头仍需扫描可见历史，稠密 attention 每序列约 $\Theta(Lh_qd)$ FLOP，页表 $\Theta(\lceil L/P_b\rceil)$ 个索引。无共享时 KV 空间按实际长度线性增长加尾页；有共享时按唯一物理页计。 |
| PD 与投机验证 | PD 的每次交接时间含路径瓶颈字节项和双侧排队。验证增加候选位置的计算和临时 KV，平均每输出 token 的时间与字节用 §4.4 的整轮成本除以期望提交数。 |

FlashAttention 用 tile 复用取代全矩阵存取。只有合适的片上容量、tile 或 L2 命中才会进一步降低读流量。KV 很长且 query 只有一行时，可把扫描分发给多个 CTA 提高并行度，再按 §4.1 的归并规则合并，增加一轮部分状态存取与归约。[FA-1 §3.2，Theorem 2](https://arxiv.org/abs/2205.14135) · [FA-2 §3](https://arxiv.org/abs/2307.08691) · [PagedAttention §4](https://arxiv.org/abs/2309.06180)

## 8. 优势与局限

- FlashAttention 保留稠密注意力的实数语义并降低 HBM 中间流量。短序列的调度开销、不适合 tile 的头维、低占用和不规则掩码会压低收益。BF16/FP16 下预期有归约顺序的浮点差异，FP8 还引入量化误差。[FA-1 §3–4](https://arxiv.org/abs/2205.14135) · [FA-3 §5](https://arxiv.org/html/2407.08608)
- 分页容纳更多活动序列，但过小的页增加间接寻址与元数据，过大的页增加尾页空槽和 COW 流量。Continuous Batching 避免固定批次的等待，内存不足、预算或优先级仍会使请求排队；Chunked Prefill 与 PD 的价值取决于 TTFT 和 ITL 的联合 SLO。[PagedAttention §7](https://arxiv.org/abs/2309.06180) · [Sarathi-Serve §5–6](https://arxiv.org/abs/2403.02310) · [DistServe §5–6](https://arxiv.org/abs/2401.09670)
- PD 可隔离阶段干扰，但网络拥塞、前缀失配、TP 重分片与池间负载不平衡都会影响尾延迟。草稿准确且目标验证成本小才有投机收益；高并发时权重已经在 batch 内摊薄，验证扩大 batch 后也可能由访存受限转向算力受限。[DistServe §3–4](https://arxiv.org/abs/2401.09670) · [Leviathan 等，§3–4](https://proceedings.mlr.press/v202/leviathan23a.html)

## 9. 实际使用该技术的代表性模型

| 模型 | 可溯源的工程实践 |
| --- | --- |
| DeepSeek-V3 | 技术报告 §3.4 在 H800 集群公开分离 Prefill 和 Decode。Prefill 最小单元是 4 节点/32 GPU，attention 用 TP4+SP 与 DP8；Decode 最小单元为 40 节点/320 GPU，attention 用 TP4+SP 与 DP80。节点间 IB、节点内 NVLink。报告同时描述的 MoE all-to-all 是专家 dispatch/combine 流量，§4.3 则以实际 KV 交接载荷建模。公开参考实现可核对 MLA 压缩缓存，报告 §2.2 说明 MTP 可用于投机。 |
| GLM-5 | 技术报告 §3.6.2 描述 slime 的多轮 Agentic RL rollout。长历史 Prefill 会干扰 DP-attention 下正在进行的 Decode，因此将两阶段放到专用资源；并结合 FP8 rollout 与小 batch 下的 MTP。该章节披露的是 rollout 场景，商用 API 的同类部署拓扑未公开。 |
| Kimi K3 | 报告 §5.4.1 描述线上 KDA–MLA 混合缓存。固定大小 KDA 状态和按 token 增长的 MLA 页放在同一池，在一致的前缀边界恢复；在 P/D 不同 TP 度数的场景中，以 head 为最小传输粒度在传输路径重布局，避免 GPU 侧另做重排。§5.4.2 的 KDA 投机验证把 projection cache 留在 Decode，因此 P/D 交接载荷与非投机服务一致。 |

[DeepSeek-V3 §2.2、§3.4](https://arxiv.org/abs/2412.19437) · [GLM-5 §3.6.2](https://arxiv.org/abs/2602.15763) · [Kimi K3 §5.4.1–5.4.2](https://github.com/MoonshotAI/Kimi-K3/blob/main/k3_tech_report.pdf)

## 10. 后续技术发展

EAGLE-3 将目标模型低、中、高层特征融合，供轻量草稿模型直接预测 token，并通过训练时模拟自回归草稿过程缓解多步分布偏移。其树形候选可提高找到可接受前缀的机会，但验证需用与树拓扑一致的因果掩码和采样逻辑。DeepSeek-V3 的 MTP 在训练中沿连续深度预测后继 token，共用部分参数并保持预测因果链；推理可复用 MTP 模块产生候选。二者主要改变草稿质量和代价，是否严格保持采样分布取决于实际的目标验证和拒绝补样规则。[EAGLE-3 §3](https://arxiv.org/abs/2503.01840) · [DeepSeek-V3 §2.2](https://arxiv.org/abs/2412.19437) · [Leviathan 等，Algorithm 1](https://proceedings.mlr.press/v202/leviathan23a.html)

内核侧，FA-4 显示仅提升 MMA 峰值会让 Softmax、共享内存和同步依赖占据更大比例。服务侧，缓存感知路由可以优先选择已有前缀的实例，使通信模型中的增量 $D_e$ 变小；异构或混合注意力模型还要求 KV 页与递归状态在同一 token 边界就绪。对这些方案做端到端比较时，吞吐需要与 TTFT、TPOT 和 ITL 的分位数共同衡量，同时记录缓存命中率、传输字节与投机实际提交率。[FA-4 §3](https://arxiv.org/html/2603.05451v1) · [Mooncake](https://arxiv.org/abs/2407.00079) · [Kimi K3 §5.4](https://github.com/MoonshotAI/Kimi-K3/blob/main/k3_tech_report.pdf)

## 11. 原始论文及源码链接

- 在线归一化算法与 FlashAttention 各代论文。[Online Normalizer](https://arxiv.org/abs/1805.02867) · [FA-1](https://arxiv.org/abs/2205.14135) · [FA-2](https://arxiv.org/abs/2307.08691) · [FA-3](https://arxiv.org/abs/2407.08608) · [FA-4](https://arxiv.org/abs/2603.05451)
- 硬件规格和指令语义。[NVIDIA A100](https://www.nvidia.com/en-us/data-center/a100/) · [NVIDIA H100](https://resources.nvidia.com/en-us-gpu/h100-datasheet-24306) · [PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/)
- 分页、迭代调度、Chunked Prefill 与 PD 论文。[PagedAttention](https://arxiv.org/abs/2309.06180) · [Orca](https://www.usenix.org/conference/osdi22/presentation/yu) · [Sarathi-Serve](https://arxiv.org/abs/2403.02310) · [DistServe](https://arxiv.org/abs/2401.09670) · [Mooncake](https://arxiv.org/abs/2407.00079)
- 投机采样与代表性模型报告。[Speculative Decoding](https://proceedings.mlr.press/v202/leviathan23a.html) · [EAGLE-3](https://arxiv.org/abs/2503.01840) · [DeepSeek-V3](https://arxiv.org/abs/2412.19437) · [GLM-5](https://arxiv.org/abs/2602.15763) · [Kimi K3](https://github.com/MoonshotAI/Kimi-K3/blob/main/k3_tech_report.pdf)
- 官方源码及框架适配。[FlashAttention](https://github.com/Dao-AILab/flash-attention) · [vLLM](https://github.com/vllm-project/vllm) · [Sarathi-Serve](https://github.com/microsoft/sarathi-serve) · [slime](https://github.com/THUDM/slime) · [Transformers](https://github.com/huggingface/transformers)
