---
title: "MoE 低精度计算与通信重叠：FP8/MXFP4、Grouped GEMM、DeepEP 与 DualPipe"
description: "沿 MoE dispatch、专家计算与 combine 推导细粒度量化、Hopper 累加晋升、拓扑感知通信和双向流水线空泡。"
---

> **资料检索日期**：2026-12-03  
> **溯源范围**：DeepSeek-V3 训练报告与官方推理内核、OCP MX 规范、NVIDIA PTX ISA、DeepGEMM、DeepEP、DualPipe 及 DeepSeek-V4 报告。

## 1. 技术背景与研究动机

专家并行（EP）把不同专家放到不同 GPU。每个 token 先按 top-k 路由分发，再由相应专家处理，最后将结果送回并按路由权重求和。矩阵乘法性能、激活传输量和流水线空泡共同决定训练吞吐。DeepSeek-V3 报告在其跨节点 EP 配置中观察到计算与通信开销约为 1:1，因此同时使用细粒度 FP8、面向拓扑的 All-to-All 和 DualPipe 来缩短关键路径。[DeepSeek-V3 §3.2–3.3](https://arxiv.org/html/2412.19437)

## 2. 原有方法存在的问题

整张量共用 scale 时，一行激活中的离群值会压缩其他行可用的表示范围。单个专家启动一个 GEMM 时，小批次和路由不均会降低占用率并产生尾部。跨机 All-to-All 若按目标 GPU 独立发送，会针对同节点的多个专家重复传输相同向量。即使将通信和计算放在不同 stream，上下游依赖和 SM、L2、内存带宽争用仍可把等待暴露在关键路径。单向流水线还需要填充和排空，计算越快，固定通信延迟与调度空隙越容易显露。

## 3. 核心思想

| 层次 | 设计 | 解决的问题 |
| --- | --- | --- |
| 数值表示 | 1×128 激活 tile、128×128 权重 block，沿归约轴应用 scale | 缩小动态范围共享跨度 |
| Tensor Core | 周期性读出低精度部分和并用 FP32 继续累加 | 限制长归约的累加误差 |
| 专家调度 | Grouped GEMM，专家 token 段对应不同权重 | 合并 launch，提高小矩阵的可调度性 |
| EP 通信 | IB 跨机后 NVLink 转发，warp 分工与计算并发 | 降低跨机复制和通信 SM 占用 |
| PP 调度 | 双向注入，通过拆分 Dgrad/Wgrad 填补空档 | 减少填充、排空与通信暴露 |

## 4. 数学公式与推导

### 4.1 组量化、形状与反量化 GEMM

设单个专家的激活 X 为 [M,K]、权重 W 为 [N,K]。输出 Y=XWᵀ 为 [M,N]。记 G=⌈K/128⌉、H=⌈N/128⌉。对量化块 $\mathcal{B}$，十进制 448 是 E4M3FN 的最大有限值。按线性尺度进行量化可写为

$$
\begin{aligned}
a_{\mathcal{B}} &= \max_{x\in\mathcal{B}}|x|,\qquad
s_{\mathcal{B}}=\frac{\max(a_{\mathcal{B}},\eta)}{448},\\
Q_{\mathcal{B}}(x) &= \operatorname{round}_{\mathrm{E4M3FN}}(x/s_{\mathcal{B}}),\qquad
\widehat x=s_{\mathcal{B}}Q_{\mathcal{B}}(x).
\end{aligned}
$$

其中 $\eta>0$ 是幅度下限。官方推理代码 `act_quant_kernel` 取 $\eta=10^{-4}$，在 `ue8m0` 分支还将 $s_{\mathcal{B}}$ 向上取整到最近的二次幂。V3 Fprop 的激活 scale 张量形状为 [M,G]，权重 scale 为 [H,G]。令 $I_g$ 为 $K$ 轴第 $g$ 组的下标集合，$j(n)=\lfloor n/128\rfloor$ 为权重输出行所在块。因为相乘两数的 scale 在该组内为常数，可以提出内层求和：

$$
\begin{aligned}
P_{m,n,g}&=\sum_{k\in I_g}Q_X(m,k)Q_W(n,k),\\
\widehat Y_{m,n}&=\sum_{g=0}^{G-1}s_X(m,g)s_W(j(n),g)\,P_{m,n,g}.
\end{aligned}
$$

例如 M=96、K=7168、N=2048 时，G=56、H=16，激活和权重 scale 分别为 [96,56] 与 [16,56]。第 129 行权重（从零编号）在每个 K 组用第 1 行权重 scale，并与各激活行的 scale 广播相乘。

因此每个 K 组先做 FP8 点积，再按输出 tile 内的行、列广播两个 scale 并加到 FP32 输出累加器。不同 g 的 scale 可以不同，跨组完整点积之后统一乘 scale 会改变结果。尾部 K 组的无效元素用零填充。记激活、权重的反量化结果为 $\widehat X=X+E_X$ 与 $\widehat W=W+E_W$，令 $\widehat Y=\widehat X\widehat W^{\top}$，暂忽略乘加舍入，则

$$
\widehat Y-Y=E_X W^\top+X E_W^\top+E_X E_W^\top.
$$

三项可用相容范数分别界定。缩小分组主要降低共享离群值的范围，仍有组内舍入和下溢。非下溢、未饱和的常规范围内，绝对误差至多约为所在量化格的半间距乘 scale。训练反向中，令 D 为 [M,N] 的输出梯度，有 Dgrad=DW 和 Wgrad=DᵀX。它们分别归约 N 和 M，所以应按相应归约轴与布局对操作数重新检查 scale 排列。V3 图 6 说明三种线性 GEMM 均采用 FP8 混合精度。图 7 的 1×128/128×128 形状专门画的是 Fprop，附录 B.2 还讨论了 Dgrad 对粗粒度激活缩放的敏感性。[DeepSeek-V3 §3.3.1–3.3.2、图 6–7、附录 B](https://arxiv.org/html/2412.19437)

### 4.2 Hopper 约 14-bit 内部累加与 CUDA Core 晋升

DeepSeek-V3 §3.5.2 描述其观察到的 Hopper 路径：32 个乘积按最大指数右移对齐，只保留各尾数的高约 14 位参与加法，内部累加也受限。这里的位宽指内部有效累加精度。PTX 目的寄存器的 FP32 类型只描述接口，内部精度应据报告与 PTX 的数值语义分别判断。报告的 H800 初步测试中，K=4096 的随机矩阵 GEMM 最大相对误差接近 2%，数值取决于测试分布、实现及相对误差分母。PTX ISA 9.3 §9.7.16 中，Hopper WGMMA 是异步 warpgroup 操作，目标要求 sm_90a，读取结果前需满足异步组完成和寄存器访问顺序。[DeepSeek-V3 §3.3.2、§3.5.2](https://arxiv.org/html/2412.19437) · [NVIDIA PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/#asynchronous-warpgroup-level-matrix-multiply-accumulate-instructions)

DeepSeek-V3 每 128 个 K 元素晋升一次，对应四条 K=32 的 WGMMA。固定输出位置 $(m,n)$。记 $\epsilon_g$ 为该位置第 $g$ 组 Tensor Core 部分和的误差，$a_g$ 为两项量化尺度的乘积。用 $\operatorname{fl}_{32}$ 整体表示组间 FP32 尺度乘积和逐组累加的舍入：

$$
\begin{aligned}
a_g &= s_X(m,g)s_W(j(n),g),\\
\widetilde Y_{m,n}
&=\operatorname{fl}_{32}\!\left[\sum_{g=0}^{G-1} a_g(P_{m,n,g}+\epsilon_g)\right].
\end{aligned}
$$

相对于精确量化矩阵乘法，在忽略溢出、下溢时，可将误差拆成至多 $\sum_g|a_g\epsilon_g|$ 的组内误差，以及 FP32 尺度乘积和组间求和的舍入误差。若用一次 FP32 乘法计算 $a_g$，再对每组做一次 FP32 FMA，后者可用 $\gamma_{G+1}\sum_g|a_g(P_{m,n,g}+\epsilon_g)|$ 界定，其中 $\gamma_k=ku/(1-ku)$、$u=2^{-24}$，要求 $(G+1)u<1$。晋升缩短低精度归约链，组内丢掉的位仍无法恢复。晋升更频繁会增加同步、寄存器存活与 CUDA Core 指令。V3 报告用不同 warpgroup 交错进行 MMA 和晋升来摊销成本。[DeepSeek-V3 §3.3.2、图 7(b)](https://arxiv.org/html/2412.19437)

### 4.3 MXFP4：32 元素共享 E8M0

OCP MX 规定 MXFP4 的 payload 为 32 个 E2M1 值和一个 8 位 E8M0 共享 scale。有限 E2M1 幅值为 0、0.5、1、1.5、2、3、4、6。单块值可表示为 2ᵉqᵢ。无 padding 或元数据时，每元素 4+8/32=4.25 bits，适合降低专家权重搬运成本。块 scale 为二的幂，硬件可以将两个 scale 合并到部分和的指数路径。V3 的 FP8 分块方案与 microscaling 思想一致，其 tile 几何和 scale 存储与 OCP MXFP4 有区别。

DeepSeek-V4 §5.2.1 给出后训练 QAT 的一个使用方式：专家的 FP32 master weight 先量化为 MXFP4，再转换到 FP8 进行专家计算。对某个目标 FP8 block 选定公共尺度 s₈ 后，每个 FP4 子块的 E2M1 payload 值 q 换算为 (s₄/s₈)q 存入 E4M3。若该块中所有换算结果均可被 E4M3 精确表示，即可保持已量化权重的值。E2M1 有效尾数精度较低，二次幂缩放主要消耗 E4M3 的指数范围，尺度跨度过大时须重新检查上溢与次正规数粒度。报告的无损结论针对实测权重从 FP4 到 FP8 的转换，FP32 到 FP4 仍有量化误差。[OCP MX v1.0 §5](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf/) · [DeepSeek-V4 §5.2.1](https://arxiv.org/html/2606.19348)

### 4.4 Grouped GEMM：不同 M、共享 K 和 N

设 router 对 T 个 token 各选 k 个路由专家，令 M_e 为派发到专家 e 的有效行数，按专家将激活打包成连续或掩码布局。单个线性层的计算与组合式为

$$
\begin{aligned}
Y_e &= X_eW_e^{\top},\qquad
X_e\in\mathbb{R}^{M_e\times K},\quad W_e\in\mathbb{R}^{N\times K},\\
\mathbf{z}_t &= \sum_{e\in\mathcal{E}_t}g_{t,e}\,\operatorname{Expert}_e(\mathbf{x}_t).
\end{aligned}
$$

连续布局用 prefix offsets 或按 M tile 的专家 ID 定位权重。令 b_M、b_N 为输出 tile 尺寸，专家 e 有 ⌈M_e/b_M⌉⌈N/b_N⌉ 个输出 tile。持久化 CTA 可取下一个专家 tile，在不跨专家边界的前提下，复用同一内核服务多个形状；每个专家的 padding 行不可写回有效结果。解码时 M_e 小且变动快，可使用容量维加有效行数的 masked layout，减少 CPU 读取动态形状导致的同步。Grouped GEMM 优化的是组织、占用与调度，负载倾斜造成的最忙 rank 仍约束整步用时。[DeepGEMM 官方仓库与测试](https://github.com/deepseek-ai/DeepGEMM)

### 4.5 跨节点通信与重叠下界

对于源 token t，记 d_t 为它命中的远端节点数。设 FP8 行含 K 字节 payload 和 4⌈K/128⌉ 字节 FP32 scale。在每个目标节点只发送一次全量向量的理想 dispatch 计数中，跨机向量字节为

$$
V_{\mathrm{IB,dispatch}}^{\mathrm{payload}}
=\sum_t d_t\bigl(K+4\lceil K/128\rceil\bigr).
$$

实际还需传 token ID、top-k 路由等元数据，并受分块与对齐影响。combine 若使用不同精度，或在目标节点先局部归约，需重新计其字节，不能直接把 dispatch 流量乘二。DeepSeek-V3 §3.2.2 给出的特定集群带宽为 NVLink 160 GB/s、IB 50 GB/s。每 token 最多去 4 个节点，先发至同节点内 GPU 索引的接收端，再用 NVLink 发给本节点持有专家的 GPU。报告按 160/50≈3.2 粗估可承载的节点内转发放大倍数。

20 SM 被分为 10 个通信 channel。dispatch 的 warp 角色分别是 IB 发送、IB 到 NVLink 转发、NVLink 接收。combine 的角色分别是 NVLink 发送、NVLink 到 IB 转发及累加、IB 接收及累加。以 chunk 流水方式并行两个链路阶段。忽略启动和争用时两段稳态传输耗时接近分段最大值，区分 IB 与 NVLink 上实际字节数。对于无依赖冲突的一对计算和通信窗口，理想重叠有

$$
\begin{aligned}
T_{\mathrm{overlap}} &\ge \max(T_{\mathrm{compute}},T_{\mathrm{comm}}),\\
T_{\mathrm{exposed}}^{\mathrm{ideal}} &= \max(0,T_{\mathrm{comm}}-T_{\mathrm{compute}}).
\end{aligned}
$$

实际应使用分配过 SM 后仍能达到的带宽与算力。缓存争用、队列反压、网络拓扑和最后一批 token 的依赖会增加暴露时间。20 SM 是该配置的报告值，DeepEP 接口的 SM 预算随版本及工作负载而变。[DeepSeek-V3 §3.2.2](https://arxiv.org/html/2412.19437) · [DeepEP README](https://github.com/deepseek-ai/DeepEP)

### 4.6 DualPipe：双向空泡与反向拆分

对线性层，Dgrad 产生上游传播必需的输入梯度，Wgrad 需要本层前向激活与输出梯度，可以在依赖允许时推迟至优化器更新前。DualPipe 将反向 Attention 和 MLP 也按此拆分。局部配对中，调度器让一方向的前向 Attention/MLP 与另一方向的 EP、PP 通信或反向计算交错，并为不同块保留各自的数据就绪事件。

令 P 为偶数 PP 阶段数，F、B 分别为单前向和完整反向 chunk 时间，W 为 Wgrad 时间，C 为一对前反向 chunk 重叠后的耗时，即论文的 F&B。DeepSeek-V3 表 2 的比较口径为

$$
\begin{aligned}
\mathcal{B}_{\mathrm{1F1B}}&=(P-1)(F+B),\\
\mathcal{B}_{\mathrm{ZB1P}}&=(P-1)(F+B-2W),\\
\mathcal{B}_{\mathrm{DualPipe}}&=(P/2-1)(C+B-3W).
\end{aligned}
$$

表中空泡是同一 PP 阶段数下的调度时间模型。1F1B 的填充、排空边长为 P−1，ZB1P 用可移位的 Wgrad 填补每级对应的 2W 空档。DualPipe 从两端同时注入，排程边界沿每个半程跨 P/2−1 级，表中的每级未覆盖项为配对窗 C 加一段完整反向 B，减去可移位的 3W。C 应由具体 F/B 重叠排程得到，不能直接代成 F+B 或 max(F,B)。这些系数来自论文图 5 的阶段排列与表 2 的记账，形状、执行时间或网络不均匀时需回到分 rank 的关键路径。

取 P=8、F=1、B=2、W=1、C=2.4 作代入示例，三种空泡分别为 21、7 和 4.2 时间单位。空泡占比要再除以对应排程的总时间。表 2 的参数与激活口径中，DualPipe 为两份参数与 P+1 个单位的活跃激活，1F1B 和 ZB1P 为一份参数与 P 个单位激活。需满足阶段和微批次数均为偶数。延迟 Wgrad 还要求激活和输出梯度留存到该任务结束。[DeepSeek-V3 §3.2.1、图 4–5、表 2](https://arxiv.org/html/2412.19437) · [DualPipe 官方实现](https://github.com/deepseek-ai/DualPipe)

## 5. 算法流程（含 SVG 流程图）

![专家路由、FP8 分组量化、跨节点分发、Grouped GEMM 和聚合的流程图](/llms/diagrams/topics/moe-ep-flow.svg)

图 1．EP 前向数据路径及张量形状。基于 DeepSeek-V3 §3.2.2、图 7 和 DeepEP 的 expanded expert layout 绘制。（资料检索日期 2026-12-03）。

![DualPipe 双向微批流水线与计算通信重叠](/llms/diagrams/deepseek/dualpipe-schedule.svg)

图 2．仓库中的 DualPipe 示意图。来源为 DeepSeek-V3 §3.2.1–3.2.2、图 4–5 与表 2。（资料检索日期 2026-12-03）。

同一专家 token 段必须在 dispatch 已完成后才能被 GEMM 消费，combine 只能读已完成的专家输出。把前向 dispatch 写成复制与置换算子 D，把路由权重写入对角算子 G，则 combine 可写成 DᵀG。反向先按 GᵀD 将上游梯度加权派发给专家，专家输入梯度再按 Dᵀ 回送并累加；对路由权重的梯度则是对应专家输出与原 token 上游梯度的内积。异步执行的收益来自让独立 chunk 的阶段并发，同时让这些依赖由事件或更细粒度的就绪标记强制执行。

## 6. 关键代码实现（区分官方源码、HF 实现与内核伪代码/Triton/CUDA 实现）

仓库的 research/deepseek/deepseek-v3/official_kernel.py 是官方推理源码的本地副本。act_quant_kernel 以一维连续 128 元素为 program 做 FP32 amax、scale 和 E4M3FN 转换。act_quant 检查末维整除及连续性，输出 scale 用 FP32。可选 ue8m0 分支令尺度成为向上取整的二次幂，函数依旧为 scale 分配 FP32 张量。weight_dequant_kernel 按二维 tile 选择权重 scale 并 mask 边界。fp8_gemm_kernel 固定 BLOCK_SIZE_K=128，以 M、N tile 启动并 autotune。其 A scale 索引为 m·G+g，B scale 索引为 floor(n/128)·G+g，组内用 tl.dot，再乘外积 scale 加入 FP32 accumulator。输出会转换成调用方默认 dtype，边界经 store mask 保护。该 Triton 代码展示缩放和分段求和，是否使用指定 Hopper 指令序列要查看目标编译结果。训练报告中的四条 WGMMA、CUDA Core 晋升及多 warpgroup 调度来自论文，推理参考函数也只处理单 GEMM。[官方 DeepSeek-V3 inference/kernel.py](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/kernel.py)

下面用两层伪代码说明 per-tile 数值路径和通信边界。WG 组提交、等待、shared-memory proxy fence 和 epilogue 的具体顺序须按实现与 PTX 语义确定。

~~~python
# 单个输出 tile。tile 内有效行只对应一个专家。
acc = zeros_f32(tile_m, tile_n)
for g in reduction_groups(K, width=128):
    partial = fp8_dot_group(x_payload_tile(g), w_payload_tile(g))
    # 异步 MMA 完成后方可在 CUDA Core 消费寄存器中的部分和
    sx = x_scale[row_ids, g]
    sw = w_scale[col_ids // 128, g]
    acc = fma_f32(partial, sx[:, None] * sw[None, :], acc)
store_valid_rows_and_columns(acc)
~~~

~~~python
# 逻辑 API。buffer 和 handle 必须保活到相应事件完成。
packed, expert_layout, handle, recv_ready = dispatch_async(x_fp8, scales, routes)
compute_stream.wait(recv_ready)
expert_out = grouped_experts(packed, expert_layout, expert_weights)
expert_ready = compute_stream.record_event()
y, output_ready = combine_async(expert_out, handle, after=expert_ready)
consumer_stream.wait(output_ready)
~~~

生产实现中，DeepGEMM 管理 expert tile 调度，DeepEP 管理 dispatch/combine、布局、handle 和事件。官方 README 所示 DeepEP V2 以 EPBuffer 统一训练、prefill 和 decode，支持 expanded layout，与早期 V1 的 Buffer/API 不同。DualPipe 官方仓库实现流水线调度，并通过阶段接口交由模型代码执行 chunk。Hugging Face Transformers 的 DeepSeek-V3 模型文件提供模型层和专家路由适配，具体选择的专家后端及分布式训练调度需看运行配置。[DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) · [DeepEP](https://github.com/deepseek-ai/DeepEP) · [DualPipe](https://github.com/deepseek-ai/DualPipe) · [Transformers modeling_deepseek_v3.py](https://github.com/huggingface/transformers/blob/main/src/transformers/models/deepseek_v3/modeling_deepseek_v3.py)

## 7. 时间和空间复杂度分析

单个专家线性层的 useful FLOPs 约为 2M_eKN，所有专家合计约为 2TkKN，其中 T 是参与路由的 token 数，k 为每 token 的专家数。对齐实现中有效行 M_e 可能扩至 b_M⌈M_e/b_M⌉，应以实际提交的 tile 数估计 Tensor Core 利用率。FP8 在线量化扫描激活为 O(MK)，如需要在线量化权重则额外 O(NK)。scale 乘法和 FP32 组间累加为 O(MN⌈K/128⌉)。

单个线性层 FP8 操作数及 scale 所需字节为

$$
B_X=MK+4M\lceil K/128\rceil,\qquad
B_W=NK+4\lceil N/128\rceil\lceil K/128\rceil.
$$

K、N 整除时，FP32 scale 的字节开销分别约为激活 payload 的 3.125% 和权重 payload 的 0.0244%。输出、FP32 master weight、梯度、优化器状态、通信双缓冲与 padding 另计。分段累加可以保留一个输出 tile 的最终累加器及一组临时部分和，无需在全局内存保存 [M,N,G]。通信时间受最忙 rank 和最拥塞链路约束，可用各链路的有效字节量除以持续带宽，再加启动延迟与未被遮盖的等待。论文的空泡时间在相同排程条件下不随微批次数增加，增加微批通常会降低空泡占比，同时拉长一次迭代的有用计算段。

## 8. 优势与局限

细粒度量化与频繁晋升提高数值可用性，代价包括 scale 布局、重排和 CUDA Core 指令。Grouped GEMM 能减少启动并组织不等长专家段，接收数倾斜和尾部 padding 仍会降低效率。Warp specialization 用有限 SM 驱动数据流，收益取决于链路速率和触发起点。DualPipe 增加可调度窗口，也增加参数副本、活跃激活及依赖管理复杂度。数值和吞吐均应按实际形状、硬件及拓扑验证。

## 9. 实际使用该技术的代表性模型

- DeepSeek-V3 在 H800 训练中公开细粒度 FP8、CUDA Core 晋升、定制跨节点 All-to-All 与 DualPipe。[技术报告 §3](https://arxiv.org/html/2412.19437)
- DualPipe 官方仓库将该调度用于 DeepSeek-V3/R1 训练体系。[官方 README](https://github.com/deepseek-ai/DualPipe)
- DeepSeek-V4 报告在后训练 QAT 中使用 MXFP4 专家权重并转换到 FP8 计算，也将 MXFP4 用于 CSA indexer 的 QK 路径。[技术报告 §5.2.1](https://arxiv.org/html/2606.19348)

## 10. 后续技术发展

Blackwell 一类硬件让 MX scale 可进入矩阵乘法的数据路径，与 Hopper 上软件管理分组 scale 的路径形成不同的寄存器、内存流量与同步成本。DeepEP 的 expanded layout 让通信输出直接匹配 grouped expert GEMM 对齐，从而减少中间重排。实际比较可按同样的路由分布分开测量专家有效 FLOPs、padding、IB/NVLink 字节量和关键路径暴露时长，再用 FP32 参考检查误差随 K、scale 跨度、离群值和抵消变化的趋势。[DeepSeek-V3 §3.3.2](https://arxiv.org/html/2412.19437) · [DeepEP README](https://github.com/deepseek-ai/DeepEP) · [NVIDIA PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/)

## 11. 原始论文及源码链接

- DeepSeek-V3 Technical Report，§3.2–3.5、图 4–7、表 2 与附录 B。本地抽取稿位于 research/deepseek/deepseek-v3/paper_extracted.txt。[论文](https://arxiv.org/abs/2412.19437)
- DeepSeek-V3 推理参考代码，act_quant_kernel、weight_dequant_kernel、fp8_gemm_kernel。[官方 inference/kernel.py](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/kernel.py)
- DeepGEMM，专家 GEMM 的布局、对齐与测试。[官方仓库](https://github.com/deepseek-ai/DeepGEMM)
- DeepEP，EPBuffer、dispatch、combine 与事件示例。[官方仓库](https://github.com/deepseek-ai/DeepEP)
- DualPipe，调度实现、阶段接口和空泡表。[官方仓库](https://github.com/deepseek-ai/DualPipe)
- OCP MX Formats Specification v1.0，§5 的元素与 scale 格式。[官方规范](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf/)
- NVIDIA PTX ISA 9.3，§9.7.16 的 warpgroup 异步 MMA。参考本地 NVIDIA 文档快照日期 2026-07-22。[官方 PTX 文档](https://docs.nvidia.com/cuda/parallel-thread-execution/#asynchronous-warpgroup-level-matrix-multiply-accumulate-instructions)
- DeepSeek-V4，§5.2.1 的 MXFP4 QAT。[论文](https://arxiv.org/abs/2606.19348)
