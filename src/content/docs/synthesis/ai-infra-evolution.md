---
title: "AI Infra 与系统架构演进跨家族综合研究：5D 并行、低精度量化、MoE 通信重叠、异步 RL 引擎与推理分离"
description: "横向对照七大家族的训练拓扑与容错、低精度内核与专家通信、分离式推理与投机解码，以及异步强化学习的数据与一致性协议。"
sidebar: { order: 4 }
---

> **检索日期：2026-12-03。** 这里沿用本地专题对通信发送字节、状态驻留和提交 token 的定义。训练拓扑与内部调度以技术报告为据，独立发布的系统按其官方仓库定位，Hugging Face 配置、模型卡及 Transformers 适配用于核对各自公开的格式与接口。闭源模型或指定版本未披露的实现标为 **未公开**。

[![七大家族 AI Infra 演进全景图](/llms/diagrams/synthesis/infra-evolution.svg)](/llms/diagrams/synthesis/infra-evolution.svg)

*图 1　七大家族公开系统证据与四条工程主线。图下方标注代表性张量及交接状态，点击可放大。来源为下表七篇家族综述、文末四篇 Infra 专题及正文所列报告，检索日期为 2026-12-03。*

## 1. 七大家族横向总览

系统演进的共同方向是缩短关键路径。训练把高频归约限制在高带宽域，并把专家通信放进可重叠的微批窗口。服务把 KV 和查表权重分别按寿命、访问位置与复用率管理。异步 RL 则把慢环境从 GPU 调度周期拆出，再用 token 轨迹、权重版本与回放协议维持更新语义。

| 家族 | 训练和计算的公开锚点 | 服务或后训练的公开锚点 |
| --- | --- | --- |
| GPT | GPT-3 的 V100 集群与模型并行，gpt-oss 专家权重 MXFP4 | gpt-oss 交替 SWA 与全注意力、公开 PyTorch 和 Triton 路径。闭源后续 GPT 的具体并行与部署拓扑未公开。[家族综述](/llms/models/gpt/evolution/) |
| Llama | LLaMA-1 A100 训练，Llama 3.1 405B 4D 并行和自动容错 | Muse Glimmer-30B 在指定端侧配置下使用 DFlash。[家族综述](/llms/models/llama/evolution/) |
| DeepSeek | HAI-LLM、DualPipe、DeepEP，V3 FP8 到 V4 MXFP4 QAT | V4.1-Flash 的 EPD、跨层 KV 复用、DSpark、DSec 和异步重放。[家族综述](/llms/models/deepseek/evolution/) |
| Qwen | Flash-Next 的 QSA 稀疏注意力和 51B Host 查表 | 主机侧异步预取与前层计算重叠。Qwen4-Max 详细训练拓扑未公开。[家族综述](/llms/models/qwen/evolution/) |
| GLM | GLM-5 的 Muon Split、MLA 与 DSA | Slime、TITO、DP 亲和与 PD 分离，另有七家国产芯片适配。[家族综述](/llms/models/glm/evolution/) |
| Kimi | K3 的 KCP、MoonEP、P2P Muon 与 MXFP4/MXFP8 QAT | k1.5 Partial Rollout、K2 权重广播与 K3 EAGLE-3。[家族综述](/llms/models/kimi/evolution/) |
| MiniMax | MiniMax-01 混合注意力序列并行，M3 改用 MSA 块稀疏 | Forge、M2 三层 MTP、M3 七层 MTP、M3.1-Flash DSpark 与低精度 QAT。[家族综述](/llms/models/minimax/evolution/) |

## 2. 训练并行与超大规模容错

| 里程碑 | 切分、关键路径与依据 |
| --- | --- |
| GPT-3 | Microsoft 为 OpenAI 建设的超级计算机配备约 10K V100。GPT-3 报告披露沿深度和宽度采用模型并行，单次训练作业占用卡数未公开。[GPT-3 §2.3](https://arxiv.org/abs/2005.14165) · [Microsoft 集群公告](https://news.microsoft.com/source/features/ai/openai-azure-supercomputer/) |
| LLaMA-1 65B | 使用 2,048 张 A100-80GB。论文给出约 380 token/s/GPU、1.4T token 约 21 天，并披露重计算与模型并行通信尽量重叠。[LLaMA §2.4](https://arxiv.org/abs/2302.13971) |
| Llama 3.1 405B | 最大训练规模 16,384 张 H100，4D 为 TP、CP、PP、DP/FSDP。TP 留在节点内，长上下文阶段提高 CP 度，交错 PP 缩短气泡，FSDP 管理子模块工作权重与持久分片。报告表 4 给出 BF16 训练 **38%–43% MFU**，其中 8K 短序列配置为 43%，16K 短序列为 41%，16K 长序列为 38%。54 天窗口内有 466 次中断，其中 419 次非计划中断，有效训练时间超过 90%。报告确认 MAST 调度、检查点提速和自动化恢复，TorchSnapshot 异步检查点的具体实现沿用本地家族报告的归因。[The Llama 3 Herd of Models §3.3、表 4–5](https://arxiv.org/abs/2407.21783) · [Llama 3 本地报告 §六](/llms/models/llama/llama-3/) |
| DeepSeek-V3 | 2,048 张 H800，HAI-LLM 采用 PP16、跨八节点 EP64、ZeRO-1 DP，TP 度为 1。DualPipe 双向投递微批，并交错前向、反向输入梯度、权重梯度与传输。训练报告中的跨节点通信实现以 20 SM、10 个 channel 做 IB/NVLink 接力，DeepEP 的公开接口随版本、拓扑和请求变化。[DeepSeek-V3 §3.2](https://arxiv.org/html/2412.19437) · [DualPipe](https://github.com/deepseek-ai/DualPipe) · [DeepEP](https://github.com/deepseek-ai/DeepEP) |
| Kimi K3 | PP/VP、EP、DP 与梯度分片配合 CP。KDA 层以 KCP 交换递推摘要，MoonEP 在线规划冗余专家并在反向将梯度归还属主，分布式 Muon 以 P2P 拉取所需参数切片。Cache-based PP 缓存并增量交接 AttnRes 块摘要，统一激活管理还可跨 PP rank 转移热身激活。[Kimi K3 §5.1.2、§5.2](https://arxiv.org/html/2607.24653v2) · [MoonEP](https://github.com/MoonshotAI/MoonEP) |
| MiniMax-01 | Lightning Attention 分支用 LASP+ 聚合局部状态，Softmax GQA 分支用 Varlen Ring Attention 交换 KV。LASP-2 是独立方法论文，给出状态聚合与混合注意力序列并行的进一步设计。[MiniMax-01 §3.1](https://arxiv.org/html/2501.08313) · [LASP-2 §3.2–3.5](https://arxiv.org/html/2502.07563) |

**5D 是布局坐标。** DP 切样本，TP 切算子宽度，PP 切层，CP 切同一序列的上下文，EP 切专家。TP 域内的 SP 用来分摊复制激活，ZeRO/FSDP 则定义 DP 域内参数、梯度和优化器状态的归属及物化时机。ZeRO-1/2/3 分别累计切分优化器状态、梯度和参数。只有各维为独立网格轴时，卡数才等于各度数的乘积。MoE 专家域可复用数据域的物理 rank，应分别核算稠密参数、专家参数及其各自的副本组。MFU 衡量模型口径 FLOP/s 相对硬件峰值的比例，有效训练时间衡量跨故障的作业可用时间，两者统计窗口不同。[并行与 ZeRO 专题](/llms/topics/infra/parallelism-and-zero/) · [ZeRO §5–6](https://arxiv.org/abs/1910.02054)

**长上下文的通信由层语义决定。** 对可写成仿射递推的序列片，令入口状态为 $S_i$，片摘要为 $(A_i,U_i)$，其中 $U_i$ 是零初态贡献。两个相邻片可按序合并，再做前缀扫描。

$$
S_{i+1}=A_i S_i+U_i,qquad
(A_j,U_j)\circ(A_i,U_i)=(A_j A_i,A_j U_i+U_j).
$$

KCP 交换的是 KDA 的转换和贡献，LASP-2 线性分支可利用其衰减结构聚合状态。对 LASP-2，若单片状态为 $[B,h,d_k,d_v]$，元素宽 $q$ 字节，则 $U=qBhd_kd_v$ 字节。$c$ 路环形 AllGather 前、反向各一次且同宽时，每卡共发送 $2(c-1)U$ 字节。Softmax 分支交换 KV token 时，载荷仍随序列长度增加。[Kimi K3 §5.1.2](https://arxiv.org/html/2607.24653v2) · [LASP-2 §3.2–3.5](https://arxiv.org/html/2502.07563)

**专家通信要同时控制目的地扇出与最大负载。** DeepSeek-V3 将一个 token 的路由限制到至多四个节点，IB 送到目标节点后经 NVLink 扇出。MoonEP 在等长本地输入、每 rank $T$ 个 token、每 token $k$ 条分派的设定下，把每 rank 目标定为 $Tk$ 条，并给出每卡至多 $E/e$ 个冗余槽位的可行性上界，其中 $E$ 为专家数、$e$ 为 EP 度。评估两者应分别记录最忙链路的字节数和最慢 rank 的专家负载。对独立计算与通信窗口，理想重叠耗时取 $T_{\mathrm{window}}=\max(T_{\mathrm{compute}},T_{\mathrm{comm}})$，这里的计算吞吐须按让出 SM 后计量。网络反压、跨微批依赖和最后一批 combine 都可能暴露等待。[DeepSeek-V3 §2.1.2、§3.2](https://arxiv.org/html/2412.19437) · [Kimi K3 §5.2.1 与 MoonEP 附录](https://arxiv.org/html/2607.24653v2)

## 3. 计算内核、低精度与存算分层

| 内核 | 处理的主要瓶颈 |
| --- | --- |
| FlashAttention-1 | 分块在线 Softmax，保留每行最大值、归一化分母和输出累加，避免写出完整分数矩阵。稠密注意力的算术量仍为 $\Theta(L^2d)$。[FA-1 §3、Algorithm 1](https://arxiv.org/abs/2205.14135) |
| FlashAttention-2 | 以 Q 行块提升 CTA 并行度，warp 划分减少共享内存归约，降低非矩阵运算比例。[FA-2 §3](https://arxiv.org/abs/2307.08691) |
| FlashAttention-3 | Hopper 的 TMA 搬运配合异步 WGMMA，生产者与消费者分工并交错 GEMM 和 Softmax，FP8 路径结合分块定标与非相干处理。[FA-3 §3–4](https://arxiv.org/html/2407.08608) |
| FlashAttention-4 | B200 上以 TMEM 和异步 MMA 重排流水，用软件指数与条件重缩放缓解 Softmax 瓶颈，反向结合 2-CTA MMA。公开实现见 `flash_attn/cute`。[FA-4 §2–4](https://arxiv.org/html/2603.05451v1) · [官方 CuTe DSL 实现](https://github.com/Dao-AILab/flash-attention/tree/main/flash_attn/cute) |

**Grouped GEMM 与细粒度 FP8。** 路由后专家 $j$ 收到 $M_j$ 行，输入为 $[M_j,K]$，输出为 $[M_j,N]$。Grouped GEMM 将多个不等长的小矩阵乘装进共享 launch 与 tile 调度，减少启动开销并使小专家有机会一起填满计算资源。DeepSeek-V3 §3.3.2 的激活按 $1\times128$ 定标，权重按 $128\times128$ 定标。对激活矩阵 $[M,K]$ 与权重 $[N,K]$，尺度形状分别为 $[M,\lceil K/128\rceil]$、$[\lceil N/128\rceil,\lceil K/128\rceil]$。每个归约 tile 的部分和先乘对应的两个尺度再累加，可将不同幅值的区间分开处理。路由倾斜仍会造成 padding、tile 空耗和尾部等待。[DeepSeek-V3 §3.3](https://arxiv.org/html/2412.19437) · [DeepGEMM 官方仓库](https://github.com/deepseek-ai/DeepGEMM) · [MoE 低精度专题](/llms/topics/infra/moe-fp8-and-comm-overlap/)

| 低精度路径 | 作用范围与训练阶段 |
| --- | --- |
| DeepSeek-V4 | 后训练 QAT 对专家权重先量化为 MXFP4，再转换到 FP8 进行训练专家计算，CSA indexer 的 QK 路径也使用 MXFP4。报告所述无损对应已量化权重的 FP4→FP8，取决于 E4M3 与目标尺度可否精确表示重标定的值。[DeepSeek-V4 §5.2.1](https://arxiv.org/html/2606.19348) |
| Kimi K3 | SFT 与 RL 的路由专家采用 MXFP4 权重、MXFP8 激活 QAT，rollout 与训练共享量化格式。[Kimi K3 后训练与系统章节](https://arxiv.org/html/2607.24653v2) |
| gpt-oss | 在专家权重以 MXFP4 量化的条件下做后训练，并以发布格式评测。QAT 的起始步、梯度估计和尺度更新策略未公开。官方 Triton 路径 `triton/moe.py::quantize_mx4` 可核对打包，PyTorch 参考加载路径可上转权重。[gpt-oss Model Card §2.1、表 1](https://arxiv.org/abs/2508.10925) · [官方源码](https://github.com/openai/gpt-oss) |
| MiniMax-M3 系列 | 家族资料将 QAT 定位到 **M3.1-Flash**，披露格式为 **NVFP4 / MXFP8**。M3 的七层 MTP 是另一个版本特征，M3 基座的 MXFP4 QAT 配方未公开。[M3 与 M3.1-Flash 报告及配置索引](/llms/models/minimax/minimax-m3/) |

OCP MXFP4 用 32 个 E2M1 值共享一个 E8M0 scale，忽略对齐与额外元数据时为 $4+8/32=4.25$ bit/元素。容量应分别计算发布包、运行时权重及 scale、激活、KV 与工作区。PTQ 在既有权重上拟合或应用量化规则，QAT 在优化阶段纳入量化算术或其模拟，gpt-oss 所披露的量化条件下后训练也应按其公开细节表述。[OCP MX v1.0 §5](https://www.opencompute.org/documents/ocp-microscaling-formats-mx-v1-0-spec-final-pdf/) · [gpt-oss 源码与模型卡对照](/llms/models/gpt/gpt-oss/)

**Host 查表移动的是稀疏访问容量。** DeepSeek-V4.1-Flash 在 L1/L14 配置约 196B 参数的 Engram 表，Qwen3.8-Flash-Next 在 `ple_layer_ids=[2]` 放置约 51B 的 Bigram/Trigram 哈希嵌入。由 token 前缀确定 ID 后可提前向 Host 发起 gather，Qwen 用前两层计算覆盖异步预取。若本轮去重后请求 $n$ 个宽 $d_e$、元素占 $q_e$ 字节的行，载荷约 $nd_eq_e$ 字节，另计索引、随机读及搬运启动。总体收益取决于预取窗口、Host 内存与链路竞争以及长尾未命中。[DeepSeek-V4.1-Flash §2.4 与官方报告](/llms/models/deepseek/deepseek-v4-1-flash/) · [Qwen3.8-Flash-Next §2.3、表 8–9](https://arxiv.org/abs/2608.30320)

## 4. 推理分离、KV 生命周期与投机解码

**从页内碎片到集群交接。** PagedAttention 以页表将逻辑 token 映射到物理 KV 块。长度 $L$ 的独占序列分配 $P_b\lceil L/P_b\rceil$ 个槽位，其中 $P_b$ 是每页 token 数，空槽集中在尾页。共享前缀可引用相同页，写共享尾页按需复制。Continuous Batching 在每轮补位，Chunked Prefill 限制单轮长请求的干扰。PD 将 prefill 与 decode 分池，前者侧重批量计算，后者常受权重与历史 KV 读取限制。若交接的增量状态为 $D_e$ 字节、有效带宽为 $\beta$、启动耗时为 $\alpha$，裸交接成本约为 $\alpha+D_e/\beta$。端到端需合计两侧排队、可隐藏传输和缓存命中，并按 TTFT、TPOT、ITL 分位数及满足 SLO 的 goodput 比较。[PagedAttention §4](https://arxiv.org/abs/2309.06180) · [Sarathi-Serve §4](https://arxiv.org/abs/2403.02310) · [DistServe §3–4](https://arxiv.org/abs/2401.09670)

**DeepSeek-V4.1-Flash 的 EPD。** 服务拆分为 Encoder、Prefill、Decode 三池，模型侧的 CED 与 CSA2 使全局主 KV 和稀疏索引可跨层复用。报告的 **11 个 Decode kernel** 对应 CSA2 的 **Reuse 层**，这些层复用 Main KV 与 Top-512 索引。按报告口径，全局运行时 KV 为 **890 B/token**，局部 SWA 另计。短寿 Encoder SWA KV 放入约占每机 Host DRAM **10%** 的池，SSD 持久缓存保留全局 FP4 KV。SWA 缺失时以最后 **128 token** 做近似 Bounded Replay，后训练同步模拟近似。此处回放重建的是局部 KV；RL 中的 Routing Replay 则重用已记录的专家选择。[DeepSeek-V4.1-Flash §2.3–2.4、§3.2、§5.2](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf)

**GLM-5 的 DP-Aware RadixCache。** Rollout 以 ID 做一致性哈希并可再平衡，提高跨轮访问落在持有历史状态的 DP rank 的概率。RadixCache 按 token 前缀在实例内匹配缓存。DP 亲和解决会话落点，PD 交接解决单次请求的 P→D 状态转移。报告另披露 Ascend、摩尔线程、海光、寒武纪、昆仑芯、沐曦与燧原七家适配。Ascend 示例的 W8A8 Attention/MLP、W4A8 专家与融合内核属于该平台部署配置。[GLM-5 §3.6.2、§4.1.2、§5](https://arxiv.org/abs/2602.15763) · [GLM-5 本地资料索引](/llms/models/glm/glm-5/)

| 草稿路径 | 草稿与验证机制 | 披露口径 |
| --- | --- | --- |
| 外部小模型 | 小模型自回归提案，目标模型批量验证，拒绝时按修正分布补样。 | 另计草稿的权重、KV 和调度。分布保持由验证及补样实现决定。[Speculative Decoding，Algorithm 1](https://proceedings.mlr.press/v202/leviathan23a.html) |
| 原生 MTP | 训练中预测连续后继 token，部署时可复用模型侧预测模块做草稿。 | DeepSeek-V3 用单层 MTP，GLM-5 将共享参数的模块展开三步。MiniMax-M2 从一层复制扩至三层，M3 为七层 MTP，M3.1-Flash 演进至 DSpark。模块数、草稿步数与吞吐倍率分别计量。[DeepSeek-V3 §2.2](https://arxiv.org/html/2412.19437) · [GLM-5 §2.1、表 2](https://arxiv.org/abs/2602.15763) · [MiniMax-M2 §2.3](https://arxiv.org/abs/2605.26494) · [MiniMax-M3 版本对照](/llms/models/minimax/minimax-m3/) |
| EAGLE-3 | Kimi K3 将预训练的一层 MTP 微调为融合多层 AttnRes 特征的草稿头，并做七步展开训练。 | 多层特征和训练时展开用于提升多步候选质量，线上收益随验证树、接受率和批量变化。[Kimi K3 后训练章节](https://arxiv.org/html/2607.24653v2) · [EAGLE-3 §3](https://arxiv.org/abs/2503.01840) |
| DFlash 块扩散 | 草稿器在单步并行提案一块位置，再交目标模型验证。 | Muse Glimmer-30B 的五层草稿器使用 16-token 块。模型卡所列 RTX 5090、4-bit K-Quant 配置下，从 **74.9 到 233.4 tok/s，约 3.1×**。[DFlash](https://arxiv.org/abs/2602.06036) · [Muse Glimmer-30B 模型卡](https://huggingface.co/meta-models/Muse-Glimmer-30B) |

令 $\gamma$ 为每轮草稿数，$p_i$ 为前 $i-1$ 个草稿均通过时第 $i$ 个草稿通过的条件概率。对线性草稿、无 EOS 截断且验证轮总会再提交一个目标 token 的情形，期望提交数及相对逐 token 的耗时加速近似为

$$
G_\gamma=1+\sum_{i=1}^{\gamma}\prod_{j=1}^i p_j,qquad
S_{\mathrm{lat}}\approx\frac{G_\gamma T_1}{\gamma T_d+T_v(\gamma)+T_o}.
$$

$T_1$ 是基线单 token 耗时，$T_d$ 是单步草稿耗时，$T_v(\gamma),T_o$ 分别为整轮验证和其他开销。块式草稿应用整轮实测草稿耗时替代 $\gamma T_d$。树形候选须依验证拓扑统计实际提交数。多数候选拒绝、验证扩大 KV 访问或排队增长时，单请求收益与并发 goodput 可出现不同走势。[注意力与推理内核专题](/llms/topics/infra/attention-and-inference-kernels/)

## 5. 异步强化学习与训推一致性

| 系统 | 异步边界与关键状态 |
| --- | --- |
| Kimi k1.5 / K2 | Partial Rollout 跨迭代保留未完成长轨迹并继续采样，减少整批等待。K2 的 `checkpoint-engine` 将 1T 模型权重逐张量流水广播，再在目标侧按布局切片，报告热更新 **小于 30 秒**，该数值衡量权重更新路径。[Kimi k1.5，Partial Rollouts](https://arxiv.org/abs/2501.12599) · [Kimi K2 §3.3.2](https://arxiv.org/abs/2507.20534) · [checkpoint-engine](https://github.com/MoonshotAI/checkpoint-engine) |
| GLM-5 Slime | 训练与 rollout 分池，TITO Gateway 保存推理实际使用的 token ID、动作及行为 log-prob，避免文本往返造成边界漂移。DP 亲和降低跨轮重算，rollout 推理池内部可以 PD 分离。工具返回作为条件上下文，用 action mask 排除其策略梯度。[GLM-5 §3.6、§4.1](https://arxiv.org/abs/2602.15763) · [slime 官方仓库](https://github.com/THUDM/slime) |
| MiniMax Forge | Gateway 与 Data Pool 解耦训练、采样和 Agent 脚手架。Windowed FIFO 缓解从秒到小时的完成时长差异，Prefix Tree Merging 把同任务树的共同前缀合并计算，合流处累计分支梯度并保留各分支目标和掩码。[MiniMax-M2 §6](https://arxiv.org/abs/2605.26494) |
| DeepSeek DSec / V4.1-Flash | DSec 承载可扩展环境沙盒。V4 报告以 WAL 支持可恢复 rollout；V4.1 同卡分时、以完成样本补发在途并发，按 token 边界抢占并保存 KV 与专家路由，在新 checkpoint 下续采。训练根据原始 prompt 分组，将各段路由按层和 token 顺序拼接。[DeepSeek-V4 §5.2](https://arxiv.org/html/2606.19348) · [V4.1-Flash §5.1–5.2](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf) |

**数值纠正从行为策略记账开始。** 对实际生成的动作 $a_t$ 和状态 $s_t$，令 $\mu_t$ 表示采用实际权重、采样设置和状态的行为策略，$\pi_\theta$ 为更新端策略。按 token 计算的比率为

$$
r_t(\theta)=\exp\!\bigl(\log\pi_\theta(a_t\mid s_t)-\log\mu_t(a_t\mid s_t)\bigr).
$$

TITO 固定动作 ID、预测位置和生成边界的 log-prob。GLM-5 以双侧比率掩码处理偏差过大的动作，另在 DSA 实验中采用训练端 `torch.topk` 并冻结 indexer 以改善稳定性。并列索引的稳定性仍取决于实现。DeepSeek 的批量不变性算子与低精度对齐缩小相同权重下的数值差异，MoE Routing Replay 使训练沿用实际分派。DSA 的历史位置索引与 MoE 的专家 ID 是两份不同的回放状态。V4.1 跨 checkpoint 续用历史 KV 时仍存在状态陈旧，报告以 staleness 掩码及长度偏差控制处理异步样本。评估应联合观察有效动作 token/s、策略滞后、掩码比例与任务完成质量。[GLM-5 §3.2、§3.6](https://arxiv.org/abs/2602.15763) · [DeepSeek-V4 §5.2](https://arxiv.org/html/2606.19348) · [V4.1-Flash §5.2](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf) · [RL Infra 专题](/llms/topics/infra/rl-training-infra/)

## 6. 跨家族比较的测量边界

- **训练**记录并行组、线上精度、模型 FLOPs 口径、峰值显存、最慢 rank 和故障窗口。MFU、作业有效时间与 GPU·h 分别衡量算力利用、可用性与资源消耗。[并行与 ZeRO](/llms/topics/infra/parallelism-and-zero/)
- **计算与通信**按权重、激活、梯度、索引和 KV 分开核算字节，重叠收益以暴露等待为准。MXFP4、NVFP4 和 V3 的 FP8 tile 各有不同定标及算术路径。[MoE 低精度与通信重叠](/llms/topics/infra/moe-fp8-and-comm-overlap/)
- **服务**固定硬件、精度、输入输出长度与并发，记录缓存状态、TTFT、TPOT、ITL 与 SLO goodput。投机使用每轮实际提交 token 及验证总成本，SWA 的每序列上限与全局 KV 的每 token 增量分别报告。[注意力与推理内核](/llms/topics/infra/attention-and-inference-kernels/)
- **异步 RL**把权重发布耗时、环境尾延迟、轨迹陈旧度及训练端有效 token 分开计数。吞吐对比应使用同一任务混合、质量阈值与 token 轨迹口径。[异步 RL 与训推一致性](/llms/topics/infra/rl-training-infra/)
