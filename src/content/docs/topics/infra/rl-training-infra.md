---
title: "大语言模型 RL 训练与推理系统：Slime、verl、PD 分离、TITO 网关与异步 Rollout 调度"
description: "从 GPU 放置、轨迹调度、权重发布和动作概率契约，推导大模型 RL 的吞吐、显存、通信与策略滞后。"
---

> **资料检索日期**：`2026-12-03`  
> **溯源范围**：GLM-4.5、GLM-5、DeepSeek-V4.1-Flash 本地技术报告；HybridFlow 与官方框架入口见第 11 节。公式中的系统成本模型为本文推导。

## 1. 技术背景与研究动机

语言模型 RL 的训练输入由策略本身生成。一个 Agent 轨迹需要重复执行「生成动作 → 工具或环境反馈 → 继续生成」，最终由验证器打分。生成侧关心 KV 容量、调度时延和小批 decode 效率，训练侧关心 activation、optimizer state、长序列打包和跨卡通信。即使训练和推理使用同一份逻辑权重，两边也常有不同的并行布局与数值格式。

GLM-4.5 §3.5 在 slime 中同时支持 colocated 同步通路和 disaggregated 异步通路。GLM-5 §3.6、§4.1 把多轮 Agent 生成做成持续运行的服务。verl 的 HybridFlow 从程序结构出发，以集中式数据流控制组合分布式计算与重分片。DeepSeek-V4.1-Flash §5.2 则展示另一种组合，即物理同卡、训练与生成分时、样本跨更新异步完成。资源放置、进样屏障与策略版本是三个独立维度。

## 2. 原有方法存在的问题

- **同步屏障放大长尾。** 固定 batch 或 GRPO group 要等齐时，少数长轨迹、慢测试或工具重试决定推进时间。动态采样能补充有效样本，实际效果取决于何时认定组完成、如何处置迟到样本。
- **混部产生两类争用。** 同卡分时会付出权重布局转换和显存切换成本。单一推理池内，长前缀 prefill 还会抢占已在推进的 decode，增大跨轮延迟，尤其是在同步或通信耦合的数据并行组中。见 GLM-5 §3.6.2。
- **异步产生行为策略漂移。** 轨迹经过队列，且可能跨多次权重切换。即使 checkpoint 版本相同，量化、采样变换、MoE 路由或稀疏注意力候选集合的变化仍可能改变动作概率。重新 tokenize 又会改变动作本身，单靠重要性权重无法修复动作标错的问题。

## 3. 核心思想

| 架构 | GPU 放置与推进方式 | 主要代价 |
| --- | --- | --- |
| Colocated 同步 | rollout 与 learner 共用物理 GPU，按阶段切换，在批次边界训练与发布 | 批次尾部气泡、布局与显存切换 |
| Disaggregated 全异步 | 两个 GPU 池持续运行，完成轨迹入缓冲，训练每隔若干步发布权重 | 额外常驻权重、跨池通信、排队和版本滞后 |
| Colocated 异步 | 共用 GPU 并分时，生成阶段动态补样，训练可抢占并恢复未完成轨迹 | 在途 KV 常驻或换出、跨 checkpoint 状态与路由管理 |

**Slime 的多任务编排。** GLM-5 §4.1.1 将任务侧 rollout 与 reward 封装为注册到 Multi-Task Rollout Orchestrator 的独立服务。中心编排器控制任务采样比例和生成速率，把异构轨迹统一为 message list，集中做后处理与监控。报告称其支持超过 1,000 个并发 rollout，这是在途任务并发，不能换算为 GPU 解码 batch size。Actor 可以在等待环境时释放生成槽位，编排器仍需分别控制环境、推理和 learner 队列压力。GLM-5 披露每隔若干梯度更新推送权重，并在推理权重更新后重置优化器。见 §4.1.1。

**TITO 网关。** GLM-5 §4.1.2 的 Token-in-Token-out Gateway 截获生成调用，记录推理端实际使用的 token ID 和元数据。message list 服务于任务语义，训练消费的是与原始条件前缀、采样动作及其 log-prob 对齐的 token 轨迹。空格归一化、特殊 token 插入、截断和流式拼接都可能让文本往返后产生不同的边界。工具反馈参与构造条件状态，其位置由 action mask 排除在策略损失外。

**DP 路由与 PD 分离。** GLM-5 §4.1.2 描述以 rollout ID 做有状态一致性哈希，让同一会话跨轮优先留在同一个 DP rank，并在哈希空间做轻量再平衡。§5 的部署优化另述 RadixCache 前缀共享。两者可组合：亲和路由提高请求落到持有状态的概率，rank 内 RadixCache 按 token 前缀匹配可复用 KV 块。缓存驱逐、模板改变、负载迁移或权重命名空间变化仍会导致未命中。PD 在 rollout 推理池内部把 prefill 与 decode 拆到专用资源，需要显式交接 KV；跨轮 DP 亲和约束与单次 P→D 的交接分别作用在不同边界。GLM-5 没有披露这两种部署组合时完整的 KV 所有权协议。见 §3.6.2、§4.1.2 及 §5 的 Context Management 段。

## 4. 数学公式与推导

### 同步长尾与异步稳态

令一批包含 $B$ 条轨迹，第 $i$ 条轨迹的完成时长为 $X_i$，设备时分阶段的训练和切换耗时分别为 $T_{\mathrm{T}}$ 和 $T_{\mathrm{S}}$。同步批次的近似时间、样本吞吐和逻辑槽位气泡比例为

$$
\begin{aligned}
X_{\max} &= \max_{1\le i\le B}X_i,\\
T_{\mathrm{sync}} &= X_{\max}+T_{\mathrm{T}}+T_{\mathrm{S}},\\
\lambda_{\mathrm{sync}} &= \frac{B}{\mathbb{E}[T_{\mathrm{sync}}]},\\
\beta_{\mathrm{slot}} &= 1-\frac{\sum_{i=1}^B X_i}{B X_{\max}}\qquad (X_{\max}>0).
\end{aligned}
$$

这个气泡模型假设每条轨迹占一个固定逻辑槽位。工具等待计在轨迹耗时中，连续 batching 可以混填 GPU，因此该比例只衡量屏障损失，GPU idle 需按实际 kernel 时间单独测量。若各 $X_i$ 独立同分布且非负，令 $F$ 为单条轨迹时长的累积分布函数，则批次最大耗时的分布与期望为

$$
\begin{aligned}
\Pr(X_{\max}\le x) &= F(x)^B,\\
\mathbb{E}[X_{\max}] &= \int_0^\infty\bigl(1-F(x)^B\bigr)\,\mathrm dx.
\end{aligned}
$$

例如 $B=64$ 时，单条轨迹有 1% 的概率超过某时限，一批至少一条超时的概率约 47%。同源环境故障和同一提示的多样本可相关，应直接测批次尾分布。全异步下，令 $C$ 为平均在途轨迹数，$T_{\mathrm{R}}$ 为单条轨迹的在途时长（含工具等待），$q$ 为完成轨迹经组装、验证和过滤后的可用比例。训练单步消费 $b$ 条轨迹，耗时 $T_{\mathrm{T}}$，则稳态近似上限为

$$
\lambda_{\mathrm{async}}\le \min\!\left(\frac{qC}{\mathbb{E}[T_{\mathrm{R}}]},\frac{b}{T_{\mathrm{T}}}\right).
$$

第一项使用 Little 定律，比较时须计入固定集群总卡数并重新估计各池速度。GRPO 等组、权重发布暂停与队列反压都可能使吞吐低于此上限。若学习步速率约为 $u$，权重每 $K$ 步发布，最长轨迹从最早动作到被消费的时长为 $A$，且版本对应 learner 步数，则在发布间隔稳定且传输延迟可忽略时，最老 token 的步数滞后约至 $K-1+uA$。$A$ 同时包含生成、凑组和排队。实际系统可用行为版本和消费版本逐 token 核算。

### Direct Double-Sided Importance Sampling

设 $m_t$ 标记有效模型动作，$s_t$ 是采样时实际看到的前缀，$a_t$ 为原样保留的动作，$\ell_t^{\mathrm{R}}$ 为 rollout 记录的行为 log-prob。GLM-5 §4.1.2 式 (3)–(5) 写出的目标可整理为

$$
\begin{aligned}
r_t(\theta) &= \exp\!\left(\log\pi_\theta(a_t\mid s_t)-\ell_t^{\mathrm{R}}\right),\\
f(r;\epsilon_{\mathrm{low}},\epsilon_{\mathrm{high}})
&=\begin{cases}
r, & 1-\epsilon_{\mathrm{low}}<r<1+\epsilon_{\mathrm{high}},\\
0, & \text{其他情况}.
\end{cases}
\end{aligned}
$$

$$
J(\theta)=\mathbb{E}_{t\mid m_t=1}
\left[f(r_t(\theta);\epsilon_{\mathrm{low}},\epsilon_{\mathrm{high}})
\,\widehat A_t\log\pi_\theta(a_t\mid s_t)\right].
$$

式 (5) 使用严格不等式，落在边界也置零。PPO 的 `min(r*A, clamp(r)*A)` 按 advantage 符号决定何侧饱和；这里两侧越界都移除动作梯度。使用保存的行为概率作为分母，省去旧策略重算；分母应与采样实际用到的 temperature、top-p、约束等契约一致，否则只可视为行为代理。按固定状态做单步重要性采样需要行为分布覆盖目标分布；硬掩码即使在此条件下也引入偏差，而且逐 token 比率无法校正轨迹状态访问分布。

若实现目标是加权 score-function 梯度，应把校准权重 stop-gradient。对区间内动作直接微分报告式 (3) 会额外产生来自比率导数的项，变成与 `1 + logp` 成正比的缩放。报告未公开该式的 autograd 细节。第 6 节用 stop-gradient 演示加权梯度语义。另一个独立的过滤条件是当前版本与最早行为版本之差超过阈值时丢弃整条响应。报告还过滤环境崩溃样本，GRPO 组中有效条数超过组大小的一半时用有效样本重复补齐，否则丢组。见 GLM-5 §4.1.2。

## 5. 算法流程（含 SVG 流程图）

![Slime 异步 Agentic RL 的轨迹、版本与 KV 数据流](/llms/diagrams/topics/rl-training-infra.svg)

*图 1。点击图表可放大。[打开 SVG](/llms/diagrams/topics/rl-training-infra.svg)。流程据 GLM-5 §3.6、§4.1 整理。T 为打包前单条轨迹 token 数，B 为训练批大小，L 为上下文长度，d_KV 为每层每 token 的实际缓存宽度。*

1. 编排器按任务配额发起轨迹，各任务服务运行自己的工具与 verifier，经 TITO 网关提交生成请求。网关关联输入 token、输出动作、对应 log-prob 和版本。
2. 推理路由选择 DP rank 或具备对应缓存亲和性的执行路径。PD 路径上 prefill 提供可用 KV，decode 持续推进；新一轮工具结果加入上下文。
3. 完成轨迹进入共享缓冲，完成组装与质量过滤后组成训练批，learner 重算当前策略 log-prob，应用动作、版本和比率掩码。更新在独立周期发布，影响之后采出的 token。
4. GLM-5 §3.6.3 披露 rollout server 周期发送 Heartbeat，编排层检测不健康实例，将其终止并从 router 摘除，重试转向健康实例。论文描述的是服务连续性。轨迹恢复还需要已提交 token 边界、版本和工具状态；若重试包含有副作用的工具调用，需用调用 ID 去重。心跳超时、租约、重试次数及 KV 恢复协议未公开。

## 6. 关键代码实现（区分官方源码、HF 实现与内核伪代码/Triton/CUDA 实现）

**官方系统入口。** slime 的对照入口是官方仓库；GLM-4.5 §3.5 指向 Slime 并说明由 Ray 调度 train 与 rollout 的物理放置，GLM-5 §3.6.1 描述对外 HTTP router/server 和定制 rollout。verl 对照 HybridFlow §3–4：集中控制器描述数据依赖，分布式 worker 执行模型计算，3D-HybridEngine 在训练与生成布局之间重分片以减少重排流量和显存冗余。批次式 PPO/GRPO 入口与持续生产者、队列消费者及参数同步组成的异步工作流应分别核验。官方阅读入口见第 11 节。本地未包含框架源码快照，文中的 GLM 生产组件行为以技术报告为据。

**HF 发布与适配。** HF 的 checkpoint、配置、tokenizer 或 Transformers forward 可核对模型结构与序列化。TITO 轨迹协议、Slime 发布时序和 DeepSeek 分段专家路由由训练/服务系统维护。PyTorch 的 `torch.topk` 是算子入口，其文档明确说明并列元素的索引稳定性无保证。

**参考伪代码。** 这里先抽取动作位置，再在 log 域筛选，避免对越界比率做指数运算。可在全局有效动作数归约后做跨 rank 一致的归一化；代码演示单批、按有效动作数归一，报告未披露训练实现的归一化细节。

```python
# logp、行为 logp 和优势均对齐到同一个采样动作，形状为 [B, T]。
current = logp[action_mask].float()
behavior = rollout_logp[action_mask].float().detach()
advantage = advantages[action_mask].float().detach()
delta = current.detach() - behavior
keep = torch.isfinite(delta) & (delta > log_lower) & (delta < log_upper)
weight = delta[keep].exp()
loss = -(weight * advantage[keep] * current[keep]).sum() / max(current.numel(), 1)
```

其中 `log_lower = log1p(-eps_low)`、`log_upper = log1p(eps_high)`，假设下侧阈值参数严格小于 1。TITO 对齐至少应逐项验证：目标 token 等于推理端采样 ID、logit 预测位置正确左移、掩码与截断后的动作区间一致、权重版本在实际生成边界记录，且失败或重试产生的片段只入队一次。此处是边界契约示例。

## 7. 时间和空间复杂度分析

**权重发布。** 令 P 为发布的逻辑参数数，s_w 为线上每参数字节数，S_q 为量化 scale 等附加字节。每个完整 rollout 逻辑副本的有效载荷约为 W，R 个接收副本的逻辑接收总量约为 RW。跨池实际链路字节随分片布局、组播和节点拓扑改变。设关键链路字节为 V_hot，有效带宽为 BW_eff，消息轮数为 n，启动时延为 α，则未与其他工作重叠的传输估计为

$$
W=P s_w+S_q,\qquad
T_{\mathrm{comm}}\approx n\alpha+\frac{V_{\mathrm{hot}}}{\mathrm{BW}_{\mathrm{eff}}}.
$$

发布关键路径还含 pack、量化、reshard、加载及切版本，串行时相加，可重叠时取流水瓶颈。异步每 K 个 learner step 发布一次，发布对训练单步的平均通信量约为 RW/K（逻辑接收口径）。同卡可消减跨池链路流量，训练 TP/PP/EP 到推理布局的 rank 间流量仍可能显著。GLM-4.5 §3.5 披露 BF16 训练与在线 block-wise FP8 rollout 权重量化；线传格式和同步拓扑需按部署验证。MoE 的激活参数规模主要影响运行时计算，完整权重发布仍取决于需传送的专家权重。

**常驻与峰值显存。** 单 rank 记训练权重、梯度、优化器、激活、工作区合计为 M_T，rollout 权重、KV、工作区合计为 M_R。能释放或换出另一阶段状态时，同卡峰值可近似为两者较大值加共享常驻和切换临时量；若保留在途 KV 或双份权重，应计入同一时刻的峰值。独立池每 rank 分别满足自己的容量约束，集群合计会计入两池完整分片后的常驻副本，热更新双缓冲可额外抬高接收侧峰值。以下模型中，$\mathcal{J}$ 是在途请求集合，$\mathcal{H}$ 是当前 rank 持有的注意力层集合，$L_{j,\ell}$ 为请求 $j$ 在层 $\ell$ 持有的有效缓存长度。$d_{\mathrm{KV},\ell}$ 是该层每个位置的存储总宽度，$s_{\mathrm{KV},\ell}$ 是每元素字节数。传统注意力计入 K 与 V，MLA 按压缩布局和额外位置分量计。

$$
M_{\mathrm{KV}}\approx \sum_{j\in\mathcal{J}}\sum_{\ell\in\mathcal{H}}L_{j,\ell}\,d_{\mathrm{KV},\ell}\,s_{\mathrm{KV},\ell}.
$$

共享块按实物计一次，另计分页、索引和量化元数据。若 decode 端缺少 δ 个 token 的 KV 块，P→D 传输与该段缓存字节成正比。PD 主要收益来自减少干扰与分别扩容，其收益须覆盖 KV 搬运、排队和各池资源闲置。前缀长度 h 已命中、增量长度 d 时，新增投影随 d 扩张；全注意力新增 query 仍对已有上下文做注意力，计算项约随 dh+d² 增长。命中避免前缀重算，不能据此把总注意力成本写成仅与 d 有关。稀疏注意力另计 indexer 搜索。

**轨迹与 replay 数据。** TITO 的动作 ID、log-prob、掩码、段级版本是 O(T) 元数据。若每个 token 在 N_M 层保存 k_M 个 MoE 专家 ID，回放为 O(TN_Mk_M)；若再保存 N_D 层 DSA indexer 的 k_D 个位置，成本为 O(TN_Dk_D)。以 GLM-5 §3.2 报告的 k_D=2048、32 位索引估算，每 token 每 DSA 层 8 KiB，忽略压缩与分片。MoE replay 与 DSA replay 拥有不同的索引语义和字节预算。

## 8. 优势与局限

- **Colocated 同步**适合长尾较轻、生成后能快速凑齐批次的工作负载，能灵活复用整池 GPU，学习批版本边界清楚。固定批越大，最慢样本放大的影响越明显。训练及推理两套布局若重排慢，切换本身也会成为屏障。
- **Disaggregated 全异步**让长轨迹与 learner 更新部分重叠，允许不同并行策略与独立伸缩。容量规划应同时看每卡有效学习 token、组完整率、队列年龄、比率保留率与 KV 命中率。仅提高并发会使短轨迹更早进入训练、长轨迹更陈旧，可能改变任务与长度分布。
- **DP 亲和、PD 与心跳**分别针对重算、干扰、故障。热点会话会增加 rank 内排队，PD 需要高效交接，实例摘除会损失本地缓存亲和；这些开销应计入端到端 P95/P99，而非只看生成引擎每秒输出 token 数。

## 9. 实际使用该技术的代表性模型

| 模型或框架 | 已披露机制 | 资料定位 |
| --- | --- | --- |
| GLM-4.5 | Slime、同步同卡与异步分池、在线 FP8 rollout 权重量化 | GLM-4.5 §3.5 |
| GLM-5 | Slime、Agentic RL 分池全异步、任务编排、TITO、双侧比率掩码、DP 亲和、PD 与 Heartbeat | GLM-5 §3.6、§4.1 |
| DeepSeek-V4.1-Flash | DSpark、同卡分时异步、样本级补发、跨 checkpoint 拼接专家路由、KV 复用 | DeepSeek-V4.1-Flash §2.4.3、§5.2 |
| verl | HybridFlow 风格的单控制器数据流及分布式计算布局，提供独立的框架对照 | HybridFlow §3–4、verl 官方仓库与文档 |

**DeepSeek-V4.1-Flash 的 DSpark。** 报告 §2.4.3 的草稿器有三层 Transformer、128-token 滑窗，并行计算五个草稿位置的基础 logits，再以轻量 Markov head 建模相邻草稿依赖。置信度头预测逐位置条件接受率，前缀存活概率是对应条件概率的连乘；验证深度为 m 时，期望接受的草稿 token 数是前 m 项存活概率之和。调度器结合实测引擎吞吐曲线选验证长度，目标是当前负载下的系统吞吐。有效动作与行为 log-prob 的语义由最终验证后的输出分布决定。预训练后冻结 backbone 单独训练 DSpark，后训练继续随 backbone 演进，但 DSpark 目标的梯度不回传至 backbone。报告将其用于在线服务和 RL、OPD rollout。

**DeepSeek-V4.1-Flash 的 Routing Replay。** §5.2.1 按完成样本补充在途并发。新 prompt 所需组大小的完成样本可来自不同的旧组，达到数量即可发新 prompt；训练所用的 GRPO 分组仍按原始 prompt。数据够用时训练抢占生成。§5.2.3 披露 token 边界中断，保存 KV 与专家路由，在新 checkpoint 下直接恢复并在样本完成时释放。若同一轨迹分三段生成，则训练逐层按原 token 顺序拼接三段专家 ID，训练 forward 使用当时的专家选择；当前权重和历史 KV 的组合仍是异步状态。报告另用按数据集限并发、过滤早返回短样本，以及 staleness 掩码处理长度偏差和陈旧样本，见 §5.2.2。

**DSA 确定性实验的出处。** GLM-5 §3.2 的 DSA indexer 实验发现，训练端默认采用 `torch.topk` 并冻结 indexer，比所对照的非确定性 CUDA/TileLang 实现更稳定。DSA 选取历史 token/KV 位置，MoE replay 记录专家 ID。DeepSeek-V4.1-Flash §5.2 披露的是后者，没有披露采用 GLM-5 的 `torch.topk` 方案。PyTorch 对 ties 不保证稳定，跨引擎复现还依赖 score 精度、掩码、候选布局和并列处理。

## 10. 后续技术发展

GLM-5 的独立 GPU 池和 DeepSeek-V4.1-Flash 的同卡分时说明，异步可以在资源、批次、请求和 token 四个粒度展开。适合比较的实验，是固定卡数和任务混合，分别扫描在途并发、learner 消费批量、版本发布周期和 PD 池比例，在相同完成质量下量化有效 token 吞吐、尾延迟、网络字节与陈旧掩码比例。

三个接口值得持续验证。第一，token 级可恢复轨迹需要定义 KV 与权重版本的兼容策略。第二，缓存亲和与负载均衡需在 rank 负载、缓存驱逐和权重更新之间联合决策。第三，确定性稀疏算子应测边界索引一致率，区分同分数 ties 与前序数值误差；这种一致率能与 MoE replay 命中、TITO 对齐及行为概率校准一起定位训练偏差。

## 11. 原始论文及源码链接

- GLM-4.5 §3.5；本地 `research/glm/papers/glm-4-5.txt`。[论文](https://arxiv.org/abs/2508.06471) · [官方仓库](https://github.com/zai-org/GLM-4.5)
- GLM-5 §3.2、§3.6、§4.1，及 §5 的部署优化；本地 `research/glm/papers/glm-5.txt`。[论文](https://arxiv.org/abs/2602.15763) · [官方仓库](https://github.com/zai-org/GLM-5)
- DeepSeek-V4.1-Flash §2.4.3、§5.2；本地 `research/deepseek/deepseek-v4-1-flash/paper_extracted.txt`。[官方技术报告](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf) · [DSpark 论文](https://arxiv.org/abs/2607.05147)
- 框架与系统设计入口。[Slime 官方仓库](https://github.com/THUDM/slime) · [verl 官方仓库](https://github.com/verl-project/verl) · [verl 文档](https://verl.readthedocs.io/) · [HybridFlow §3–4](https://arxiv.org/abs/2409.19256)
- 前缀缓存、PD 和概率目标对照。[SGLang §4](https://arxiv.org/abs/2312.07104) · [DistServe](https://arxiv.org/abs/2401.09670) · [PPO §3](https://arxiv.org/abs/1707.06347) · [PyTorch topk 文档](https://docs.pytorch.org/docs/stable/generated/torch.topk.html)
