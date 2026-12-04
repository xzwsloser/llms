---
title: "Mixture-of-Experts 演进：从 GShard/Switch 到 DeepSeekMoE 与 Aux-Loss-Free"
description: "推导稀疏专家路由、负载均衡与通信成本，并对照 DeepSeek-V3 的训练报告和官方推理实现。"
---

> **资料检索日期**：`2026-12-03`  
> **溯源范围**：稀疏门控 MoE、GShard、Switch Transformer、DeepSeekMoE、Aux-Loss-Free 及 DeepSeek-V3 官方报告与推理源码。

## 1. 技术背景与研究动机

稀疏 MoE 将 Transformer 的 FFN 替换为一组专家。路由器对每个 token 只激活少数专家，因此总参数容量主要随专家总数增加，单 token 激活计算主要随激活专家数增加。Shazeer 等在 LSTM 语言模型和机器翻译中展示了可训练的稀疏门控，GShard 将其置入大规模 Transformer 的自动分片框架，Switch 进一步将每个 token 的路由简化为 Top-1。[Shazeer 等 §2–4](https://arxiv.org/abs/1701.06538)，[GShard §3](https://arxiv.org/abs/2006.16668)，[Switch §2](https://arxiv.org/abs/2101.03961)

## 2. 原有方法存在的问题

增宽稠密 FFN 时，每个 token 都支付全部新增乘加。稀疏路由把计算分摊到专家，却引入三个约束。第一，若大量 token 选中同一专家，低负载卡会等待热点卡。第二，静态容量将动态长度装进固定大小缓冲，空间利用率受分配偏差影响，容量用尽还会触发溢出处理。第三，专家散布在不同 GPU，输入分发和输出合并会受链路带宽、跨节点扇出及消息粒度影响。

从建模看，固定粒度的大专家也容易各自重复学习通用模式。以更细粒度专家组成激活组合可以扩张表达空间，但专家槽数、路由表与通信都随之变化。

## 3. 核心思想

| 方法 | 路由 | 负载与容量 | 专家结构 |
| --- | --- | --- | --- |
| Shazeer 2017 | 带噪 logits，筛 Top-K 后 softmax | importance/load 的变异系数损失 | 稀疏激活独立专家 |
| GShard | 全局 softmax、候选 Top-2，入组按容量分配，第二专家可随机派发 | 组内硬容量与辅助损失 | Transformer 中交替插入 MoE FFN |
| Switch | softmax 后 Top-1，保留入选概率作为输出乘数 | 容量因子、负载辅助损失 | 每个 token 至多调用一个专家 |
| DeepSeekMoE 2024 | 选细粒度专家，同时执行共享专家 | 论文另设专家级、设备级均衡项 | 细粒度拆分与共享专家隔离 |
| DeepSeek-V3 | sigmoid 亲和度，偏置参与排序，原亲和度参与加权 | 按负载更新偏置，另有小权重序列级均衡项 | 细粒度路由专家、共享专家、节点限制 |

## 4. 数学公式与推导

### 从 noisy Top-K 到 Switch

有效 token 展平为 `X[T,d]`，令线性路由权重为 `W[d,E]`。Shazeer 2017 的 noisy Top-K 在原始 logits 上加输入相关噪声，再对选中集合归一化：

$$
\begin{aligned}
z &= XW,\\
\widehat z_{ti}
 &= z_{ti}+\epsilon_{ti}\operatorname{softplus}\bigl((XW_{\mathrm{noise}})_{ti}\bigr),\\
S_t &= \operatorname{TopKIndices}_K(\widehat z_t),\\
g_{ti}
 &=\frac{\mathbf{1}[i\in S_t]\exp(\widehat z_{ti})}
 {\sum_{j\in S_t}\exp(\widehat z_{tj})}.
\end{aligned}
$$

噪声为独立标准正态。专家 importance 是各 token 分配给该专家的权重之和，load 是专家接收 token 数的可微概率估计。论文用两者各自跨专家变异系数的平方作惩罚，分别控制贡献与实际工作量。GShard 先全专家 softmax，再对两个候选的权重归一化。Algorithm 1 按组容量执行派发，第 2 路通过抽样决定是否派发，并检查剩余容量，因此候选 Top-2 不保证有两条实际路由。

Switch 对全专家概率 `p[t,i]` 取最大值。容量足够时输出为入选专家变换乘以该概率，溢出位置通过残差路径继续流动。设每组平均为 `T/E` 个 token，容量近似为该平均值乘容量因子后取整。Switch §2 的辅助项采用容量裁剪前的 Top-1 选择比例和平均路由概率：

$$
f_i=\frac1T\sum_t\mathbf1[\arg\max_j p_{tj}=i],\quad
P_i=\frac1T\sum_t p_{ti},\quad
\mathcal{L}_\mathrm{bal}=\alpha E\sum_i f_iP_i.
$$

均匀分配时 `f_i=P_i=1/E`，损失为 `α`。固定离散的 `f` 反传时，对 logit 的导数为下面的形式，其符号由专家负载比例与当前 token 的概率加权平均负载之差决定：

$$
\frac{\partial\mathcal{L}_\mathrm{bal}}{\partial z_{ti}}
=\frac{\alpha E}{T}p_{ti}\left(f_i-\sum_jp_{tj}f_j\right).
$$

### DeepSeekMoE 与基于偏置的控制

若基线拥有 `E` 个专家、每个宽度为 `m`、每 token 激活 `K` 个，将每专家拆为 `a` 个宽 `m/a` 的专家，并激活 `aK` 个，则路由 FFN 总参数和单 token 理想乘加不变，选择空间变为从 `aE` 个专家中选 `aK` 个。共享专家让通用变换有固定通道。固定计算预算下，应把共享专家计入激活宽度并给路由专家预留剩余额度。DeepSeekMoE 2024 §2 以 softmax 亲和度选择路由专家并求加权和，V3 §2.1.2 改用 sigmoid，并对选中分数归一化。V3 的专家子层可以写作：

$$
\begin{aligned}
s_{ti}&=\sigma((XW)_{ti}),&
S_t&=\operatorname{TopKIndices}_K\!\left((s_{ti}+b_i)_{i\in\mathcal{A}_t}\right),\\
g_{ti}&=\rho\,\frac{\mathbf1[i\in S_t]s_{ti}}{\sum_{j\in S_t}s_{tj}},&
y_t&=\sum_{i\in S_t}g_{ti}F_i(x_t)+\sum_{j=1}^{E_s}F_j^\mathrm{shared}(x_t).
\end{aligned}
$$

候选域 `A_t` 受节点或设备组约束，`ρ` 为推理配置中的路由缩放，普通残差在 MoE 子层外相加。偏置更新在一次训练步的计数汇总后执行，专家平均目标为 `KT/E`：

$$
c_i=\sum_t\mathbf1[i\in S_t],\qquad
b_i\leftarrow b_i+\gamma\,\operatorname{sign}\left(\frac{KT}{E}-c_i\right).
$$

欠载提高下一步被选中的机会，过载降低这一机会。使用未加偏置的原始分数决定输出权重，避免控制项直接进入混合系数。更新方向来自负载反馈，控制速度由 `γ` 决定。DeepSeek-V3 §2.1.2 Eq. (17)–(20) 还用小权重序列级损失抑制单序列极端失衡，公式按原始亲和度的 Top-K 构造计数，将 sigmoid 分数在全专家归一化后构造平均概率。这也区分了 Aux-Loss-Free 论文提出的均衡方法和 V3 的完整训练目标。[DeepSeekMoE §2](https://arxiv.org/abs/2401.06066)，[Auxiliary-Loss-Free §2](https://arxiv.org/abs/2408.15664)，[DeepSeek-V3 §2.1.2](https://arxiv.org/abs/2412.19437)

## 5. 算法流程（含 SVG 流程图）

![路由、专家派发、合并和共享分支](/llms/diagrams/topics/moe-and-deepseekmoe.svg)

*图 1. 训练 EP 数据流。来源为 DeepSeek-V3 §2.1.2、§3.2.2，形状按本文约定。*

路由返回 `[T,K]` 专家索引和权重。按照目的端和本地专家将分配项重排成连续段，同时记录原 token 位置和每个专家的段长。Dispatch 将 token 送到专家设备，设备用 grouped GEMM 处理长度各异的批次，Combine 将结果加权归并到原 token 顺序。若多个专家同处一个节点，可以在跨节点后再做节点内转发或聚合。V3 训练使用节点内 NVLink/NVSwitch 与节点间 InfiniBand，64 路 EP 跨 8 节点，节点限制最多为每 token 4 节点。报告 §3.2.2 描述了链路感知的 all-to-all 核与计算通信重叠。

## 6. 关键代码实现（区分官方源码、HF 实现与内核伪代码/Triton/CUDA 实现）

**官方推理源码。** `official_model.py::Gate.forward` 保留 `original_scores`，再加偏置和按组掩码。带偏置分支用每组最高两个修正分数之和打组分，无偏置分支取组内最大值。选出专家后从原分数 gather，sigmoid 分支再做选中归一化和路由缩放。以下示例只表达选取逻辑，输入 `allowed` 已由组筛选生成：

```python
# x: [T, d]，router: [E, d]，allowed: [T, E]
affinity = torch.nn.functional.linear(x, router).float().sigmoid()
choice = (affinity + correction_bias).masked_fill(`allowed, float("-inf"))
indices = choice.topk(k, dim=-1).indices
weights = affinity.gather(-1, indices)
weights = scale * weights / weights.sum(-1, keepdim=True)
```

`MoE.forward` 在已有整批隐藏状态的各进程上，用 `bincount` / `where` 聚合同一专家的 token，各 rank 只执行本地路由专家，再对路由输出做 `all_reduce`，最后加共享专家。报告中的训练 EP dispatch/combine 和这个示例的 collective 布局是两套执行方式。

**Hugging Face 适配。** 本地 `hf_modeling_deepseek.py` 的 `MoEGate.forward` 与 `DeepseekV3MoE.moe_infer` 是权重加载和推理适配。可以通过其排序和聚合逻辑核对专家 ID 与原位置的映射，训练节点拓扑应查技术报告。

**内核伪代码。** 目的端计数后做前缀和得到段偏移，pack 时存储逆映射，通信后按本地专家分段调用 SwiGLU 的 grouped GEMM，最后按逆映射向原 token 累加。固定形状容量实现需在 pack 时处理溢出，可变形状实现需把每专家段长交给 kernel scheduler。收到零 token 的专家可跳过计算。

## 7. 时间和空间复杂度分析

SwiGLU 每专家有两个 `[d,m]` 输入投影和一个 `[m,d]` 输出投影。省略偏置、激活和逐元素门控。总专家参数量、单 token 专家乘加与路由乘加分别为：

$$
P_\mathrm{experts}=3dm(E+E_s),\qquad
\mathrm{MAC}_\mathrm{experts}=3dm(K+E_s),\qquad
\mathrm{MAC}_\mathrm{router}=dE.
$$

以 V3 的 `d=7168,m=2048,E=256,K=8,E_s=1` 为例，每专家权重约 44.0M，单层专家总量约 11.32B，单 token 激活专家乘加约 396.4M，另有约 1.84M 路由乘加。不含注意力和其他层。训练激活和 dispatch 缓冲与实际分配数相关。理想无丢弃每组全局共有 `TK` 个分配，临时 FFN 中间量量级为 `O(TKm)`。张量并行、重算、固定容量余量和专家复制会改变每卡占用。

若每份远端专家分配独立发送且传输精度为每元素 `β` 字节，前向 dispatch 与 combine 合计有效载荷约 `2βd A_remote`，`A_remote` 是远端 token–专家对数量。按节点合并，同一 token 可以只跨节点发送一次，在节点内转发并预合并输出，跨节点载荷便取决于各 token 访问的远端节点数。即使路由数量相同，热点链路、设备负载方差和 all-to-all 启动开销也会改变延迟。训练反向还需要相关梯度通信。

## 8. 优势与局限

细粒度路由增加专家组合，也可能减小局部 GEMM 的平均批量。共享专家承担通用能力，但每 token 都消耗计算。辅助损失可直接通过 softmax 梯度改变概率，权重过大时会压制有意义的专门化。偏置反馈减少这一目标对梯度的直接干预，其稳定性仍依赖统计范围、更新速度与分布漂移。节点约束改善链路利用率，同时缩小每个 token 的候选空间。部署时可同时监控专家负载、每节点实际字节数和尾延迟。

## 9. 实际使用该技术的代表性模型

| 模型 | 公开配置或技术 |
| --- | --- |
| GShard 多语言机器翻译 | 组内 Top-2 gating、自动分片，论文 §3 |
| Switch Transformer | Top-1 路由与容量因子，论文 §2 |
| DeepSeekMoE 16B | 细粒度专家与共享专家隔离，论文 §4 |
| DeepSeek-V3 | 256 个路由专家、1 个共享专家、每 token 激活 8 个路由专家，报告 §4.2 |
| DeepSeek-V4 Flash / Pro | 256 / 384 个路由专家，均激活 6 个，另有 1 个共享专家。最初 3 层使用 Hash 路由，报告 §4.2.1 |

## 10. 后续技术发展

V3 §3.4 给出多副本部署热点专家的做法，并分别设计预填充、解码布局。相比训练时每步的专家计数，在线流量受请求构成和短批次影响，因此副本位置和负载反馈可以使用不同时间尺度。进一步的系统演进可以分别评估目标专家的选择、请求到副本的映射、分段计算与跨节点聚合，避免只用专家平均负载来解释服务尾延迟。

## 11. 原始论文及源码链接

- [Outrageously Large Neural Networks，§2–4](https://arxiv.org/abs/1701.06538) · [GShard，§3 与 Algorithm 1](https://arxiv.org/abs/2006.16668) · [Switch Transformers，§2](https://arxiv.org/abs/2101.03961)
- [DeepSeekMoE，§2、§4](https://arxiv.org/abs/2401.06066) · [Auxiliary-Loss-Free Load Balancing Strategy for Mixture-of-Experts](https://arxiv.org/abs/2408.15664)
- [DeepSeek-V3，§2.1.2、§3.2、§3.4、§4.2](https://arxiv.org/abs/2412.19437) · [V3 官方推理 model.py](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py) · [V3 Hugging Face 适配](https://huggingface.co/deepseek-ai/DeepSeek-V3)
- [DeepSeek-V4 报告入口](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash)
