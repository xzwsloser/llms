---
title: "注意力机制演进：MHA → MQA → GQA → MLA → DSA/CSA/MSA"
description: "从 KV 头共享、低秩矩阵吸收到稀疏路由、序列压缩与跨层复用，推导注意力的计算和缓存成本。"
---

> **资料检索日期**：`2026-12-03`  
> **溯源范围**：Transformer、MQA、GQA 原论文，DeepSeek-V2/V3/V3.2/V4/V4.1-Flash 技术报告及 V3 官方推理源码。

## 1. 技术背景与研究动机

因果自注意力让每个查询依据内容访问已有前缀。预填充同时处理许多查询，容易受注意力矩阵乘和访存开销限制。自回归解码每步查询很少，却需要反复访问历史 KV，长上下文下尤其容易受显存带宽限制。演进可以沿三个独立维度追踪：每个位置存多少数值，每次查询访问多少位置，多少层各自保存与扫描这些位置。

术语以技术报告为准。V3.2 使用 DSA（DeepSeek Sparse Attention），V4 交错使用 CSA（Compressed Sparse Attention）与 HCA（Heavily Compressed Attention），V4.1-Flash 报告称其后续方案为 CSA2。标题沿用题目中的 MSA。上述报告中没有对应的 MSA 定义，可核验的演进是 DSA → CSA/HCA → CSA2。

## 2. 原有方法存在的问题

MHA 为每个查询头保存一套独立的 K/V。若每层有 32 个 KV 头，K 和 V 的头宽均为 128，BF16 下每个 token 每层就需 16 KiB，32 层和 32,768 个 token 对应 16 GiB，仅计 KV 张量。FlashAttention 式分块能够消除全局分数矩阵的物化，精确稠密解码仍需要访问前缀。

MQA/GQA 压缩头维，MLA 改良每位置的表示方式，三者均保留全历史访问。DSA 缩短主注意力的访问列表，仍要廉价地扫描候选。CSA/HCA 缩短候选序列，而跨层复用减少重复构建缓存和重复扫描。判断是否提速必须明确瓶颈属于投影、索引、主核还是缓存读写。

## 3. 核心思想

| 方法 | 压缩或复用维度 | 主注意力可见位置 |
| --- | --- | --- |
| MHA | 每个查询头独立 K/V | 因果前缀 |
| MQA | 所有查询头共享一个 KV 头 | 因果前缀 |
| GQA | 每组查询头共享一个 KV 头 | 因果前缀 |
| MLA | 共享低秩潜变量，头特异性由解码矩阵恢复 | 因果前缀 |
| DSA | 对每个查询检索原位置 | Top-K |
| CSA / HCA | 将多 token 汇成一个 KV，另保留局部窗口 | CSA 选 Top-K 块，HCA 读所有已完成压缩块 |
| CSA2 | 主 KV 与 indexer K 跨层共享，Top-K 可重用或重算 | 共享或逐层重选的 Top-K，加层局部窗口 |

## 4. 数学公式与推导

### MHA、MQA 与 GQA

设批大小为 `B`，隐藏宽度为 `d`，查询和缓存长度分别为 `T,L`，查询头数为 `H`，KV 头数为 `G`，且 `G 整除 H`。每个头的 Q、K、V 向量视为列向量，投影分别产生 `[B,T,H,d_k]`、`[B,L,G,d_k]` 和 `[B,L,G,d_v]`。查询头和 KV 头均从零编号，$g(h)$ 表示查询头 $h$ 对应的 KV 头。$M_{bts}$ 是从查询位置 $t$ 到键位置 $s$ 的加性掩码。分数与输出为

$$
\begin{aligned}
g(h)&=\left\lfloor\frac{h}{H/G}\right\rfloor,\\
z_{bhts}&=\frac{q_{bth}^\top k_{bs,g(h)}}{\sqrt{d_k}}+M_{bts},\\
a_{bhts}&=\frac{\exp(z_{bhts})}{\sum_{u=1}^{L}\exp(z_{bhtu})},\\
o_{bth}&=\sum_{s=1}^{L}a_{bhts}v_{bs,g(h)}.
\end{aligned}
$$

掩码将未来位置和跨样本位置设为负无穷。点积由 `d_k` 项组成，假设分量独立且单位方差，点积方差为 `d_k`，缩放控制 softmax 输入尺度。各头输出拼接成 `[B,T,H*d_v]`，再映射到 `[B,T,d]`。MHA、MQA 分别是 `G=H` 和 `G=1` 的边界。GQA 原论文还给出从 MHA 检查点转换的方案，将组内 K/V 权重取均值后继续训练。[Vaswani 等 §3.2](https://arxiv.org/abs/1706.03762)，[Shazeer §2–3](https://arxiv.org/abs/1911.02150)，[Ainslie 等 §2](https://arxiv.org/abs/2305.13245)

### MLA 的双侧吸收

令每位置缓存潜变量 `c_s[r]` 和共享位置键 `k_s^R[d_R]`。列向量记法下，各头的内容键和值分别为 `U_h^Kc_s` 与 `U_h^Vc_s`。两矩阵形状分别是 `[d_C,r]` 和 `[d_v,r]`。展开分数并将线性映射移出沿历史位置的加权和：

$$
\begin{aligned}
(q_{th}^C)^{\top}U_h^K c_s + (q_{th}^R)^\top k_s^R
  &= ((U_h^K)^{\top}q_{th}^C)^{\top}c_s
     + (q_{th}^R)^{\top}k_s^R,\\
\sum_s a_{hts}U_h^Vc_s &= U_h^V\left(\sum_s a_{hts}c_s\right).
\end{aligned}
$$

位置键和位置查询分别在各自位置应用 RoPE。若直接对展开后的内容键旋转，键侧会引入随位置变动的旋转矩阵，无法将统一的内容上投影吸收至查询侧。解耦后仍按原来的 QK 头宽缩放分数，单纯替换缩放为潜变量宽度会改变结果。全层逻辑缓存形状为 `[B,L,r]` 与 `[B,L,d_R]`，张量并行中的复制另计。DeepSeek-V3 的 `H=128,r=512,d_C=128,d_R=64,d_v=128`，BF16 的潜变量缓存是每 token 每层 1,152 字节。以同一头配置物化 K/V，则为 `128(192+128)` 个元素，约为潜变量缓存的 71.1 倍。[DeepSeek-V3 §2.1.1、§4.2](https://arxiv.org/abs/2412.19437)

### DSA 的可学习索引

令索引头数为 `H_I`，索引头宽为 `d_I`。查询、共享索引键、头权重的形状分别为 `[B,T,H_I,d_I]`、`[B,L,d_I]`、`[B,T,H_I]`。对单条样本省略批下标。设 $k_t$ 为 2,048 与可见位置数的较小值，主注意力根据选中键的缩放打分 $z_{hts}$ 重新归一化：

$$
\begin{aligned}
I_{ts}&=\sum_{j=1}^{H_I}w_{tj}^{I}
  \operatorname{ReLU}\!\left((q_{tj}^{I})^\top k_s^I\right),\\
S_t&=\operatorname{TopKIndices}_{k_t}\!\left((I_{ts})_{s\le t}\right),\\
a_{hts}&=\frac{\exp(z_{hts})}{\sum_{u\in S_t}\exp(z_{htu})}
  \quad(s\in S_t).
\end{aligned}
$$

V3.2 §2.1–2.2 先冻结主模型、用稠密主注意力的跨头汇总分布作为索引监督，再切到稀疏训练，KL 在选中集合内归一化，索引器输入从主计算图分离。稀疏训练按查询选择最多 2,048 个因果可见的 KV。离散索引决定候选范围，主注意力依旧用自身的分数决定权重。[DeepSeek-V3.2 §2](https://arxiv.org/abs/2512.02556)

### CSA、HCA 与 CSA2 的序列压缩

以一条序列说明。输入 `[L,d]` 分别投影成值候选与压缩 logits，每个投影输出 `[L,c]`。设 `J_i` 表示第 `i` 个压缩条目的输入集合，对每个通道独立沿位置轴归一化：

$$
\widehat C_{i,a}=\sum_{s\in J_i}
 \frac{\exp(Z_{i,s,a}+P_{i,s,a})}{\sum_{u\in J_i}\exp(Z_{i,u,a}+P_{i,u,a})}C_{i,s,a},
 \qquad \widehat C\in\mathbb{R}^{\lfloor L/m\rfloor\times c}.
$$

V4 CSA 对当前 `m` 个位置和上一组位置使用两套投影，上一组缺失时掩掉该支。窗口跨度最多 `2m`，步长仍为 `m`。索引键另走压缩路径，Top-K 压缩条目与最近 `W` 个未压缩局部条目一起参与 softmax。V4 HCA 使用 `m'=128` 的非重叠分组，扫描全部可见压缩条目。查询仅访问严格早于自身所在块的压缩条目。对从零编号的位置 `t`，压缩条目 `i` 满足 `i < floor(t/m)`。同块历史由滑窗提供。两者均用同一压缩条目充当 K/V，并在主注意力后分组投影。输出组数为 $g$、每组中间宽度为 $d_g$，忽略偏置时，两级投影的权重数为 $Hc\,d_g+gd_gd$，直接投影为 $Hc\,d$。报告 §2.3.3 在主核前对查询头和共享 KV 头做 RMSNorm，旋转最后 64 维。由于值也带有位置旋转，输出头的最后 64 维再按查询位置的相反数旋转，使该部分的贡献与相对位置有关。

对于已经完成位置掩码、暂不计输出映射的主核，V4 的每个查询头对同一个压缩 KV 向量计算点积，并用该向量作值。设查询位置 $t$ 的可见条目为 $S_t$，注意力 sink 的 logit 为 $\beta_h$，它进入分母并对应零值：

$$
o_{th}=\frac{\sum_{s\in S_t}\exp(z_{ths})\,C_s}
{\exp(\beta_h)+\sum_{s\in S_t}\exp(z_{ths})},\qquad
z_{ths}=\frac{q_{th}^{\top}C_s}{\sqrt{c}}.
$$

V4.1-Flash 的 CSA2 去掉压缩组重叠与压缩 logits 的位置嵌入，从主 KV 投影出 indexer K。Full 层生成主 KV、索引键及 Top-K，Reindex 层共享两套键并重算 Top-K，Reuse 层还复用最近一次 Top-K。三种模式均保留层自己的查询与局部 KV。Decoder 首个 Full 层以块内索引最大值评估候选块，后续 Reindex 层只在候选池内评分。（V4 §2.3，V4.1-Flash §2.3，检索日期 2026-12-04）

## 5. 算法流程（含 SVG 流程图）

![长上下文注意力的缓存、索引和主注意力数据流](/llms/diagrams/topics/attention-evolution.svg)

*图 1. 以 CSA 为例展示编排。来源为 DeepSeek-V4 技术报告 §2.3.1，图中形状采用本文约定。*

解码时先更新短窗口和压缩缓冲，再发布新增的完整压缩条目。索引核仅扫描当前查询已有的条目并返回位置 ID。主核按 ID 读取历史压缩向量，并与窗口条目一起归一化。样本边界、压缩条目所属块以及滑窗上下界都应进入掩码。

## 6. 关键代码实现（区分官方源码、HF 实现与内核伪代码/Triton/CUDA 实现）

**官方推理源码。** 本地 `official_model.py` 的 `MLA.forward` 提供 `naive` 与 `absorb` 两条路径。后者在 `kv_cache` 保存归一化潜变量，在 `pe_cache` 保存旋转后的共享位置键，将 `wkv_b` 逐头拆成 K/V 两段。下例保留吸收路径的核心收缩关系，省略缓存写入、量化和最终输出投影。

```python
# q_content: [B, T, H, d_C]，up_k: [H, d_C, r]
q_latent = torch.einsum("bthd,hdr->bthr", q_content, up_k)
scores = torch.einsum("bthr,blr->bthl", q_latent, kv_cache)
scores += torch.einsum("bthp,blp->bthl", q_rope, pe_cache)
prob = (scores * scale + mask).softmax(dim=-1, dtype=torch.float32)
context = torch.einsum("bthl,blr->bthr", prob.to(kv_cache.dtype), kv_cache)
heads = torch.einsum("bthr,hvr->bthv", context, up_v)
```

**Hugging Face 适配。** 本地 `hf_modeling_deepseek.py` 的 `DeepseekV3Attention.forward` 显式构造逐头 K/V，并通过 `past_key_value.update` 更新缓存。部署显存应以实际运行的后端为准。

**稀疏内核伪代码。** 对可见索引键分块，累积评分并在块间归并 Top-K，随后收集主 KV。主核按历史块与局部块更新在线 softmax 的最大值、归一化和加权和，以避免构造全长稠密分数矩阵。若每块最大值由旧值更新为新值，旧归一化项和旧加权和都乘以旧最大值减新最大值的指数。DSA/CSA 的主核接口与缓存布局可参照 FlashMLA 的 sparse 接口。

## 7. 时间和空间复杂度分析

只计核心注意力与索引，忽略批维、投影、选取算法常数和临时工作区。令 `P ≈ H_I d_I`，`A=Hc`，`U = floor(L/m)`。下表给出单查询的量级和整层历史缓存元素数：

| 方法 | 单查询核心计算 | 缓存 |
| --- | --- | --- |
| MHA / MQA / GQA | O(HL(dₖ+dᵥ)) | O(LG(dₖ+dᵥ)) |
| MLA 吸收 | O(HL(2r+dᵣ)) | O(L(r+dᵣ)) |
| DSA | O(LP + K H(2r+dᵣ)) | O(L(r+dᵣ+dᵢ)) |
| CSA | O(UP + (K+W)A) | O(U(c+dᵢ)+Wc) |
| HCA | O((L/m′+W)A) | O((L/m′+W)c) |
| CSA2 Reindex | O(min(U,C)P + (K+W)A)，C 为候选池上限 | 复用 Full 的主 KV 与索引键，额外存本层窗口 |
| CSA2 Reuse | O((K+W)A) | 额外存本层窗口，复用选择结果 |

MLA 减少缓存读流量，潜变量上的点积宽度却可能大于显式头宽。DSA 和 CSA 的全范围索引随可见条目数线性增长，因此长序列预填充对所有查询求和后仍有二次项。HCA 在固定压缩率下同样保留二次项，系数约缩小到原来的 `1/m'`。CSA2 仍为首个 Full 层保留全范围索引，后续固定候选池降低的是重复扫描成本。未融合的 Top-K 若物化分数，还可能临时占用 `[B,T,U]`，比较显存时应单独计入。

## 8. 优势与局限

头共享实现直接，增加 GQA 的组数可以补偿共享造成的表示约束。MLA 把带宽压力换成潜变量计算与更专门的布局，收益依赖融合与量化。稀疏索引把注意力集中在少数位置，遗漏相关条目时主核无法将其补回。压缩进一步降低长上下文缓存，代价是块级聚合会丢失精确位置或罕见细节。滑动窗口为近期信息提供细粒度路径。跨层索引复用限制层间独立选取，Reindex 为这种约束提供可调节的中间方案。

## 9. 实际使用该技术的代表性模型

| 模型或实验 | 配置与出处 |
| --- | --- |
| Transformer Base | 8 个注意力头，Vaswani 等 §3.2.2 |
| GQA 论文 T5 系列转换实验 | 从 MHA 检查点转换并继续训练，Ainslie 等 §2–3 |
| DeepSeek-V3 / V3.2 | V3 使用 MLA。V3.2 在 MLA 基础上引入 DSA，稀疏训练 Top-K 为 2,048 |
| DeepSeek-V4-Flash / Pro | CSA 压缩率 4，Top-K 为 512 / 1,024。HCA 压缩率 128，附加窗口 128，报告 §4.2.1 |
| DeepSeek-V4.1-Flash | CSA2 Encoder 压缩率 2，Decoder 为 1。索引头 32、宽 128，Top-K 512，窗口 128，候选池最多 16,384 个位置，报告 §4.2.1 |

## 10. 后续技术发展

CSA2 将缓存生产层、选择更新层与主注意力层解耦。设计长上下文系统时，可以分别测量候选召回、每步读入字节、索引核时间和每秒生成 token，再选择 KV 共享频率、重索引频率和候选池大小。对于长文档中的精确引用，可以比较同等 KV 预算下增大局部窗口、减小压缩率或提高候选召回的实际效果。

## 11. 原始论文及源码链接

- [Attention Is All You Need，§3.2、§4](https://arxiv.org/abs/1706.03762)
- [Fast Transformer Decoding，§2–3](https://arxiv.org/abs/1911.02150)
- [GQA，§2–3](https://arxiv.org/abs/2305.13245)
- [DeepSeek-V2，§2.1 MLA](https://arxiv.org/abs/2405.04434) · [DeepSeek-V3，§2.1、§4.2](https://arxiv.org/abs/2412.19437) · [V3 官方推理 `inference/model.py`](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/inference/model.py) · [V3 Hugging Face 适配仓库](https://huggingface.co/deepseek-ai/DeepSeek-V3)
- [DeepSeek-V3.2，§2](https://arxiv.org/abs/2512.02556) · [DeepSeek-V4 模型与报告入口](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash) · [DeepSeek-V4.1-Flash 技术报告](https://arxiv.org/abs/2609.19969) · [FlashMLA 官方仓库](https://github.com/deepseek-ai/FlashMLA)
