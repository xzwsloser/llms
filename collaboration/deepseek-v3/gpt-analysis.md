# DeepSeek-V3 技术分析

**资料核对日期为 2026-12-03。** 本文依据工作区指定的五份文件。论文为 *DeepSeek-V3 Technical Report*，arXiv:2412.19437v2，2025-02-18。下文将论文描述的训练与生产部署、官方推理参考实现、Hugging Face 模型适配分别标明。FLOPs 和 KV Cache 数字是按配置推导的理论值，TPS 和 GPU 小时是论文报告值。 [论文版本与摘要](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/paper_extracted.txt:107)

## 1. 从 `input_ids` 到 logits 的完整计算流

完整 V3 配置为 61 层、隐藏维度 7168、128 个注意力头、词表大小 129280。第 1–3 层使用中间维度 18432 的稠密 FFN，第 4–61 层使用 MoE。以下使用 `config.json` 的完整模型维度。`official_model.py::ModelArgs` 在 L55–86 中声明的是较小的示例默认值，复现这些 Shape 时需要代入完整模型参数。 [config.json L14–36、L57–66](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/config.json:14) · [ModelArgs](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/official_model.py:55) · [论文 §4.2 L767–779](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/paper_extracted.txt:767)

设 \(B\) 为 batch size，\(L\) 为本次调用输入的 token 数，\(T=\texttt{start\_pos}+L\) 为可用 KV 长度，\(P=\texttt{world\_size}\)，本地头数 \(H_p=128/P\)。内部 Shape 按单 rank 表示。

| 阶段 | Shape 与操作 | 官方推理实现 |
|---|---|---|
| 输入与词嵌入 | `tokens [B,L] → [B,L,7168]`。分布式时，各 rank 对本地词表查表，将非本地 token 的结果置零，再 `all_reduce`。 | [`Transformer.forward` L784–786](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/official_model.py:784) · [`ParallelEmbedding.forward` L120–128](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/official_model.py:120) |
| 位置编码与掩码 | 当前 RoPE 频率切片为 `[L,32]` 个复数，对应 64 维实数。首次 prefill 的因果掩码为 `[L,L]`，单 token decode 时 `mask=None`。 | [`precompute_freqs_cis` L366–375](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/official_model.py:366) · [`Transformer.forward` L786–789](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/official_model.py:786) |
| MLA 的 Q 路径 | `[B,L,7168] → [B,L,1536] → [B,L,H_p,192]`。在 1536 维压缩表示上先做 RMSNorm，再展开到各头，切成 `q_nope [B,L,H_p,128]` 和 `q_pe [B,L,H_p,64]`。后者施加 RoPE。 | [`MLA.__init__` L412–437](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/official_model.py:412) · [`MLA.forward` L459–467](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/official_model.py:459) |
| MLA 的 KV 路径与输出 | `[B,L,7168] → [B,L,576]`，拆成 512 维 KV latent 和跨头共享的 64 维位置 key。两条注意力路径均产生 `[B,L,H_p,T]` 分数和 `[B,L,H_p,128]` 头输出。展平到 `[B,L,128H_p]`，经 `wo` 及其 rank 间求和回到 `[B,L,7168]`。 | [`MLA.forward` L468–497](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/official_model.py:468) · [`RowParallelLinear.forward` L252–267](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/official_model.py:252) |
| `Block` 的 FFN 与残差 | 两个 pre-norm 残差子层依次执行 `x + MLA(RMSNorm(x))` 和 `x + FFN(RMSNorm(x))`。稠密 FFN 的两个上投影各产生 `[B,L,18432/P]`，经 SiLU 门控乘积和下投影返回 `[B,L,7168]`。MoE 将输入展平为 `[BL,7168]`，每 token 选 8 个路由专家，各专家 `7168 → 2048 → 7168`，加上共享专家，再恢复 `[B,L,7168]`。 | [`Block.__init__` L714–718](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/official_model.py:714) · [`Block.forward` L733–735](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/official_model.py:733) · [`MLP` L517–532](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/official_model.py:517) · [`Expert` L618–633、`MoE.forward` L679–693](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/official_model.py:679) |
| 最终归一化与 LM head | 61 层输出 `[B,L,7168]`。**L792 的 `h = self.norm(h)[:, -1]` 在归一化后只保留本次输入的末位，得到 `[B,7168]`**。各 rank 投影为 `[B,129280/P]`，`all_gather` 后沿词表维拼成 `[B,129280]`。 | [`Transformer.__init__` L763–770](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/official_model.py:763) · [`Transformer.forward` L772–798](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/official_model.py:772) |

`Transformer.forward` 受 `@torch.inference_mode()` 修饰。末位切片只省去其余位置的词表投影，prefill 仍需处理完整提示词并写入各层缓存。训练主目标需要为序列中每个有效位置监督下一 token。HF 的 `DeepseekV3ForCausalLM.forward` 在 L1613–1628 先生成 `[B,L,129280]`，再令 `logits[..., :-1, :]` 对齐 `labels[..., 1:]`，对有效标签计算交叉熵。这个 forward 可用于核对标签移位语义。完整 V3 的 HF `MoEGate.forward` 在 L437–438 对 `noaux_tc` 有 `assert not self.training`，所以该适配的标签分支只是全序列预测的代码佐证。官方参考实现还有一个调用边界，`start_pos>0` 且 `L>1` 时，当前 `[L,L]` 掩码没有覆盖 `[L,T]` 的历史 KV 轴，增量多 token 分块 prefill 需要相应修改掩码。 [官方 `Transformer.forward` L772–798](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/official_model.py:772) · [官方 `MLA.forward` L479–490](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/official_model.py:479) · [HF `DeepseekV3ForCausalLM.forward` L1613–1628](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/hf_modeling_deepseek.py:1613) · [HF `MoEGate.forward` L437–438](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/hf_modeling_deepseek.py:437)

## 2. MLA 与矩阵吸收

### 2.1 两条路径具体算了什么

用列向量记号。记 \(c_j=\operatorname{RMSNorm}(W^{DKV}x_j)\in\mathbb R^{512}\)，\(k_j^R\in\mathbb R^{64}\) 为旋转后的共享位置 key。每个头 \(h\) 的 \(W_h^{UK},W_h^{UV}\in\mathbb R^{128\times512}\) 是 `wkv_b.weight` 中对应的两个切片。论文 §2.1.1 式 (1)–(11) 给出投影和注意力，额外的 latent RMSNorm 见 §4.2，并落实在源码 L464、L473、L484。 [论文 §2.1.1 L288–361](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/paper_extracted.txt:288) · [论文 §4.2 L769–778](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/paper_extracted.txt:769) · [`MLA.forward` L459–496](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/official_model.py:459)

| | `naive` | `absorb` |
|---|---|---|
| 写入 KV Cache | L473–478 对当前 token 显式计算 `k_nope` 和 `v`，把共享 `k_pe` 扩到每头并拼接。缓存 `K [B,T,H_p,192]`、`V [B,T,H_p,128]`。 | L481–485 取出 `wkv_b` 的逐头权重，若权重量化则先反量化。只缓存归一化 latent `[B,T,512]` 和位置 key `[B,T,64]`。 |
| 算分数 | L479 用拼接后的 192 维 Q 和 K 做一次点积。 | L483 将 `q_nope` 变为 `[B,L,H_p,512]`。L486–487 分别计算 512 维内容项和 64 维位置项，再相加。 |
| 聚合 Value | L492 以注意力权重聚合已展开的 V。 | L494 先聚合共享 latent，得到 `[B,L,H_p,512]`。L495 再用 \(W_h^{UV}\) 投影回 `[B,L,H_p,128]`。 |
| 共用步骤 | L488–490 加因果掩码，对历史轴用 FP32 softmax，再转回输入 dtype。L496 调用 `wo`。 | 同左。 |

[官方 `MLA.__init__` L434–444](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/official_model.py:434) · [官方 `MLA.forward` L471–496](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/official_model.py:471)

**Key 吸收。** 对查询位置 \(i\)、缓存位置 \(j\) 和头 \(h\)，用结合律将上投影从每个历史 key 移到当前 query：

\[
\begin{aligned}
(q^C_{i,h})^\top k^C_{j,h}+(q^R_{i,h})^\top k^R_j
&=(q^C_{i,h})^\top W_h^{UK} c_j +(q^R_{i,h})^\top k^R_j\\
&=\big((W_h^{UK})^\top q^C_{i,h}\big)^\top c_j +(q^R_{i,h})^\top k^R_j.
\end{aligned}
\]

因此 `q_nope` 的新坐标为 \((W_h^{UK})^\top q^C_{i,h}\in\mathbb R^{512}\)。分离的位置项照常计算，两项相加后才乘相同的 `softmax_scale`、加掩码并做一次 softmax。基础缩放量仍为 \(1/\sqrt{192}\)，启用长上下文分支时再乘 `mscale²`。两种形式在实数运算下等价，低精度执行时的舍入顺序与量化路径可造成数值差异。 [官方 `MLA.__init__` L430–437](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/official_model.py:430) · [官方 `MLA.forward` L481–490](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/official_model.py:481) · [论文 §2.1.1 式 (2)–(4)、(8)–(10)](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/paper_extracted.txt:288)

**Value 延后与输出投影合并。** 固定已经计算好的注意力权重 \(a_{ijh}\)，将 \(W^O\) 按头横向切为 \(W^O_h\in\mathbb R^{7168\times128}\)：

\[
u_i
=\sum_h W^O_h\left(\sum_j a_{ijh} W_h^{UV}c_j\right)
=\sum_h W^O_h W_h^{UV}\left(\sum_j a_{ijh}c_j\right)
=\sum_h \widetilde W^O_h\left(\sum_j a_{ijh}c_j\right),\qquad
\widetilde W^O_h=W^O_hW_h^{UV}\in\mathbb R^{7168\times512}.
\]

L494–496 实际采用中间的分解形式，先聚合，再执行 \(W_h^{UV}\)，最后统一调用 `wo`。在这组维度下，显式预乘得到的稠密投影每 token 每层需约 **939.52M FLOPs**，而分开做 \(W^{UV}\) 和 `wo` 约 **251.66M FLOPs**。这个结合律主要解释为何可以延后 V 上投影，也给出了可选合并形式。 [官方 `MLA.forward` L491–496](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/official_model.py:491) · [论文 §2.1.1 式 (5)、(10)–(11)](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/paper_extracted.txt:313)

### 2.2 FLOPs 和显存的取舍

以下以乘加计 2 FLOPs、全 128 头计算，排除两条路径共用的 Q 投影、KV 下投影、RoPE、归一化、softmax、数据搬运与反量化。表中的配对项按源码显式计算的 \(BLT\) 个查询–历史位置配对计数，首次 prefill 的被掩码位置仍在稠密 einsum 中计算。 [官方 `MLA.forward` L459–496](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/official_model.py:459)

| 每层计算项 | `naive` | `absorb` |
|---|---:|---:|
| QK 分数 | \(49{,}152\,BLT\) | \(147{,}456\,BLT\) |
| 加权聚合 | \(32{,}768\,BLT\) | \(131{,}072\,BLT\) |
| 本次 token 的 Key/Value 相关投影 | \(33{,}554{,}432\,BL\)，展开 K 和 V | \(33{,}554{,}432\,BL\)，吸收 Q、回投影 V |
| `wo` | \(234{,}881{,}024\,BL\) | \(234{,}881{,}024\,BL\) |

参考实现的注意力配对计算从 \(81{,}920\,BLT\) 增到 \(278{,}528\,BLT\)，是 **3.4 倍**。例如 \(B=L=1,\ T=131072\) 时，上表四项合计约 **11.01 对 36.78 GFLOPs/层**。显存差距更大。以下采用 BF16、\(B=1\)、128K 等于 131072 token，只统计 61 个主模型层的持久 KV 数据。

| 路径 | 每 token 每层缓存元素 | 每 token 每层 | 128K 每层 | 128K 全 61 层 |
|---|---:|---:|---:|---:|
| 官方 `naive` / HF eager | \(128(192+128)=40{,}960\) | 80 KiB | 10 GiB | 610 GiB |
| 官方 `absorb` | \(512+64=576\) | 1.125 KiB | 144 MiB | 8.58 GiB |
| 此 HF `FlashAttention2` 路径，按填充后的 V 缓存 | \(128(192+192)=49{,}152\) | 96 KiB | 12 GiB | 732 GiB |

`absorb` 相对 `naive` 将单份完整缓存压缩约 **71.11 倍**，节省约 **98.59%**。这些是单份、逻辑缓存的容量。官方 `naive` 按头分片，每 rank 缓存 \(40{,}960/P\) 个元素，而 `absorb` 在每 rank 保存同一份 576 维 latent 和位置 key，因此 \(P\) 个 rank 的物理缓存合计需计入该复制。参考实现还依照 `max_batch_size × max_seq_len` 预分配缓冲区，两条路径都显式构造注意力分数。长上下文 decode 能否加速取决于缓存读流量、内存带宽、算力和内核实现，不能直接由 FLOPs 或容量比例推出。 [官方 KV Cache 分配 L439–444](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/official_model.py:439) · [HF `DeepseekV3Attention.forward` L775–839](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/hf_modeling_deepseek.py:775) · [HF `DeepseekV3FlashAttention2.forward` L937–948](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/hf_modeling_deepseek.py:937)

**HF 适配保留了 MLA 的低秩投影结构，但没有做矩阵吸收。** `DeepseekV3Attention.forward` 在 L775–788 先用 `kv_b_proj(kv_a_layernorm(compressed_kv))` 显式展开逐头 `k_nope` 和 `value_states`，在 L802–813 将共享位置 key 写入各头，向 `past_key_value.update` 交付 `[B,H,L,192]` 的 K 和 `[B,H,L,128]` 的 V。之后是标准 QK 和 AV 两次矩阵乘。`DeepseekV3FlashAttention2.forward` 同样先展开，并在 L941–948 把 V 补到 192 维再更新缓存，L997–1003 才将注意力输出裁回 128 维。 [HF eager L775–851](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/hf_modeling_deepseek.py:775) · [HF FlashAttention2 L910–948](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/hf_modeling_deepseek.py:910) · [HF FlashAttention2 L988–1003](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/hf_modeling_deepseek.py:988)

## 3. DeepSeekMoE 与 Auxiliary-Loss-Free 负载均衡

### 3.1 从亲和度到最终专家权重

对 token 表示 \(u_t\)，路由器先得到 256 个独立 sigmoid 亲和度 \(s_{t,e}=\sigma(u_t^\top e_e)\)。**校正 bias 加在 sigmoid 之后，只进入选路分数 \(a_{t,e}=s_{t,e}+b_e\)**。8 组各 32 个专家，每组以本组最大的两个 \(a_{t,e}\) 之和打分。先保留得分最高的 4 组，再从剩余 128 个候选中全局选 8 个。每组两个分数只用于组排名，最终 8 个专家可不均匀地分布在 4 组内。论文 §2.1.2、§4.2 的训练拓扑把专家放在 8 个节点上，每 token 最多发往 4 个节点。源码的分组索引本身只编码逻辑组。 [论文 §2.1.2 式 (12)–(16)、Node-Limited Routing](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/paper_extracted.txt:362) · [论文 §4.2 L774–792](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/paper_extracted.txt:774) · [config.json L23–30、L57–61](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/config.json:23)

对选中集合 \(S_t\)，再取回**原始** \(s_{t,e}\)，做 top-k 归一化并乘 `routed_scaling_factor=2.5`：

\[
w_{t,e}=2.5\,\frac{s_{t,e}}{\sum_{j\in S_t}s_{t,j}},\qquad
\operatorname{MoE}(u_t)=
\operatorname{SharedExpert}(u_t)+
\sum_{e\in S_t}w_{t,e}\operatorname{Expert}_e(u_t).
\]

按理想算术，归一化时八个路由权重之和为 1，缩放后为 2.5。共享专家始终执行，另由 `Block.forward` 在 MoE 外加残差。bias 会通过改变入选集合间接改变输出。对给定集合，权重公式只依赖原始亲和度。 [官方 `Gate.forward` L576–598](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/official_model.py:576) · [官方 `MoE.forward` L679–693](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/official_model.py:679) · [官方 `Block.forward` L733–735](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/official_model.py:733)

| 实现 | 精确对应关系 |
|---|---|
| 官方 `Gate.__init__` / `Gate.forward` | L558–564 读取 `n_expert_groups`、`n_limited_groups` 等参数，`dim == 7168` 时创建 `bias`。L576–594 保存 `original_scores`，使用校正分数选组和选专家。L595–598 对 sigmoid 分支直接归一化并乘 `route_scale`，返回 `(weights, indices)`。 |
| HF `MoEGate.__init__` / `MoEGate.forward` | L397–414 读取 `n_group=8`、`topk_group=4`、`top_k=8`、`norm_topk_prob=true`，为 `noaux_tc` 定义 `e_score_correction_bias`。L426–461 用 FP32 路由点积、分组及 `gather`。L468–473 以 `sum+1e-20` 归一化，乘 `routed_scaling_factor`，返回 `(topk_idx, topk_weight)`。 |
| 专家 dispatch 与 combine | 官方 `MoE.forward` L679–693 在本 rank 根据专家索引取 token，对局部 routed 输出 `all_reduce`，再加 shared。HF `DeepseekV3MoE.forward` L522–532 调用 `moe_infer`，后者按专家排序。在 `ep_size>1` 时，L542–573、L589–597 用 All-to-All 发送与回传，L599–608 还原顺序并做加权求和。当前 `config.json` L14 设 `ep_size=1`。 |

[官方 `Gate` L549–598](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/official_model.py:549) · [HF `MoEGate` L393–473](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/hf_modeling_deepseek.py:393) · [HF `DeepseekV3MoE.forward` / `moe_infer` L522–608](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/hf_modeling_deepseek.py:522)

### 3.2 批级 bias 更新与序列级辅助损失

- **批级主机制。** 每个训练 step 统计整批专家负载，过载专家的 \(b_e\) 减 \(\gamma\)，欠载专家的 \(b_e\) 加 \(\gamma\)。前 **14.3T** token 使用 \(\gamma=0.001\)，最后 **500B** 使用 \(\gamma=0.0\)。最后阶段停止这条更新规则，已有 bias 仍可参与选路。两份推理文件只展示 bias 的前向用法，步末更新由论文 §2.1.2、§4.2 描述。 [论文 §2.1.2 L396–412](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/paper_extracted.txt:396) · [论文 §4.2 L789–793](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/paper_extracted.txt:789)
- **序列级补充项。** 按式 (17)–(20)，对长度 \(T_s\) 的单条序列，\(\mathcal L_{\rm Bal}=\alpha\sum_e f_e P_e\)，其中 \(f_e=\frac{256}{8T_s}\sum_t \mathbf1[e\in\operatorname{TopK}_8(s_t)]\)，\(P_e=\frac1{T_s}\sum_t s_{t,e}/\sum_j s_{t,j}\)。论文的 \(f_e\) 写成对原始亲和度的 top-k 计数，\(P_e\) 的归一化覆盖全部 256 个专家。实际选路则带校正 bias 和分组约束。设 \(\alpha=0.0001\) 用于抑制单序列的极端失衡。 [论文 §2.1.2 L413–438，式 (17)–(20)](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/paper_extracted.txt:413) · [论文 §4.2 L791–792](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/paper_extracted.txt:791)
- **为什么平衡粒度重要。** §4.5.3 的 1B MoE 验证损失分别是 **2.258 / 2.253 / 2.253**，依次对应 sequence-wise 辅助损失、auxiliary-loss-free、batch-wise 辅助损失。3B 实验对应 **2.085 / 2.080 / 2.080**。在这些消融条件下，batch-wise 辅助损失也达到相同验证损失。16B 模型的专家分布分析进一步显示，较宽松的批级约束允许单条序列偏向本领域专家，同时在整批聚合后保持平衡。 [论文 §4.5.3 L1278–1297、Figure 9](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/paper_extracted.txt:1278)

## 4. MTP 的结构、因果链与投机采样

DeepSeek-V3 的额外预测深度为 \(D_{\rm MTP}=1\)。位置 \(i\) 的主模型状态 \(h_i^0\) 用于预测 \(t_{i+1}\)。训练额外模块时，将 \(h_i^0\) 与真实 \(t_{i+1}\) 的 embedding 各自 RMSNorm 后拼接，沿最后一维用 \(M_1\in\mathbb R^{7168\times14336}\) 投影回 7168，再经过一个因果 Transformer block 和共享输出头，预测 \(t_{i+2}\)。一般深度 \(k\) 使用前一深度状态 \(h_i^{k-1}\) 和 \(t_{i+k}\) 的 embedding 来预测 \(t_{i+k+1}\)。所以每深入一级，就显式补入前一级已覆盖的 token。训练时用真实 token，投机解码时补入本轮候选 token 后生成额外提议。 [论文 §2.2 L447–481，Figure 3、式 (21)–(23)](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/paper_extracted.txt:447) · [论文 §4.2 L774–778](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/paper_extracted.txt:774)

按论文长度 \(T\) 的记法，第 \(k\) 层分支的状态为 `[B,T−k,7168]`，拼接中间张量为 `[B,T−k,14336]`，共享头输出 `[B,T−k,129280]`。式 (24) 对目标位置 \(2+k\) 到 \(T+1\) 求 NLL，写法使用 \(1/T\) 作分母。式 (25) 把各深度损失平均，再加权到主目标：

\[
\mathcal L_{\rm MTP}=\frac{\lambda}{D_{\rm MTP}}
\sum_{k=1}^{D_{\rm MTP}}\mathcal L_{\rm MTP}^{k}.
\]

前 **10T** token 使用 \(\lambda=0.3\)，后 **4.8T** 使用 \(\lambda=0.1\)。模块与主模型共享的是 embedding 和输出头各自的权重，主模型的 embedding 与 LM head 之间仍按 `tie_word_embeddings=false` 配置。DualPipe 将最浅层和最深层安排在同一个 PP rank，使这两处的共享参数及梯度可以物理共用。 [论文 §2.2 L457–496，式 (21)–(25)](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/paper_extracted.txt:457) · [论文 §4.2 L793](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/paper_extracted.txt:793) · [论文 §3.2.3 L582–585](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/paper_extracted.txt:582) · [config.json L33、L59](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/config.json:33)

推理可以单用主模型，也可以将 MTP 作为 draft 分支，由主模型校验额外 token。论文 §5.4.3 报告，不同生成主题下**额外第二 token 的接受率为 85%–90%，解码吞吐为 1.8× TPS**。接受率衡量提议质量，TPS 还包含额外分支、校验与调度成本。这两份模型源码的主 forward 均未接入 MTP 模块与投机校验循环，数字来自报告中的评估。 [论文 §2.2 L494–496](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/paper_extracted.txt:494) · [论文 §5.4.3 L1776–1781](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/paper_extracted.txt:1776) · [官方 `Transformer.forward` L784–798](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/official_model.py:784) · [HF `DeepseekV3ForCausalLM.forward` L1600–1628](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/hf_modeling_deepseek.py:1600)

## 5. 预训练、精度策略和后训练

### 5.1 数据、学习率和上下文扩展

基础预训练消耗 **14.8T token**，最大序列长度为 **4K**。语料提高了数学和代码占比并扩展多语言覆盖。FIM 以 **0.1** 的比例在文档预打包阶段应用 PSM，将样本排成 `<|fim_begin|>前缀<|fim_hole|>后缀<|fim_end|>中间内容<|eos_token|>`，让因果模型在看到前后文后预测缺失片段。基础预训练使用文档 packing，未引入跨样本的注意力屏蔽。 [论文 §4.1 L749–766](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/paper_extracted.txt:749) · [论文 §4.2 L780–788](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/paper_extracted.txt:780)

| 项目 | 调度 |
|---|---|
| Optimizer | AdamW，\(\beta_1=0.9,\ \beta_2=0.95\)，weight decay 0.1，梯度裁剪范数 1.0 |
| LR warmup 与平台 | 前 2000 step 线性升到 \(2.2\times10^{-4}\)，保持至消耗 10T token |
| LR 余弦衰减 | 接下来 4.3T token 余弦衰减至 \(2.2\times10^{-5}\) |
| 最后 500B token | 先以 \(2.2\times10^{-5}\) 训练 333B，再以 \(7.3\times10^{-6}\) 训练 167B |
| Batch size | 前 469B token 中由 3072 逐步升至 15360，之后保持 15360 |
| YaRN 扩展 | 基础 4K 后追加两个各 1000 step 的阶段。32K 阶段 batch size 1920，128K 阶段 batch size 480，两段 LR 均为 \(7.3\times10^{-6}\) |

[论文 §4.2 L780–793](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/paper_extracted.txt:780) · [论文 §4.3 L797–806](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/paper_extracted.txt:797)

两段扩展共用 \(s=40,\alpha=1,\beta=32,\sqrt t=1+0.1\ln 40\)。论文 §4.3 用 decoupled shared key \(k^R\) 描述 YaRN 的施加范围。推理代码将修改后的频率用于 **64 维位置分支的 Q 和 K**，同时把 `mscale²` 乘到总分数缩放上。官方 `precompute_freqs_cis` L366–374 按频段混合原频率和 \(1/40\) 频率。HF `DeepseekV3YarnRotaryEmbedding._set_cos_sin_cache` L285–327 做同类插值，当前配置中 `mscale=mscale_all_dim=1.0`，cos/sin 缓存里的振幅比为 1，全维分数缩放由 `DeepseekV3Attention.__init__` L689–695 处理。`max_position_embeddings=163840` 是配置值，报告实际描述的训练阶段和 NIAH 评估范围为 128K。 [论文 §4.3 L799–806](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/paper_extracted.txt:799) · [官方 `precompute_freqs_cis` L366–375](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/official_model.py:366) · [官方 `MLA` L434–437、L465–470](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/official_model.py:434) · [HF YaRN L285–327](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/hf_modeling_deepseek.py:285) · [config.json L20–21、L47–55](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/config.json:47)

### 5.2 FP8 训练方案与 `official_kernel.py`

**训练报告。** 主要 Linear 的 Fprop、Dgrad、Wgrad 使用 FP8 GEMM，输入采用 E4M3，输出可为 BF16 或 FP32。Embedding、输出头、MoE gate、归一化和注意力保留较高精度。激活以 **每 token × 128 通道** 为一块，权重以 **128 输出通道 × 128 输入通道** 为一块，在线计算块内绝对值最大值并定标。论文在 H800 上观察到 Tensor Core 内部 FP8 累加约保留 14 位，于是沿 GEMM 的 \(K\) 轴每 **128 个元素，即 4 条 WGMMA**，将部分和提升到 CUDA Core 的 FP32 寄存器，乘对应的激活与权重 scale 后做完整 FP32 累加。论文以两个并行 warpgroup 解释如何重叠 MMA 和提升操作。 [论文 §3.3.1 L597–615](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/paper_extracted.txt:597) · [论文 §3.3.2 L616–652、Figure 7](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/paper_extracted.txt:616)

**推理 kernel 的数据流。** 对 \(A[M,K]\)、以 `[N,K]` 存放的 \(W\)，激活 scale 为 `[M,K/128]`，权重 scale 为 `[\lceil N/128\rceil,\lceil K/128\rceil]`。`act_quant` 要求输入最后一维整除块尺寸。

- `act_quant_kernel` L23–35 计算 \(s=\max(\max|x|,10^{-4})/448\)，再把 `x/s` 转成 `act_quant` L53 指定的 `torch.float8_e4m3fn`。若 `scale_fmt=="ue8m0"`，L29–31 将 \(s\) **向上**取整为 \(2^{\lceil\log_2 s\rceil}\)。L54 的 scale 缓冲仍是 FP32。 [官方 `act_quant_kernel` / `act_quant` L23–57](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/official_kernel.py:23)
- `weight_dequant_kernel` L76–86 让每个二维权重块使用一个 scale，`weight_dequant` L104–110 将结果写入默认 dtype。`fp8_gemm_configs` L113–116 将 `BLOCK_SIZE_K` 固定为 128。`fp8_gemm_kernel` L145–172 每次读取一个 \(K\)-tile，执行 `accumulator += tl.dot(a,b) * a_s[:,None] * b_s[None,:]`，外层累加器声明为 `tl.float32`。这是论文分块定标与 FP32 外层累加思路在 Triton 层的对应形式。仅凭该 Python 源文件可以核对 128 的间隔和外层累加语义，具体指令排布与训练内核的 warpgroup 重叠仍以论文为据。 [官方 `weight_dequant_kernel` / `weight_dequant` L76–110](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/official_kernel.py:76) · [官方 `fp8_gemm_configs` / `fp8_gemm_kernel` L113–172](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/official_kernel.py:113)
- `official_model.py::linear` L153–163 根据权重元素宽度及 `gemm_impl` 分流。默认 `gemm_impl="bf16"`，遇到单字节权重先解量化，再执行 `F.linear`。选择 FP8 GEMM 路径时才会对激活动态量化。`Linear.forward` L205 传递 `self.scale_fmt`，而并行线性层在 L233、L262 直接调用 `linear`，没有显式传该参数。因此，可选的 `ue8m0` 定标也要按具体调用路径判断。 [官方 `gemm_impl` L13–17](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/official_model.py:13) · [官方 `linear` L153–163、`Linear.forward` L195–205](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/official_model.py:153) · [官方并行 Linear L223–233、L252–267](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/official_model.py:223)

**E5M6 和幂次 scale 的具体用途。** §3.3.3 将定制 E5M6 专用于缓存 attention 之后 Linear 的输入，这份激活也供 attention 反传使用。反传要把量化 tile 从 \(1\times128\) 转为 \(128\times1\)，因此用 2 的整数幂 scale，以减少重排和重新定标引入的量化误差。MoE 上投影前的激活、以及下投影前相应的激活梯度，也用带幂次 scale 的 FP8 做 dispatch。前后向 combine 保持 BF16。AdamW 一、二阶矩为 BF16，master weights 和用于 batch 累积的梯度为 FP32。公开 `act_quant` 的输出 dtype 固定为 E4M3FN，其可选 `ue8m0` 是 scale 规则，训练所述的 E5M6 缓存格式没有在此推理文件中实现。 [论文 §3.3.3 L653–668](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/paper_extracted.txt:653) · [官方 `act_quant` L23–57](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/official_kernel.py:23)

### 5.3 1.5M SFT、R1 蒸馏和 GRPO

**SFT。** 最终指令数据约 **1.5M 条**。对数学、竞赛代码、逻辑等推理任务，内部 DeepSeek-R1 提供长推理样本。团队先训练分领域专家，在专家 SFT 中混入 `<问题, 原始回答>` 和 `<系统提示, 问题, R1 回答>`，再做 RL，让专家在高温采样中融合两类回答模式。随后由专家生成候选，经**拒绝采样**筛出最终 V3 SFT 数据。开放写作、角色扮演和简单问答等非推理数据主要由 DeepSeek-V2.5 生成并由人工核验。V3-Base 用这些数据训练 2 epoch，LR 从 \(5\times10^{-6}\) 余弦降到 \(10^{-6}\)。SFT 的 packed 样本间有隔离掩码。§5.4.1 Table 9 在 V2.5 上消融验证了 R1 蒸馏数据的收益及输出变长的代价，这里披露的是通过生成样本传递推理行为的流程。 [论文 §5.1 L1299–1318](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/paper_extracted.txt:1299) · [论文 §5.4.1 L1735–1765、Table 9](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/paper_extracted.txt:1735)

**RL。** §5.2.1 采用规则奖励和模型奖励覆盖不同任务。可确定验证的数学答案和代码测试使用规则。自由形式、有参考答案的任务由奖励模型判断匹配程度，创作等无确定答案的任务由奖励模型结合问题和回答评估。奖励模型自 V3 SFT checkpoint 训练，偏好数据还包含生成该奖励的推理过程。论文披露了按任务选择奖励的设计。 [论文 §5.2.1 L1320–1332](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/paper_extracted.txt:1320)

对同一 prompt \(q\)，GRPO 从旧策略采样 \(G\) 条回答 \(o_i\)，用组内奖励标准化构造 \(A_i=(r_i-\operatorname{mean}(r))/\operatorname{std}(r)\)，因此省去独立 critic。令 \(\rho_i=\pi_\theta(o_i|q)/\pi_{\theta_{\rm old}}(o_i|q)\)，论文式 (26) 最大化组均值上的裁剪代理目标 \(\min(\rho_i A_i,\operatorname{clip}(\rho_i,1-\epsilon,1+\epsilon)A_i)\)，并减去相对 reference policy 的 \(\beta D_{\rm KL}\)。式 (27) 将该采样项写为 \(z_i-\log z_i-1\)，其中 \(z_i=\pi_{\rm ref}(o_i|q)/\pi_\theta(o_i|q)\)。这是报告的回答级记法。 [论文 §5.2.2 L1333–1353，式 (26)–(28)](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/paper_extracted.txt:1333)

## 6. AI Infra、训练成本和生产部署

### 6.1 DualPipe 与 Table 2

训练使用 **2048 张 H800**，每节点 8 卡，节点内 NVLink/NVSwitch、节点间 InfiniBand。训练框架为 HAI-LLM，配置为 **PP16、跨 8 节点的 EP64、ZeRO-1 DP**。MoE 跨节点使原始计算与通信时间约为 1:1。DualPipe 一方面让 micro-batch 从流水线两端同时进入，另一方面把每个 chunk 拆成 Attention、All-to-All Dispatch、MLP、All-to-All Combine，另有 PP 通信。反向再把 Attention 和 MLP 拆成输入梯度与权重梯度，利用权重梯度对相邻流水阶段依赖较弱的性质调整执行时机。相向的 forward/backward chunk 重新排列后，可将一方的通信与另一方的计算重叠。论文 Figure 4 描述配对 chunk 的重叠，Figure 5 给出 8 个 PP rank、双向 20 个 micro-batch 的调度示例。 [论文 §3.1–3.2.1 L497–536、Figures 4–5](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/paper_extracted.txt:497)

| Table 2 方法 | 空泡时间 | 参数副本 | 峰值激活存量 |
|---|---|---:|---:|
| 1F1B | \((p-1)(F+B)\) | \(1\times\) | \(p\) |
| ZB1P | \((p-1)(F+B-2W)\) | \(1\times\) | \(p\) |
| DualPipe | \((p/2-1)(\operatorname{F\&B}+B-3W)\) | \(2\times\) | \(p+1\) |

这里 \(p\) 为 PP stages，\(F\) 为前向 chunk 时间，\(B\) 为完整反向 chunk 时间，\(W\) 为权重梯度 chunk 时间，\(\operatorname{F\&B}\) 为一对已互相重叠的前反向 chunk 时间。以 PP16 代入，空泡公式的外部因子为 15、15、7，实际比例还取决于括号内各段时间。激活口径从 16 增到 17，约多 **6.25%**，参数副本从一份增至两份。DualPipe 要求 stage 数和 micro-batch 数均可被 2 整除。训练还通过反传重算 RMSNorm 与 MLA 上投影、将 EMA 放入 CPU、同 rank 共享 MTP 参数来降低显存占用。 [论文 §3.2.1 L531–555、Table 2](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/paper_extracted.txt:531) · [论文 §3.2.3 L573–585](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/paper_extracted.txt:573)

### 6.2 跨节点 All-to-All 与 20 SM

论文给出的链路带宽是 NVLink **160 GB/s**、IB **50 GB/s**，约 3.2 倍。Dispatch 每 token 最多发往 4 个目标节点，先经 IB 到达目标节点内同索引 GPU，再经 NVLink 转发给实际承载专家的卡。这样可减少同一 token 在 IB 上因同节点多目标专家造成的重复传输，并流水重叠 IB 与 NVLink。作者估算在此带宽比例下，平均每节点可转发约 3.2 个专家、四个节点合计约 13 个，V3 实际选 8 个 routed experts。 [论文 §3.2.2 L556–566](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/paper_extracted.txt:556)

实现将 **20 个 SM 分为 10 条通信 channel**，并用 warp specialization 为各任务动态配 warp。Dispatch 的三类任务是 IB 发送、IB→NVLink 转发、NVLink 接收。Combine 反向经过 NVLink 发送、NVLink→IB 转发并累加、IB 接收并累加。通信流与计算流重叠，自定义 PTX 和通信 chunk size 调优用于减少 L2 占用及对计算 SM 的干扰。这里的 20 SM 是报告中该通信内核在特定拓扑下充分利用两类链路的结果。 [论文 §3.2.2 L566–572](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/paper_extracted.txt:566)

### 6.3 2.788M H800 GPU 小时

| 阶段 | H800 GPU 小时 | 占比 |
|---|---:|---:|
| 基础预训练 | 2,664,000 | 95.55% |
| 上下文扩展 | 119,000 | 4.27% |
| 后训练 | 5,000 | 0.18% |
| 合计 | **2,788,000** | **100%** |

按报告假设的每 GPU 小时 2 美元，合计为 **557.6 万美元**。这包括该模型正式训练的三个阶段，论文明确将前期架构、算法和数据研究及消融实验划在这一统计口径之外。 [论文 §1 L209–232、Table 1](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/paper_extracted.txt:209)

### 6.4 Prefill EP32 与 Decode EP320

| | Prefill | Decode |
|---|---|---|
| 最小部署单元 | 4 节点、32 卡 | 40 节点、320 卡 |
| Attention | TP4 + SP + DP8 | TP4 + SP + DP80 |
| MoE | **EP32**。每卡 8 个原始专家，另放 1 个冗余专家，共 32 个冗余专家。浅层稠密 MLP 使用 TP1。 | **EP320**。每卡仅放 1 个专家，256 卡容纳原始 routed experts，64 卡用于共享与冗余专家。每 token 计算 8 个动态路由专家，加 1 个始终启用的共享专家。 |
| 通信 | 跨节点先走 IB，再在目标节点内用 NVLink 转发。定期依据线上负载选冗余专家，并在节点内调整放置。 | 用 IB 直接点到点 dispatch / combine，并用 IBGDA 降低通信延迟。冗余专家按线上负载周期调整。 |
| 调度与瓶颈 | 用两个负载相近的 micro-batch，让一个的 Attention/MoE 与另一个的 dispatch/combine 重叠，较大专家 batch 提高 GEMM 效率。 | 单专家 batch 通常在 256 token 以内，MoE 更受访存限制。报告将双 micro-batch 描述为探索中的方案，让一个 batch 的 Attention 与另一个的 dispatch+MoE+combine 重叠。 |

Prefill 的 EP32 让每个专家有足够大的计算 batch。Decode 的 EP320 把每卡要读取的 MoE 权重限制在一个专家，并借助共享与热专家副本分摊热点。论文分别给出了生产放置策略与仍在探索的动态冗余、decode 双批重叠方案。 [论文 §3.4.1 L669–688](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/paper_extracted.txt:669) · [论文 §3.4.2 L689–705](/home/xzw/projects/llms_arch/research/deepseek/deepseek-v3/paper_extracted.txt:689)