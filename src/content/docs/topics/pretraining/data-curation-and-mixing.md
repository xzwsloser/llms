---
title: "大模型预训练数据工程：清洗去重、分类器过滤、DoReMi/配比优化、合成改写与 Mid-Training"
description: "从 MinHash-LSH 与分类器筛选推导到 Group DRO、重复数据衰减和分阶段配比，并对照 Kimi K2、GLM-5、Qwen3 与 DeepSeek-V4.1-Flash。"
---

> **资料检索日期**：2026-12-03  
> **溯源范围**：原始论文、作者发布的公开实现与数据卡、仓库收录的官方模型技术报告。公式后注明论文出处，工程扩展和简化推导单独说明。

## 1. 技术背景与研究动机

自回归预训练最小化采样分布上的下一个 token 负对数似然。语料工程决定哪些事实可见、每类文档贡献多少梯度、模型能否在上下文中同时看见彼此依赖的证据。相同训练 token 数可以来自更多独立文本，也可以来自同一网站模板的反复曝光。只有进一步记录唯一 token、训练消耗 token、长序列中实际监督的 token，以及对应 tokenizer 和统计阶段，规模数字才有可解释性。重复曝光的边际收益随轮数变化，模型规模也会改变最有效的配比。[Scaling Data-Constrained Language Models，§4 与附录](https://www.jmlr.org/papers/v26/24-1000.html)

预训练预算因而面对三个粒度不同的选择：文档级保留、领域级曝光、阶段级课程。分类器可以提高域内样本质量，DoReMi 可以改变域间权重，Mid-Training 可以把概率质量移向具备真实长程依赖或工程轨迹的序列。三者的收益要在相同训练预算和独立评估上分别测量。[DCLM，§3–4](https://arxiv.org/html/2406.11794) · [DoReMi，§2](https://arxiv.org/html/2305.10429)

## 2. 原有方法存在的问题

- **规则清洗与精确去重**。URL 归一化和正文哈希适合处理镜像与完全相同的页面。轻微编辑、模板变化和跨快照复制会改变全文指纹。文本抽取要尽量保留标题、列表、公式和代码边界，同时移除导航、广告等共享模板，否则近重复聚类容易被模板主导。截短、包含关系及跨语改写需要独立检查。[Broder，resemblance 与 containment](https://doi.org/10.1109/SEQUEN.1997.666900) · [FineWeb，§3.2–3.6](https://arxiv.org/html/2406.17557)
- **全局质量阈值和固定配比**。教育型文体、论坛短答和源代码的分数分布各异。统一阈值会改变语言、题材和长度分布。高分文档被过度保留时，每个文档的平均曝光次数也会上升。DCLM 表 6 中，相同的外部数据混入方案对较弱的网页底座有益，对 DCLM-Baseline 的平均分则下降。[DCLM，§4.4–4.5](https://arxiv.org/html/2406.11794)
- **靠重复、改写或装箱增加规模**。精确去重遗漏语义重复，逐字复用的有效收益会逐渐饱和。改写可能把错误事实变成多种表述。长序列装得很满，也可能全是互不相干的短文。评估泄漏要按原文及衍生数据的来源关系治理，跨模态还要处理同一内容的纯文和图文版本。[Kimi K2，§2.2](https://arxiv.org/abs/2507.20534) · [GLM-5，§2.3](https://arxiv.org/abs/2602.15763) · [DeepSeek-V4.1-Flash，§4.1](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf)

## 3. 核心思想

流水线先建立可追溯的文档清单，再在文档、领域、训练阶段三个层次控制采样。每条记录至少带来源、快照、语言、领域、长度、近重复簇和可追溯的改写父 ID。将清洗与评估去污染前移，能避免评估样本经翻译、合成和图文转换重新进入训练。对代码保留文件路径和版本关系，对含个人信息的来源按规则脱敏或排除。

设文档质量分为 $s(x)$，阶段 $h$ 中领域 $i$ 的硬过滤阈值为 $\tau_{h,i}$。一种工程抽象是先在域内做过滤或软重采样，再以领域权重 $\alpha_{h,i}$ 合并。$\Delta_K$ 表示 $K$ 维概率单纯形。这里 $P_i$ 是筛选前领域分布，$Z_{h,i}$ 是归一化常数，$f_{h,i}$ 可取指示函数，也可取随打分变化的非负权重。

$$
\begin{aligned}
Z_{h,i} &= \mathbb{E}_{x\sim P_i}\bigl[f_{h,i}(s(x))\bigr],\\
P_{h,i}(x) &= \frac{P_i(x)f_{h,i}(s(x))}{Z_{h,i}}\quad(Z_{h,i}>0),\\
P_h(x) &= \sum_{i=1}^{K}\alpha_{h,i}P_{h,i}(x),
\qquad \boldsymbol\alpha_h\in\Delta_K.
\end{aligned}
$$

领域比例要标记单位。若固定训练阶段、按域抽取完整文档且无截断和填充，领域文档概率为 $q_i$、被选中文档的域内平均长度为 $\bar L_i$，则长时间内的 token 份额约为 $q_i\bar L_i/\sum_jq_j\bar L_j$。要达到指定 token 份额，应令 $q_i\propto\alpha_i/\bar L_i$，或直接维护 token 配额。若数据加载器会截断或掩蔽，还要在最终 pack 上重新统计可监督 token。该式是针对采样单位的推导。

## 4. 数学公式与推导

### 4.1 MinHash 与 LSH 的候选概率

将文档转成连续 $n$-gram（shingle）的集合 $A,B$。取并集上均匀随机的排列 $\pi$，定义 $h_\pi(A)=\operatorname*{arg\,min}_{a\in A}\pi(a)$。假定 $A,B$ 非空，且排列无并列。两侧最小元素相同，当且仅当并集最小元素在交集中。并集的每个元素等概率排第一，故单个分量的碰撞概率直接等于集合的 Jaccard 相似度 $s$。

$$
\begin{aligned}
\Pr[h_\pi(A)=h_\pi(B)]
&=\Pr\!\left[\operatorname*{arg\,min}_{u\in A\cup B}\pi(u)\in A\cap B\right]\\
&=\frac{|A\cap B|}{|A\cup B|}=s.
\end{aligned}
$$

使用 $m$ 个独立排列，签名 $H(A)$ 的形状为 $[m]$。匹配分量比例 $\hat s$ 是 $m$ 个 Bernoulli 变量的均值，因此 $\mathbb{E}[\hat s]=s$，$\operatorname{Var}(\hat s)=s(1-s)/m$。实际使用伪随机哈希近似排列，独立性、并列和哈希空间大小会影响该理想模型。短正文无 shingle 时应从索引旁路，并按精确重复或专用短文本规则处理。[Broder，集合相似度与抽样](https://doi.org/10.1109/SEQUEN.1997.666900)

把 $m=br$ 个签名分量重排为 $[b,r]$。一带内 $r$ 个分量全相同才构成一票，概率为 $s^r$。在 band 独立的理想模型下，所有 $b$ 带均未命中的概率为 $(1-s^r)^b$，取补集得到：

$$
p_{\mathrm{cand}}(s)=1-(1-s^r)^b,\qquad
s_p=\bigl[1-(1-p)^{1/b}\bigr]^{1/r}.
$$

$s_p$ 是候选概率达到 $p$ 的相似度。常用的 $b^{-1/r}$ 对应期望命中带数为 1，高 $b$ 时该点候选概率趋近 $1-e^{-1}$。在固定 $r$ 时增大 $b$ 提高召回也增加候选负担。固定 $b$ 时增大 $r$ 会降低任意 $0<s<1$ 的候选率。实际应以候选召回目标挑选 $b,r$，再按精确 Jaccard 或适配任务的包含率复核。短文完全包含于长文时，Jaccard 仍可能很低，可单独用 $|A\cap B|/|A|$ 检查子集。过阈值的边若直接取连通分量，会产生 $A$ 近 $B$、$B$ 近 $C$、$A$ 与 $C$ 不近的链式合并。簇内保留规则需要与召回指标一起检验。[FineWeb，§3.4](https://arxiv.org/html/2406.17557) · [DataTrove，`minhash.py`](https://github.com/huggingface/datatrove/blob/main/src/datatrove/pipeline/dedup/minhash.py)

### 4.2 DoReMi 的参考归一化、极小极大与在线解

令 $D_i$ 表示第 $i$ 个领域，$\ell_\theta$ 为按 token 计的负对数似然。先在初始配比 $\alpha_{\mathrm{ref}}$ 训练小参考模型并冻结。代理模型同时与最坏领域权重对抗。下面把参考拟合和代理阶段写在一起，$\Delta_K=\{\boldsymbol\alpha\in\mathbb{R}_{\ge0}^{K}:\sum_i\alpha_i=1\}$。

$$
\begin{aligned}
\theta_{\mathrm{ref}}
&\in\operatorname*{arg\,min}_{\phi}\sum_i\alpha_{\mathrm{ref},i}\,\mathbb{E}_{x\sim D_i}[\ell_\phi(x)],\\
g_i(\theta)&=\mathbb{E}_{x\sim D_i}[\ell_\theta(x)-\ell_{\theta_{\mathrm{ref}}}(x)],\\
L(\theta,\boldsymbol\alpha)&=\sum_i\alpha_i g_i(\theta),\\
\min_\theta\max_{\boldsymbol\alpha\in\Delta_K}L(\theta,\boldsymbol\alpha)
&=\min_\theta\max_i g_i(\theta).
\end{aligned}
$$

最大值等式来自加权平均不超过最大分量，将全部质量放到任一最大分量即可取等。内层寻找当前相对参考模型落后最多的领域，外层调整 $\theta$ 降低此类差距。参考减法抵消一部分由文体、领域熵和预测难度造成的原始损失差异，其效果依赖参考模型与配比。这里的双层结构是对手最大化嵌套于代理最小化。最终的大模型是在平均权重上另行训练，算法没有反传穿过大模型训练过程。取逐 token 负对数似然时，批次估计按有效 token 归一。[DoReMi，§2 与 Algorithm 1](https://arxiv.org/html/2305.10429)

论文 Algorithm 1 从均匀域配比构造代理小批次。域内执行先取正部、再对有效 token 求平均。若 $B_{t,i}$ 是域 $i$ 的有效 token 位置集合，且 $|B_{t,i}|>0$，则：

$$
\lambda_{t,i}=\frac{1}{|B_{t,i}|}
\sum_{(x,j)\in B_{t,i}}
\bigl[\ell_{\theta_{t-1},j}(x)-\ell_{\theta_{\mathrm{ref}},j}(x)\bigr]_+ .
$$

因此 $\lambda_{t,i}$ 与有符号 $g_i$ 的经验值可以不同。代理梯度步骤按论文记法更新加权目标 $L(\theta,\alpha_t)$。实现小批次时可在所有数据并行 rank 汇总每域和与计数，再做除法。缺域需通过批次覆盖或显式定义缺失处理策略，避免用零除结果更新。

指数更新可由带 KL 近端项的镜像上升推导。固定 $\lambda_t$ 后最大化 $\langle a,\lambda_t\rangle-\eta^{-1}\operatorname{KL}(a\|\alpha_{t-1})$。令 $a$ 的分量导数等于同一个单纯形拉格朗日乘子，得 $\log(a_i/\alpha_{t-1,i})=\eta\lambda_{t,i}+\mathrm{const}$。归一化，再与均匀分布混合：

$$
\begin{aligned}
\widetilde\alpha_{t,i}
&=\frac{\alpha_{t-1,i}\exp(\eta\lambda_{t,i})}
{\sum_j\alpha_{t-1,j}\exp(\eta\lambda_{t,j})},\\
\alpha_{t,i} &=(1-c)\widetilde\alpha_{t,i}+\frac{c}{K},\\
\overline{\boldsymbol\alpha}
&=\frac{1}{T}\sum_{t=1}^{T}\boldsymbol\alpha_t.
\end{aligned}
$$

平滑前两域的对数权重比每步增加 $\eta(\lambda_{t,i}-\lambda_{t,j})$。平滑提供 $c/K$ 的覆盖下限。实现可用 log-softmax 防止指数溢出，论文实验取 $\eta=1$、$c=10^{-3}$。在 The Pile 实验中，280M 代理权重迁移至 8B 主模型，以约 $1/2.6$ 的训练步数达到基线下游准确率。跨领域定义、训练课程或模型规模迁移时，需要重新用保留集验证。[DoReMi，§2–3](https://arxiv.org/html/2305.10429)

### 4.3 Data-Constrained Scaling 的重复收益衰减

设唯一语料为 $U_D$ 个 token，额外重复次数为 $R_D$，总轮数为 $1+R_D$，在整轮且均匀复用的简化场景下训练消耗 $D=U_D(1+R_D)$。为每增加一轮设定相对保留系数 $q=1-\delta$，其中 $0<\delta<1$，首次曝光权重为 1。对整数轮数求和：

$$
D_{\mathrm{eff}}^{\mathrm{geom}}
=U_D\sum_{j=0}^{R_D}q^j
=U_D\left[1+\frac{q}{1-q}(1-q^{R_D})\right].
$$

精确的指数衰减长度为 $-1/\log q$，而几何和的饱和振幅为 $q/(1-q)$。当 $\delta$ 小，两者主阶均为 $1/\delta$。论文以同一拟合尺度 $R_D^\ast$ 进行参数化，推广到连续重复率：

$$
\begin{aligned}
D' &= U_D\left[1+R_D^\ast\bigl(1-e^{-R_D/R_D^\ast}\bigr)\right],\\
\left.\frac{\partial D'}{\partial D}\right|_{U_D,R_D^\ast} &= e^{-R_D/R_D^\ast}.
\end{aligned}
$$

当 $R_D/R_D^\ast$ 很小，$D'\approx U_D(1+R_D)$。当 $R_D$ 增大，$D'$ 逼近 $U_D(1+R_D^\ast)$，同样多的训练步数只换来很少的有效数据增益。论文进一步对过宽模型的参数收益做类似修正，把 $D',N'$ 代入经验损失 $\mathcal{L}=E+A/(N')^a+B/(D')^b$。论文的“约四轮内损失差异很小”限定在所测固定算力对比，数学上的饱和曲线也无法单独表达重复过多后实际损失回升。[Scaling Data-Constrained Language Models，§4 与衰减推导附录](https://www.jmlr.org/papers/v26/24-1000.html)

在单域的粗略预算模型中，筛选后若仅剩 $U_i$ 唯一 token，阶段内分配 $T_i$ 个曝光 token，在 $T_i\ge U_i$ 且均匀复用时有 $R_i=T_i/U_i-1$。继续提高阈值会降低 $U_i$，并可能让相同 $T_i$ 更快进入饱和区。可在固定训练预算下交叉消融阈值和配比，并一起报告域内唯一 token、曝光曲线和保留集分数。这里逐域应用衰减律属于实验设计近似，领域间知识交互需通过训练验证。

## 5. 算法流程（含 SVG 流程图）

[![预训练语料清洗、筛选、重配比、改写与分阶段训练](/llms/diagrams/topics/data-curation-and-mixing.svg)](/llms/diagrams/topics/data-curation-and-mixing.svg)

图 1　从来源登记到 token 预算与阶段排程。橙色表示过滤与路由决策，青色表示文档清单和签名状态，紫色表示领域混合。$N$ 是文档数，$b,r$ 是 LSH 参数，$K$ 是领域数，$H$ 是训练阶段数，$B,L$ 是训练批量和长度，$N_c$ 是入选的改写 chunk 数。点击图片可放大。依据 FineWeb §3–4、DoReMi §2、Kimi K2 §2.2 和 GLM-5 §2.3 综合绘制。[FineWeb](https://arxiv.org/html/2406.17557) · [DoReMi](https://arxiv.org/html/2305.10429) · [Kimi K2](https://arxiv.org/abs/2507.20534) · [GLM-5](https://arxiv.org/abs/2602.15763)

按来源记录抽取和规则过滤结果。去掉精确重复后，计算 MinHash、落盘并分桶索引，复核边并选簇代表。由分类器对保留集分桶，再把合格的改写作为候选加入。父文档与改写共享谱系 ID。硬去重复核可查输出间近重复，训练混合可用父级曝光上限防止同一事实被多次计为新信息。之后用代理模型比较配比，并按阶段生成数据清单。顺序可以按算力调整，例如先执行便宜过滤，再运行大型评分器或图像下载。流程末端记录各域实际有效 token、padding 率及上下文长度分位数，供下一轮数据迭代。

## 6. 关键代码实现（区分官方源码、HF 实现与内核伪代码/Triton/CUDA 实现）

| 实现来源 | 文件、类或入口 | 核验点 |
| --- | --- | --- |
| Hugging Face 发布的 FineWeb 数据处理代码 | DataTrove 的 `MinhashDedupSignature`、`MinhashDedupBuckets`、`MinhashDedupCluster`、`MinhashDedupFilter` | 分布式签名、排序分桶、簇构建和删除是不同阶段。§4.1 中的精确候选复核作为可选工程扩展。 [DataTrove](https://github.com/huggingface/datatrove/blob/main/src/datatrove/pipeline/dedup/minhash.py) |
| DCLM 作者发布的数据管线与分类器 | `baselines/mappers/modifiers.py` 所在基线管线、`fasttext-oh-eli5` 模型卡 | fastText 把文档映射到与正类接近的分数，阈值在数据流水线应用。 [DCLM 代码](https://github.com/mlfoundations/dclm) · [模型卡](https://huggingface.co/mlfoundations/fasttext-oh-eli5) |
| FineWeb-Edu 作者发布的分类器 | Snowflake Arctic Embed 初始化，公开 `AutoModelForSequenceClassification` 调用 | Llama 3 70B Instruct 提供教育价值标注，学生模型进行标量打分。按数据卡的取整规则获得整数教育分，发布语料采用整数分至少 3 的筛选口径。 [分类器模型卡](https://huggingface.co/HuggingFaceFW/fineweb-edu-classifier) · [FineWeb，§4](https://arxiv.org/html/2406.17557) |
| DoReMi 作者发布的实验代码 | `doremi/trainer.py` 的 `compute_loss`、`write_weights`，对照论文 Algorithm 1 | 代理与参考的逐 token 损失、按领域聚合、权重更新和主模型重采样。 [官方实验仓库](https://github.com/sangmichaelxie/doremi) |
| 模型级官方披露 | Kimi K2 图 4、GLM-5 §2.2–2.3、Qwen3 §3、DeepSeek-V4.1-Flash §4 | 这些报告支持流程和训练统计的核验。完整原始文档清单、内部分类器参数和逐 shard 配方未公开。模型的 Transformers 适配与权重配置用于运行模型，数据来源依照各报告。 [Kimi K2](https://arxiv.org/abs/2507.20534) · [GLM-5](https://arxiv.org/abs/2602.15763) · [Qwen3](https://arxiv.org/abs/2505.09388) · [DeepSeek-V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf) |

下面是 DoReMi 权重更新的解释性伪代码。假设批次覆盖每一域，逐 token 损失已对齐，掩码排除了不计损失的位置。分片训练需要提前全局汇总。实现涉及哈希、排序、分类器前向及模型训练，伪代码对应调度和张量归约层。

```python
# 域编号、两模型损失和有效位置取平后均为一维向量
domain = token_domain[valid]
excess = (proxy_nll.detach()[valid] - ref_nll[valid]).clamp_min(0)
loss_sum = global_sum(bincount(domain, weights=excess, minlength=K))
count = global_sum(bincount(domain, minlength=K))
assert (count > 0).all()

domain_excess = loss_sum / count
alpha = (1 - smoothing) * softmax(log(alpha) + eta * domain_excess) + smoothing / K
# 使用更新后的域权重构建代理目标，再更新代理模型
proxy_step(batch, alpha)
alpha_sum += alpha
```

## 7. 时间和空间复杂度分析

| 环节 | 时间与外存 | 主要放大因素 |
| --- | --- | --- |
| 抽取、规则与精确去重 | 总字节量为 $V$ 时，扫描和哈希为 $O(V)$，精确指纹表期望 $O(N)$ 空间。外存排序按记录数计 $O(N\log N)$ 比较 | 网页解压、PDF 解析及主机名分布长尾 |
| MinHash 与建桶 | 每文档 $s_i$ 个唯一 shingle，朴素独立哈希需 $O(m\sum_i s_i)$，签名占 $O(Nm)$，生成 $Nb$ 条带记录。全局排序可用 $O(Nb\log(Nb))$ 次比较 | 同一桶大小为 $u$ 时全枚举会产生 $\binom u2$ 对，最坏二次。应监控大桶与实际候选数 |
| 精确复核与聚类 | 对候选集合 $\mathcal{C}$，用有序集合归并的成本为 $O(\sum_{(i,j)\in\mathcal{C}}(s_i+s_j))$。并查集可流式吃入确认边，只需 $O(N)$ 节点状态 | 保留多粒度索引会增加 I/O。跨快照和跨模态重复需要额外特征 |
| 模型筛选与改写 | fastText 受词/子词特征总量支配。稠密 Transformer 打分每层的注意力算术项约 $O(L^2d)$、投影和 FFN 项约 $O(Ld^2)$。改写还需按生成长度付出自回归解码 | 长文切块、重叠上下文与多次生成会放大消费 |
| DoReMi | 若一批有 $M$ 个有效 token，额外域统计与更新为 $O(M+K)$，所需域状态 $O(K)$。总成本主要来自参考训练、代理训练及参考前向 | 提前缓存参考损失可省重复前向，但按 token 存储是 $O(D)$，tokenizer、分块及掩码必须一致 |
| 训练 packing | 对 $N$ 个样本，有序剩余容量结构可把 best-fit 候选查找维持在每样本对数时间。无跨样本依赖要求时可用样本内 mask 或对应变长内核 | 平均长度、超长文档分布和边界索引。普通稠密掩码不会自动省掉所有跨样本或 padding 算术 |

复杂度是对所述数据结构与稠密算子的推导，具体桶内实现、打分模型和训练注意力后端会改变实际 I/O 与 FLOPs。[DataTrove](https://github.com/huggingface/datatrove/blob/main/src/datatrove/pipeline/dedup/minhash.py) · [DoReMi，§2](https://arxiv.org/html/2305.10429) · [DeepSeek-V4.1-Flash，§4.1–4.2](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf)

## 8. 优势与局限

**筛选子集的指标由正例定义。** DCLM §4.4 把 OpenHermes 2.5 和高分 ELI5 帖子作为正例，把网页背景样本作为负例。表 5 的 7B-1x 消融中，top 10% 的 Core 分数为 41.0，top 15% 为 39.8，top 20% 为 38.7。FineWeb-Edu §4 则使用教育性标尺，在 FineWeb 上选择更擅长解释知识的文档，论文报告约 1.3T token 的子集。两套分数的标签口径、训练分布和阈值语义均不同，适合按语言、主题和能力桶分别检查保留率及下游收益。[DCLM，§4.4、表 5](https://arxiv.org/html/2406.11794) · [FineWeb，§4](https://arxiv.org/html/2406.17557)

**领域重加权依赖可学习性代理。** DCLM §4.5 改的是外部语料与筛选网页的来源比例，附录 Q 的降温阶段进一步混入 30% ProofPile，并收紧 DCLM 部分到 top 7%。FineWeb-Edu 的选择会隐式重塑主题比例，采用的是文档教育分。DCLM 与 FineWeb-Edu 的这些实验都有各自的选择规则，DoReMi 通过参考损失定义另一种域权重。世界知识、低资源语言和代码可能出现高收益但稀有的小簇，单一分数与小模型代理都可能低估这类样本。可用分层覆盖和固定计算预算的代理实验量化风险。[DCLM，§4.5 与附录 Q](https://arxiv.org/html/2406.11794) · [FineWeb，§4.1–4.2](https://arxiv.org/html/2406.17557) · [DoReMi，§2](https://arxiv.org/html/2305.10429)

**改写能改变学习信号，也能传播放大偏差。** 同一事实的多个表达有助于覆盖问法和语境，然而这些变体共享内容来源。应保留父子链，校验数字、实体、量纲、数学条件和代码行为，按父级分组留出测试集。语义一致性模型可能漏报细节错误，可按难度和来源抽查。持续训练还要对照同预算下的原文、重复与改写，并跟踪不同能力的持平或遗忘。[Kimi K2，§2.2、表 1](https://arxiv.org/abs/2507.20534) · [SwallowMath，论文与实验](https://arxiv.org/abs/2505.02881)

## 9. 实际使用该技术的代表性模型

### Kimi K2：知识分块改写与 SwallowMath

Kimi K2 §2.2 披露 15.5T 预训练 token，覆盖 Web Text、Code、Mathematics 和 Knowledge。图 4 对长知识文档保留上下文并切成块，按原文顺序自回归地改写、拼回全文，然后检查改写与原文的语义一致性。其工程意义在于把单次生成限制在局部长度内，同时借助上下文保持术语和指代连续。不同风格和视角的提示提供多样性。正式扩展至其他知识语料时，报告称每份语料最多改写两次。[Kimi K2，§2.2、图 4](https://arxiv.org/abs/2507.20534)

表 1 的早期 checkpoint 消融中，原 Wikipedia 文本重复 10 轮的 SimpleQA 准确率为 23.76%，改写一次后重复 10 轮为 27.39%，10 个不同改写各曝光一次为 28.94%。改写可能改变长度，表格按改写数和轮数定义条件。数学文本单独借鉴 SwallowMath 的学习笔记体改写，把原有概念与解法整理成便于学习的表述，并加入其他语言的高质量数学材料英译。SwallowMath 原论文以 FineMath-4+ 为输入，用 Llama-3.3-70B-Instruct 去除网页残留、补足题目上下文并重写推导。图 5 的约 50B token Llama-3.1-8B 持续预训练对照中，改写相对原数学子集令 GSM8K 和 MATH 分别提升 12.4 和 7.6 个百分点。Kimi K2 披露了改写思路，数学改写教师及对应训练比例未公开。[Kimi K2，§2.2、表 1](https://arxiv.org/abs/2507.20534) · [Rewriting Pre-Training Data Boosts LLM Performance in Math and Code](https://arxiv.org/abs/2505.02881)

### GLM-5：世界知识分类器与仓库级长序列

GLM-5 §2.2 在既有网页筛选上加入基于句向量的 DCLM 分类器，再用 Wikipedia 条目与 LLM 标注优化 World Knowledge 分类器，从中低质量网页提取长尾知识。代码的模糊去重后唯一 token 增加 28%，并按 Scala、Swift、Lua 等低资源语言训练专用分类器。数学与科学从网页、书和论文抽取，长文做分块聚合打分，并过滤合成、AI 生成和模板数据。该过滤口径针对数学科学语料，§2.3 另有合成长上下文数据和代理轨迹。[GLM-5，§2.2–2.3](https://arxiv.org/abs/2602.15763)

Mid-Training 分三段推进，32K 消耗 1T token、128K 消耗 500B、200K 消耗 50B。工程长序列拼接包含仓库级代码、提交 diff、Issue、PR 与检索出的相关源文件，使问题描述、实现上下文和修改证据在同一序列可见。项目级筛选放宽后取得约 1000 万 Issue–PR 对，同时加强 Issue 级质量审核。过滤后 Issue–PR 部分约有 160B 唯一 token。自然长文与合成长程依赖并用，后段提高长文和代理轨迹权重，使用相似文本交错拼接，200K 阶段加入少量类 MRCR 数据。Issue–PR 配对量、过滤后唯一 token 和阶段训练消耗是不同统计口径。[GLM-5，§2.3](https://arxiv.org/abs/2602.15763)

### Qwen3：36T 与实例级课程

Qwen3 §3.1 报告 36T token、119 种语言及方言。Qwen2.5-VL 识别类 PDF 文档中的文本，Qwen2.5 进一步精修。Qwen2.5、Qwen2.5-Math 和 Qwen2.5-Coder 生成教材、问答、指令和代码等格式。细粒度标签覆盖教育性、领域和安全等维度，作者用小代理实验优化实例级混合。§3.2 的分阶段数据如下。[Qwen3 Technical Report，§3.1–3.2](https://arxiv.org/abs/2505.09388)

| 阶段 | 报告预算 | 训练序列长度 | 数据变化 |
| --- | --- | --- | --- |
| S1 通用 | 超过 30T | 4,096 | 语言能力、多语言覆盖和世界知识 |
| S2 推理 | 约 5T | 4,096 | 提高 STEM、代码、推理及合成比例，加快学习率衰减 |
| 长上下文 | 数千亿 | 32,768 | 长文语料中 75% 文本在 16,384–32,768 token，25% 在 4,096–16,384 token |

36T 为报告总体口径，各阶段使用近似规模，逐域最终配比未公开。32,768 是该段训练序列长度，报告另有推理侧的上下文扩展技术。[Qwen3 Technical Report，§3.2](https://arxiv.org/abs/2505.09388)

### DeepSeek-V4.1-Flash：45T 原生多模态配方

§4.1 以参数量和训练数据量梯度不同的试验指导规模化配比，并滤去信息增益有限的合成和低质量机翻，将其视为隐式重复。网页图文对用相关性过滤和图像语义去重。网页与 PDF 交错料前置低成本抽取和筛选，再下载图像并做图像感知去重，用 SmolVLM 严格打分。领域数据补充 OCR、指向定位、长尾知识、图像–代码配对和 computer-use 轨迹。合并两条数据管线时，重叠样本用图文版替代纯文版，曝光轮数取两路较大值。最终纯文本与多模态训练 token 比例为 7:1，报告的 best-fit packing padding 率至多为 $10^{-4}$。[DeepSeek-V4.1-Flash，技术报告 §4.1](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf)

§4.2.2 报告从头预训练共消耗 45T token，从 64K 稀疏注意力起步，在累计 34T token 时扩到 1M。联合预取与样本分配降低预训练及长度扩展的样本重叠，超长文档先确定性切分以平衡 shard 与训练步。45T 对应 DeepSeek-V4.1-Flash 这次训练的整段消耗，报告未公开所有领域及阶段的精确权重。[DeepSeek-V4.1-Flash，技术报告 §4.1–4.2.2](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf)

## 10. 后续技术发展

- **从字符相似扩展到知识重叠。** 在可扩展的精确哈希及 MinHash 之后，用语义向量、跨语言对齐和图片指纹发现改写、机翻和跨模态重复。保留来源级映射，使同一知识的不同格式可以分配联合上限，也让评估去污染延伸至衍生集。[DCLM，§4.3–4.4](https://arxiv.org/html/2406.11794) · [DeepSeek-V4.1-Flash，§4.1](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf)
- **从静态配比扩展到阶段和实例配比。** 在大小代理模型上对照 $\alpha_h$、质量阈值和长度课程，观察权重是否随模型规模和训练状态移动。Qwen3 的实例级标签、GLM-5 的分阶段上下文及 DeepSeek-V4.1-Flash 的规模阶梯提供了不同粒度的公开证据。对某领域有限库存，可把有效数据的边际收益与分域验证损失一起纳入配比消融。[Qwen3，§3](https://arxiv.org/abs/2505.09388) · [GLM-5，§2.3](https://arxiv.org/abs/2602.15763) · [DeepSeek-V4.1-Flash，§4](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf)
- **长上下文评估从长度走向依赖。** 单独测跨文件定位、证据与问题的距离、跨块指代和中间位置检索。短文保留集用于监测后续训练的遗忘。实验应同时记录长度、有效监督 token、padding、文件或文档边界，以及有真实跨段依赖的样本份额。可以利用 Issue–PR 结构建立时间和仓库隔离的评估分割。[GLM-5，§2.3](https://arxiv.org/abs/2602.15763)

## 11. 原始论文及源码链接

- Broder，*On the Resemblance and Containment of Documents*。集合相似度和抽样。 [原文](https://doi.org/10.1109/SEQUEN.1997.666900)
- Xie 等，*DoReMi: Optimizing Data Mixtures Speeds Up Language Model Pretraining*。§2、Algorithm 1、§3。 [论文](https://arxiv.org/html/2305.10429) · [作者代码](https://github.com/sangmichaelxie/doremi)
- Muennighoff 等，*Scaling Data-Constrained Language Models*。§4 与有效数据衰减推导附录。 [JMLR 正式版](https://www.jmlr.org/papers/v26/24-1000.html)
- Li 等，*DataComp-LM: In Search of the Next Generation of Training Sets for Language Models*。§4、表 5–6、附录 Q。 [论文](https://arxiv.org/html/2406.11794) · [作者代码](https://github.com/mlfoundations/dclm) · [fastText 权重](https://huggingface.co/mlfoundations/fasttext-oh-eli5)
- Penedo 等，*The FineWeb Datasets: Decanting the Web for the Finest Text Data at Scale*。§3–4。 [论文](https://arxiv.org/html/2406.17557) · [FineWeb-Edu 数据卡](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) · [DataTrove](https://github.com/huggingface/datatrove)
- Fujii 等，*Rewriting Pre-Training Data Boosts LLM Performance in Math and Code*。SwallowMath 和 SwallowCode。 [论文](https://arxiv.org/abs/2505.02881)
- 模型原始报告。 [Kimi K2，§2.2 表 1 与图 4](https://arxiv.org/abs/2507.20534) · [GLM-5，§2.2–2.3](https://arxiv.org/abs/2602.15763) · [Qwen3，§3](https://arxiv.org/abs/2505.09388) · [DeepSeek-V4.1-Flash，§4](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf)
