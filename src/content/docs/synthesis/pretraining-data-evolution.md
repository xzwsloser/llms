---
title: "大模型预训练与数据策略演进跨家族综合研究：从 300B 网页语料到 45T 合成改写、长窗退火与 Muon 正交优化"
description: "横向比较七大家族的预训练 token 预算、网页筛选与合成改写、分阶段长窗训练，以及 Scaling Laws 和 Muon 优化器。"
sidebar: { order: 2 }
---

> **检索日期：2026-12-03。** 表中 B、T 分别表示十亿、万亿 token。数值按报告定义引用；训练消耗包含重复曝光，语料池规模取决于分词与入库流程。标题中的 45T 指 DeepSeek-V4.1-Flash 整段预训练预算，合成改写是其中一类数据工程手段。

[![七大家族预训练与数据演进路线图](/llms/diagrams/synthesis/pretraining-evolution.svg)](/llms/diagrams/synthesis/pretraining-evolution.svg)

*图 1　七大家族的训练规模与方法节点。各栏为公开证据摘要，长度标明阶段或推理口径。点击可放大。依据下表所列报告、模型卡及后文优化器出处绘制，检索日期 2026-12-03。*

## 一、七大家族横向对比

| 家族 | 代表模型与 token 口径 | 数据与阶段 | 原始出处 |
| --- | --- | --- | --- |
| GPT | GPT-3 175B 训练消耗 **300B**；GPT-4、GPT-5/6 的具体预训练 token、配比与优化器 **未公开** | GPT-3 使用过滤后的 Common Crawl、WebText2、Books1/2、Wikipedia；GPT-4 公开小规模外推实验 | [GPT-3 §2.2、表 2.2](https://arxiv.org/abs/2005.14165) · [GPT-4 §2–3](https://arxiv.org/abs/2303.08774) · [GPT 家族披露对照](/llms/models/gpt/evolution/) |
| Llama | LLaMA-1 33B/65B **1.4T**；Llama 2 **2T**；Llama 3 **15T 级**，405B 技术报告为 **15.6T**；Llama 4 Scout **约 40T**、Maverick **约 22T** | CCNet 网页混合 → 长窗加高质退火 → 多模态 early fusion；Maverick 使用 Behemoth 协同蒸馏 | [LLaMA §2.1、表 2](https://arxiv.org/abs/2302.13971) · [Llama 2 §2.1](https://arxiv.org/abs/2307.09288) · [Llama 3 §1、§3](https://arxiv.org/abs/2407.21783) · [Llama 4 模型卡](https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct) |
| DeepSeek | DeepSeek-V3 **14.8T**；DeepSeek-V4.1-Flash **45T** | V3 提高数学和代码占比并扩展多语覆盖；V4.1-Flash 原生多模态，从 64K 训练起步，在累计 34T 时扩至 1M | [V3 §4.1–4.2](https://arxiv.org/abs/2412.19437) · [V4.1-Flash §4.1–4.2.2](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash/blob/main/DeepSeek_V41_Tech_Report.pdf) |
| Kimi | Kimi K2 **15.5T** | 分块改写知识语料、借鉴 SwallowMath；MuonClip 控制注意力 logit | [K2 §2.1–2.2、表 1](https://arxiv.org/abs/2507.20534) |
| Qwen | Qwen3 **36T**，覆盖 119 种语言及方言 | 通用、推理、32K 长窗三阶段；后续 Next 系列公开 256K 原生窗口与约 1M 推理扩展 | [Qwen3 §3.1–3.2](https://arxiv.org/abs/2505.09388) · [Qwen3-Next 模型卡](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct) |
| GLM | GLM-5 **28.5T** | Web 长尾知识分类器；32K、128K、200K Mid-Training，加入仓库级工程序列 | [GLM-5 §2.1–2.3](https://arxiv.org/abs/2602.15763) |
| MiniMax | MiniMax-M2 **29.2T**，含 19.9T 恒定阶段与 9.3T 衰减阶段；MiniMax-M3 总量及各长度桶配比 **未公开** | M2 逐级扩到 192K；M3 从首步混合文本、图像、视频，采用 MSA 支持 1M | [MiniMax-M2，Pre-Training](https://arxiv.org/abs/2605.26494) · [MiniMax-M3 模型卡](https://huggingface.co/MiniMaxAI/MiniMax-M3) |

GPT-3 到 LLaMA-1、Llama 2 展示了从数百 B 到数 T 的预算迁移。GPT-3 的 300B 是混合采样消耗，Common Crawl 自身在表 2.2 中约为 410B token，按权重被采样约 0.44 轮，Wikipedia 约 3.4 轮。Llama 3、DeepSeek-V3 和 Kimi K2 形成约 15T 量级的参照组。再向 28.5T–45T 扩展时，多模态 token、领域重采样与长序列占比都改变了同等 token 的训练开销。45T 与 300B 相除得到约 150 倍报告规模，去重后的信息量、总 FLOPs 与能力增益需各自测量。 [GPT-3 §2.2、表 2.2](https://arxiv.org/abs/2005.14165) · [DeepSeek-V4.1-Flash §4](https://arxiv.org/abs/2609.19969)

## 二、从网页筛选到语义去重与合成改写

**网页工程收敛到三层职责。** CCNet 在网页抽取后做段落级重复处理、语言识别与困惑度分桶。LLaMA-1 的 Common Crawl 流程沿用 CCNet，用 fastText 识别英语网页，并加入识别 Wikipedia 引用网页的线性分类器。FastText 也可用于训练质量分类器，MinHash-LSH 则为文档级近重复检索提供候选。实际去重可分为正文哈希处理精确重复、MinHash-LSH 捕获词片近重复、段落或包含率检查处理局部复制。对 Jaccard 相似度为 $s$ 的文档，理想独立哈希下，$b$ 个带、每带 $r$ 行给出的候选概率为

$$
P_{\mathrm{cand}}(s)=1-(1-s^r)^b.
$$

分类阈值影响保留分布，LSH 参数决定近重复召回与候选负载。模板残留会抬高表面相似度，改写或机翻又会降低词片重叠，因此长尾保留与跨语义检测需要独立检查。 [CCNet §3](https://arxiv.org/abs/1911.00359) · [LLaMA §2.1](https://arxiv.org/abs/2302.13971) · [FineWeb §3.4](https://arxiv.org/html/2406.17557)

**质量标签从通用可读性细化到学习目标。** DCLM 用 OpenHermes 2.5 和高分 ELI5 作正例，按代理训练表现选择分类器与保留率。FineWeb 公开了网页处理和 MinHash 流程，FineWeb-Edu 再用模型标注训练教育性分类器。GLM-5 在网页料上叠加基于句向量的 DCLM 分类器和 World Knowledge 分类器，以保留普通教育分可能漏掉的低噪声长尾知识。一个文档的教育分、知识覆盖与近重复风险可以同时进入采样决策。 [DCLM §4.4、表 5](https://arxiv.org/html/2406.11794) · [FineWeb §3–4](https://arxiv.org/html/2406.17557) · [GLM-5 §2.2](https://arxiv.org/abs/2602.15763)

**改写改变同一来源的曝光方式。** Kimi K2 将知识文档分块后生成多种表达。其早期 checkpoint 的 SimpleQA 实验中，原文重复十轮为 23.76%，一次改写重复十轮为 27.39%，十种改写各读一次为 28.94%。这组消融支持在该条件下增加表达多样性。K2 的数学料借鉴 SwallowMath，把材料整理为学习笔记，并纳入高质量数学材料英译。Qwen3 则将类 PDF 图文识别结果交由 Qwen2.5 精修，用 Qwen2.5、Qwen2.5-Math 和 Qwen2.5-Coder 生成教材、问答、指令与代码。改写样本共享事实来源，父文档级曝光上限及父级留出有助于测量重复过拟合，并可沿谱系检查数字、实体和推导是否改变。 [Kimi K2 §2.2、表 1](https://arxiv.org/abs/2507.20534) · [SwallowMath](https://arxiv.org/abs/2505.02881) · [Qwen3 §3.1](https://arxiv.org/abs/2505.09388)

**在线协同蒸馏改变逐 token 监督。** Meta 明确披露 Maverick 在预训练时从 Behemoth 协同蒸馏，损失动态加权教师软目标与真实 token 硬目标，并对学生额外引入的数据补算教师前向。这与文本改写分别作用于训练目标和输入语料。Scout 是否使用相同配方、软硬目标的精确权重和逐阶段预算均 **未公开**。DeepSeek-V4.1-Flash 还把信息增益有限的合成及低质量机翻视作隐式重复；重叠文本与图文样本优先保留图文版，最终纯文本与多模态训练 token 约为 7:1。 [Meta，Pushing Llama to new sizes](https://ai.meta.com/blog/llama-4-multimodal-intelligence/) · [DeepSeek-V4.1-Flash §4.1](https://arxiv.org/abs/2609.19969)

## 三、分阶段配比、Mid-Training 与退火

令 $p_{j,d}$ 是阶段 $j$ 中领域 $d$ 的有效 token 采样占比，$D_j$ 是该段有效 token 消耗，则领域累计曝光量为

$$
E_d=\sum_j D_j p_{j,d}.
$$

相同的 $E_d$ 可以对应不同训练过程。末段的学习率决定新样本对参数的更新幅度，长度分布决定模型实际能见到的跨段依赖。对于固定有效 token 数 $D$ 和等长序列 $L$，稠密因果注意力的成对计算量随 $D L$ 增长。这解释了先用短窗吸收通用语料，再将长窗预算集中到真实长依赖的做法。稀疏注意力的开销还取决于索引、选块与内核调度。 [Llama 3 §3.4](https://arxiv.org/abs/2407.21783) · [MiniMax Sparse Attention §3–5](https://arxiv.org/abs/2606.13392)

| 模型 | 阶段及调度 | 口径与效果 |
| --- | --- | --- |
| Llama 3 405B | 初期 4,096→8,192；长窗阶段用约 800B token 分六档扩到 128K；末段维持 128K，高质数据上采样、学习率线性归零，再平均 checkpoints | 官方 §3.4.3 写明最后 **40M tokens**。以报告的 token 数计量。 [Llama 3 §3.4.1–3.4.3](https://arxiv.org/abs/2407.21783) |
| Qwen3 | S1 超过 30T、4,096，强化语言和世界知识；S2 约 5T、4,096，提高 STEM、代码及合成推理并加速学习率衰减；S3 数千亿、32,768 | S3 按长度抽样，75% 在 16,384–32,768，25% 在 4,096–16,384。36T 为报告总体口径，各阶段为近似数。32K→256K→1M 是跨版本窗口演进，后两项分别见 Next 的原生窗口与推理扩展。 [Qwen3 §3.1–3.2](https://arxiv.org/abs/2505.09388) · [Qwen3-Next 模型卡](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct) |
| GLM-5 | 32K/1T → 128K/500B → 200K/50B；后段提升长文本与代理轨迹权重 | 将 Issue、PR、提交 diff、仓库代码和检索到的相关文件拼入序列。约 1000 万 Issue–PR 对与过滤后约 160B 唯一 token 分别计量配对规模与语料存量。 [GLM-5 §2.2–2.3](https://arxiv.org/abs/2602.15763) |
| MiniMax-M2 → M3 | M2 衰减段 8K→32K→192K；M3 从第一步使用图文视频混合训练，全层 MSA 支持 1M | MSA 以 128 token 为块，典型 top-16 主注意力选块，对应最多 2,048 个选中位置。M3 达到 1M 的训练排程、混合长度分布和退火预算 **未公开**。 [M2，Pre-Training](https://arxiv.org/abs/2605.26494) · [MSA §3](https://arxiv.org/abs/2606.13392) · [M3 模型卡](https://huggingface.co/MiniMaxAI/MiniMax-M3) |
| DeepSeek-V4.1-Flash | 64K 稀疏注意力起步，累计 34T 扩至 1M，整段 45T | 联合预取与样本分配降低跨阶段重叠，确定性切分超长文档以平衡 shard 和训练步。 [V4.1-Flash §4.2.2](https://arxiv.org/abs/2609.19969) |

GLM-5 的 Issue–PR 拼接提供可追踪的跨文件因果线索，Llama 3 的末段退火同时改变学习率与高质量来源曝光，MiniMax MSA 与 DeepSeek 稀疏注意力则控制长窗的算力开销。评估这些改动时，可在等预算下分别比较短窗能力恢复、长窗检索、多文件依赖与单位 token 墙钟时间。 [Llama 3 §3.4.2–3.4.3](https://arxiv.org/abs/2407.21783) · [GLM-5 §2.3](https://arxiv.org/abs/2602.15763) · [MiniMax Sparse Attention §5](https://arxiv.org/abs/2606.13392)

## 四、Scaling Laws 与矩阵级优化

**训练预算与部署预算。** Chinchilla 用损失模型 $\mathcal{L}(N,D)=E+A N^{-\alpha}+B D^{-\beta}$ 拟合参数数 $N$ 和训练 token 数 $D$ 的收益。在稠密模型训练近似 $C\simeq 6ND$ 下，代入 $D=C/(6N)$ 并令导数为零，有

$$
\alpha A N^{-\alpha}=\beta B D^{-\beta},
\qquad
N\propto C^{\beta/(\alpha+\beta)},\quad
D\propto C^{\alpha/(\alpha+\beta)}.
$$

Chinchilla 的实验结果支持二者随算力近似同步扩张。LLaMA 把推理需求纳入取舍，允许较小模型训练更久，以换取较低的长期部署成本。GPT-4 §3.1 报告用最多约最终算力 $1/10{,}000$ 的运行拟合内部代码集最终损失，§3.2 的 HumanEval 子集预测使用最多约 $1/1{,}000$ 的算力。两项数字对应不同估计目标，外推成立的范围取决于指标、模型族和训练配方。MoE、长窗与多模态训练需另算激活参数、路由通信和注意力等成本。 [Chinchilla §3](https://arxiv.org/abs/2203.15556) · [LLaMA §1](https://arxiv.org/abs/2302.13971) · [GPT-4 §3.1–3.2](https://arxiv.org/abs/2303.08774)

**Muon 改造的是矩阵动量的更新方向。** 给定矩阵动量 $M\in\mathbb{R}^{m\times n}$，若其秩为 $r$ 且截断到 $r$ 个非零奇异值的分解为 $U\Sigma V^\top$，极因子方向为 $UV^\top$。实现通常在归一化矩阵上用 Newton–Schulz 类多项式近似，随后应用 RMS 缩放、学习率与权重衰减。对由 $H$ 个头拼接的矩阵，张量布局从 $[H d_h,d_\mathrm{in}]$ 恢复为 $[H,d_h,d_\mathrm{in}]$。整体更新的行 Gram 矩阵含跨头块 $M_hM_j^\top$，每头分别近似极因子时仅使用 $M_hM_h^\top$。矩阵边界由此同时影响优化耦合、算子尺寸和分布式梯度聚合。 [Muon 参考实现](https://github.com/KellerJordan/Muon) · [Kimi K2 §2.1、算法 1](https://arxiv.org/abs/2507.20534) · [GLM-5 §2.1](https://arxiv.org/abs/2602.15763)

| 模型 | 变体与作用位置 | 公开证据 |
| --- | --- | --- |
| Kimi K2 | **MuonClip** 在矩阵更新后按头监控 attention logit，超阈值时缩放私有 Q/K content 投影和 Q rotary 投影，保留共享 rotary key | [Kimi K2 §2.1、算法 1](https://arxiv.org/abs/2507.20534) |
| GLM-5 | **Muon Split** 对 MLA 的 Q/K/V 上投影按头做极因子近似，缩小与 GQA-8 的性能差距 | [GLM-5 §2.1、表 1](https://arxiv.org/abs/2602.15763) |
| Kimi K3 | **Per-Head Muon** 以头为单位更新注意力矩阵，分布式实现配合 P2P 梯度拉取处理矩阵重组 | [Kimi K3，Per-Head Muon](https://arxiv.org/abs/2607.24653) |
| DeepSeek-V4.1-Flash | **Head-wise Muon** 用于 Query/Key；Engram embedding、token embedding 与预测头采用 **Sinkhorn-balanced momentum**，对动量更新做行列平衡；非矩阵参数采用 AdamW | [DeepSeek-V4.1-Flash §2.5](https://arxiv.org/abs/2609.19969) |
| Qwen3.8-Flash-Next | **Polar Express Muon** 用八步逐级系数提高有限步极因子逼近质量；**Canzona** 按矩阵近似计算量分配 DP 任务，经异步融合 All-to-All 恢复 TP 分片的逻辑矩阵，并保留 ZeRO-1 梯度通信重叠 | [Qwen3.8-Next §3.1–3.2](https://arxiv.org/abs/2608.30320) · [Polar Express](https://arxiv.org/abs/2505.16932) · [Canzona](https://arxiv.org/abs/2602.06079) |
| GPT-5/6 等闭源模型 | 优化器、训练数据配比、长窗训练课程和退火配方 **未公开** | [GPT 家族披露对照](/llms/models/gpt/evolution/) |

这几类改动分别作用于 logit、矩阵分块、谱逼近和数据并行负载。评估收益时需同时看等算力损失、尖峰与回滚记录、每步时间及通信占比。在开源训练配方中，论文可支持方法和消融结论，官方模型卡及配置可支持发布窗口与结构字段，参考实现可支持公开算子的行为。Transformers 适配和第三方复现的参数布局需要与相应官方报告逐项对照。 [Scaling Laws 与优化器专题](/llms/topics/pretraining/scaling-laws-and-optimizers/) · [预训练数据工程专题](/llms/topics/pretraining/data-curation-and-mixing/)
