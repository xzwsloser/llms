# 研究计划与模型清单 (Research Plan & Model Inventory)

> 检索基准日期：`2026-12-03`。所有型号均经过实时网络检索核验；若后续研究发现某型号细节未公开或存在官方修订，将在对应报告及 `docs/progress.md` 中如实更新。

## 1. 七大模型家族研究清单（按时间顺序）

### 1.1 DeepSeek（深度求索）
| 阶段/型号 | 发布时间 | 架构类型 | 核心技术创新 | 官方资料/状态 |
| :--- | :--- | :--- | :--- | :--- |
| DeepSeek LLM (7B/67B) & DeepSeekMoE (16B) | 2024-01 | Dense / 细粒度 MoE | 细粒度专家分割 + 共享专家隔离 | 开源 / arXiv:2401.02954, 2401.06066 |
| **DeepSeek-V2** | 2024-05 | MoE (236B / 21B active) | 首创 MLA（多头潜在注意力）与 DeepSeekMoE 规模化 | 开源 / arXiv:2405.04434 |
| **DeepSeek-V3** *(质量示范)* | 2024-12 | MoE (671B / 37B active) | MLA + Aux-Loss-Free 负载均衡 + MTP + FP8 细粒度量化 + DualPipe | 开源 / arXiv:2412.19437 |
| **DeepSeek-R1** | 2025-01 | MoE (671B / 37B active) | R1-Zero 纯 RL 涌现推理、GRPO、四阶段后训练与蒸馏小模型 | 开源 / arXiv:2501.12948 |
| **DeepSeek-V3.2** (含 V3.2-Exp / Speciale) | 2025-12 | MoE (671B / 37B active) | DeepSeek Sparse Attention (DSA) + Lightning Indexer + Agentic RL | 开源 / arXiv:2512.02556 等 |
| **DeepSeek-V4** (Pro 1.6T/49B & Flash 284B/13B) | 2026-04 | MoE (1M Context) | CSA + HCA 混合注意力、mHC 流形约束超连接、Muon 优化器、DSpark | 开源 / HF & 技术报告 |
| **DeepSeek-V4.1-Flash** | 2026-09 | 原生多模态 CED MoE (552B) | 20+20 因果编码器-解码器、CSA2、FP4 E2M1 KV Cache + SWA Bounded Replay | 开源 / HF `DeepSeek-V4.1-Flash` |

### 1.2 Qwen（阿里巴巴）
| 阶段/型号 | 发布时间 | 架构类型 | 核心技术创新 | 官方资料/状态 |
| :--- | :--- | :--- | :--- | :--- |
| Qwen1 / 1.5 / 2 / 2.5 & QwQ-32B | 2023-08 ~ 2025-03 | Dense (0.5B–72B) & MoE | QKV Bias、GQA、YaRN/DCA 长上下文、18T Token 预训练、QwQ RL 推理 | 开源 / 技术报告与 HF |
| **Qwen3** (235B-A22B / 30B-A3B / 0.6B–32B) | 2025-04 | Dense & MoE | QK-Norm、36T 三阶段预训练、单模型混合思考模式、强弱蒸馏、GSPO | 开源 / arXiv:2505.09388 |
| **Qwen3-Next** (80B-A3B) | 2025-09 | 混合线性注意力 MoE | 3:1 Gated DeltaNet + Gated Attention、512 极细粒度专家 (10+1)、Zero-Centered RMSNorm、原生 MTP | 开源 / Qwen 官方博客 & HF |
| **Qwen3.5** (397B-A17B 等) | 2026-02 | 原生多模态混合架构 MoE | 早融合原生多模态、稀疏 MoE + 线性注意力混合、Agentic RL | 开源 / Qwen 官方发布 |
| **Qwen3.8 & Qwen4-Max** | 2026-08 ~ 2026-11 | 2.4T MoE (71B active) | 新一代 Qwen4 架构、1M 上下文、默认深度思考（闭源部分标注未公开） | 闭源旗舰 + 部分开源 |

### 1.3 GLM（智谱 / Z.ai）
| 阶段/型号 | 发布时间 | 架构类型 | 核心技术创新 | 官方资料/状态 |
| :--- | :--- | :--- | :--- | :--- |
| GLM / GLM-130B / ChatGLM / GLM-4 | 2021 ~ 2025-04 | 编码-自回归 / Dense | 自回归填空、DeepNorm、2D RoPE、LongAlign、All Tools | 开源 / arXiv:2103.10360, 2210.02414 |
| **GLM-4.5 / 4.6 / 4.7** (含 Air / Flash) | 2025-07 ~ 2026-01 | Deep-Narrow MoE (355B/32B 等) | 深窄 MoE、Loss-Free 路由、MTP、保留思考与轮次思考控制 | 开源 / arXiv:2508.06471 |
| **GLM-5 & GLM-5.1/5.2/5.3** (含 5.3-Flash) | 2026-02 ~ 2026-08 | MoE (744B/40B; 5.3-Flash 320B/18B) | 集成 DSA、`slime` 异步 RL、5.3-Flash 稀疏+线性混合+mHC | 开源(部分自定义许可) / arXiv:2602.15763 |
| **GLM-5.4** | 2026-11 | Loop Transformer | 迭代复用网络层实现深层推理计算扩展、广义编程与多模态（未披露参数标注未公开） | 官方发布 / Z.ai 文档 |

### 1.4 Kimi（月之暗面）
| 阶段/型号 | 发布时间 | 架构类型 | 核心技术创新 | 官方资料/状态 |
| :--- | :--- | :--- | :--- | :--- |
| **Kimi k1.5** | 2025-01 | 多模态推理模型 | 长上下文 RL Scaling、Online Mirror Descent、long2short 长度惩罚 | 技术报告 / arXiv:2501.12599 |
| **Kimi K2** | 2025-07 | MoE (1T / 32B active) | MuonClip 优化器 (QK-Clip) 15.5T 零 Spike 训练、合成工具调用轨迹、Rubric RL | 开源 / arXiv:2507.20534 |
| **Kimi Linear** (48B / 3B active) | 2025-10 | 3:1 混合线性注意力 MoE | Kimi Delta Attention (KDA) 细粒度通道衰减门控 + Chunkwise WY 并行 + MLA | 开源 / arXiv:2510.26692 |
| **Kimi K2.5 / K2.6 & Kimi K3 / K3.1 Pro** | 2026-01 ~ 2026-下半年 | 原生多模态 MoE (1T/32B -> 2.8T/104B) | MoonViT、Agent Swarm (100→300 并行子代理)、AttnRes 注意力残差、Stable LatentMoE | 开源 / HF & 技术报告 |

### 1.5 MiniMax（稀宇科技）
| 阶段/型号 | 发布时间 | 架构类型 | 核心技术创新 | 官方资料/状态 |
| :--- | :--- | :--- | :--- | :--- |
| **MiniMax-01** | 2025-01 | 7:1 混合线性注意力 MoE (456B/45.9B) | Lightning Attention + Softmax 混合、4M 上下文、LASP+ 序列并行、Varlen Ring | 开源 / arXiv:2501.08313 |
| **MiniMax-M1** (40k/80k) | 2025-06 | 混合线性注意力推理 MoE | CISPO 截断重要性权重 RL 算法、FP32 输出头精度修复、1M 上下文 RL | 开源 / arXiv:2506.13585 |
| **MiniMax-M2 / M2.1 / M2.5 / M2.7** | 2025-10 ~ 2026-03 | 高效 MoE (230B/10B) | 交错思考 (Interleaved Thinking)、Forge RL、递归自我改进探索 | 开源 / 官方发布 |
| **MiniMax-M3 & M3.1 Flash** | 2026-06 ~ 2026-10 | 稀疏注意力 MoE (428B/23B) | MiniMax Sparse Attention (MSA)、1M 上下文、MaxProof 证明框架、可调思考深度 | 开源 / 官方发布与 HF |

### 1.6 GPT（OpenAI）
| 阶段/型号 | 发布时间 | 架构类型 | 核心技术创新 | 信息披露口径 |
| :--- | :--- | :--- | :--- | :--- |
| GPT-1 / GPT-2 / GPT-3 / InstructGPT | 2018 ~ 2022 | Dense Decoder-Only | 无监督预训练、Pre-LN、Scaling Laws、In-Context Learning、RLHF/PPO | 论文公开核心细节 |
| GPT-4 / GPT-4o / GPT-4.5 | 2023-03 ~ 2025-02 | 闭源多模态 | 可预测 Scaling、原生全模态端到端 I/O、超大规模无监督预训练 | 架构/参数**未公开** |
| **o1 / o3-mini / o3 / o4-mini** | 2024-09 ~ 2025-06 | 闭源推理模型 | Test-Time Compute Scaling、Deliberative Alignment、思考链内原生工具调用 | 算法机制部分公开，架构**未公开** |
| **gpt-oss (120B / 20B)** | 2025-08 | 开源 MoE (117B/5.1B, 21B/3.6B) | 交替带状滑动窗口/全注意力、Attention Sinks、带截断 SwiGLU、原生 MXFP4 | **完全开源**（可逐行分析源码） |
| **GPT-5 & GPT-6 (Astra / Sol / Luna)** | 2025-08 ~ 2026-11 | 闭源统一路由器/多层级模型 | 系统级推理路由、Reasoning Effort 分档、智能 UI 与多模态代理能力 | 仅引用 System Card 与官方博客，内部参数**未公开** |

### 1.7 Llama（Meta）
| 阶段/型号 | 发布时间 | 架构类型 | 核心技术创新 | 官方资料/状态 |
| :--- | :--- | :--- | :--- | :--- |
| LLaMA 1 & Llama 2 | 2023-02 ~ 2023-07 | Dense (7B–70B) | Pre-RMSNorm、SwiGLU、RoPE、GQA、Ghost Attention、大规模 RLHF | 开源 / arXiv:2302.13971, 2307.09288 |
| **Llama 3 / 3.1 / 3.2 / 3.3** | 2024-04 ~ 2024-12 | Dense (1B–405B) | 15T 数据、128K 上下文、4D 并行 (16K H100)、多轮拒绝采样+DPO | 开源 / arXiv:2407.21783 |
| **Llama 4 (Scout / Maverick / Behemoth)** | 2025-04 | 原生多模态 MoE (109B/17B, 400B/17B) | iRoPE (交错局部+NoPE+温度缩放)、10M 上下文、早融合多模态、MetaP、Behemoth 蒸馏 | 开源(Scout/Maverick) / Meta AI 博客 |

---

## 2. 核心算法专题清单
- **模型架构**：Transformer 基础组件演化；Attention 演进 (MHA→GQA→MLA→DSA/CSA/MSA)；线性注意力与混合架构 (DeltaNet→Gated DeltaNet→KDA→Mamba/Hybrid)；MoE 演进 (DeepSeekMoE→Aux-Loss-Free→LatentMoE)；残差连接与多 Token 预测 (MTP / mHC / AttnRes / Loop Transformer)。
- **预训练**：Scaling Laws 与优化器演进 (Chinchilla / MuP / Muon / MuonClip)；数据清洗、配比与课程/合成训练。
- **后训练**：RLHF / PPO / DPO 与审议式对齐；推理 RL 算法演进 (RLVR / GRPO / Dr. GRPO / DAPO / GSPO / CISPO)；蒸馏、Agentic RL 与自我改进。
- **AI Infra**：分布式并行与显存优化 (DP/TP/PP/EP/CP/ZeRO/FSDP/LASP+)；MoE 通信重叠与低精度 (FP8/MXFP4/DeepEP/DualPipe)；注意力与推理内核 (FlashAttention/PagedAttention/KV 压缩/PD 分离/投机采样)；异步 RL 训练基础设施 (`slime`/verl)。

## 3. 家族演进总结 & 五大综合研究文章
- 七篇家族演进总结（随对应家族收官同步完成）；
- 五篇跨家族综合研究：《现代大语言模型架构演进史》《大语言模型预训练与数据策略演进》《大语言模型后训练与强化学习演进》《大语言模型 AI Infra 技术演进》《主流大语言模型技术路线横向对比》。
