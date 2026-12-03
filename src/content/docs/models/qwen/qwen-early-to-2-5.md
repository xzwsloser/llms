---
title: "Qwen 早期演进（Qwen1 ~ Qwen2.5 & QwQ-32B）"
description: "从 Qwen1 到 Qwen2.5 与 QwQ-32B：GQA、QKV-Bias、ABF+YaRN+DCA 百万上下文、18T 超参缩放律与 RL 推理突破"
sidebar:
  order: 1
---

> **资料检索日期**：`2026-12-03`  
> **研究与核验状态**：已对照 `Qwen2.5 Technical Report` (arXiv:2412.15115)、`Qwen2.5-72B` 与 `QwQ-32B` 官方 `config.json`、`README.md` 及 `calc_params.py` 数值核验。

## 官方资料与源码索引

| 资料类型 | 说明 | 链接 |
| :--- | :--- | :--- |
| Qwen2.5 官方技术报告 | *Qwen2.5 Technical Report* (arXiv:2412.15115, 2024-12) | [arXiv:2412.15115](https://arxiv.org/abs/2412.15115) |
| QwQ-32B 官方博客与权重 | *QwQ-32B: Embracing the Power of Reinforcement Learning* (2025-03) | [Qwen Blog: QwQ-32B](https://qwenlm.github.io/blog/qwq-32b/) · [HF: QwQ-32B](https://huggingface.co/Qwen/QwQ-32B) |
| Qwen2.5 开源仓库与权重 | `QwenLM/Qwen2.5` &amp; `Qwen/Qwen2.5-72B` | [GitHub: Qwen2.5](https://github.com/QwenLM/Qwen2.5) · [HF: Qwen2.5-72B](https://huggingface.co/Qwen/Qwen2.5-72B) |
| 早期 MoE 与前置工作 | Qwen1.5-MoE (`A2.7B`)、Qwen2-57B-A14B、DCA (`arXiv:2402.17463`) | [HF: Qwen2-57B-A14B](https://huggingface.co/Qwen/Qwen2-57B-A14B) |

---

## 1. 模型概览与代际演进表

2023 年底至 2025 年初，Qwen 家族完成了 Dense 骨干标准化（RoPE + SwiGLU + Pre-RMSNorm + GQA + QKV-Bias）、细粒度 MoE 探索，以及向专用 RL 推理模型（QwQ-32B）的跃迁：

| 参数项 | Qwen1.5-MoE-A2.7B | Qwen2-57B-A14B | **Qwen2.5-72B** | **QwQ-32B** |
| :--- | :---: | :---: | :---: | :---: |
| 发布时间 | 2024-03 | 2024-06 | **2024-09 / 报告 12** | **2025-03** |
| 模型类型 | Fine-grained MoE | Fine-grained MoE | **Dense (GQA-8)** | **Reasoning Dense (GQA-5)** |
| 总参数量 (`calc_params.py`) | `14.3 B` | `57.4 B` | **`72.705 B`** | **`32.763 B`** |
| 单 Token 激活参数 | `2.7 B` | `14.1 B` | **`72.705 B`** | **`32.763 B`** |
| 模型层数 (`L`) | `24` | `28` | **`80`** | **`64`** |
| Hidden Size (`d`) | `2048` | `3584` | **`8192`** | **`5120`** |
| FFN Intermediate Size | `moe_inter = 1408` | `moe_inter = 2560` | **`29,568`** | **`27,648`** |
| Attention Heads (`Q / KV`) | `16 / 16` | `28 / 4` (GQA) | **`64 / 8`** (GQA, `d_h=128`) | **`40 / 8`** (GQA, `d_h=128`) |
| Experts (`路由 + 共享 / Top-K`) | `60 + shared(5632) / top-4` | `64 + shared(20480) / top-8` | — | — |
| Context Length | `32K` | `64K` | `128K`（Turbo 版至 **1M**） | `128K`（>8K 需启 YaRN） |
| Vocabulary Size | `151,936` | `151,936` | **`152,064`** | **`152,064`** |
| 预训练 Token 数 | `—` | `7 T` (Qwen2 系列) | **`18 T`** | 沿用 `Qwen2.5-32B` 底座 |
| BF16 KV Cache / Token | — | — | **`320.00 KiB`** | **`256.00 KiB`** |

---

## 2. 模型架构与关键演进（§2）

1. **Tokenizer 演化与控制词元扩展**：Qwen1–Qwen2.5 统一沿用基于 151,643 常规 token 的 BBPE 词表（Padded 到 `152,064`，对齐 Tensor Core 分块）；Qwen2.5 将专用控制 token 由 `3` 个扩至 `22` 个，原生内置 Tool Calling 接口。
2. **GQA + Attention QKV-Bias**：保留 **QKV-Bias**（起源于 `Su, 2023`，官方发现可增强长度外推稳定性），`output_proj` 无 Bias；`Qwen2.5-72B` 以 `64 Q / 8 KV`（8:1 压缩）平衡多头容量与 KV 显存。
3. **Qwen1.5/2/2.5-MoE 架构（§2）**：采用与 DeepSeekMoE 同源的**细粒度专家切分 + 共享专家隔离**：在 `Qwen2-57B-A14B` 中设置 `64` 个路由专家（`top-8`）加 1 个等效 8 专家宽度的大共享专家（`shared_expert_intermediate_size = 20480 = 8 × 2560`）。
4. **长上下文三件套：ABF + YaRN + DCA（§3.3）**：预训练末期利用 **ABF**（Adjusted Base Frequency）将 RoPE 基频从 `10,000` 拉高至 `1,000,000`（`Qwen2.5-Turbo` 渐进训到 `262,144` tokens，RoPE $\theta = 10^7$）；推理期联用 **YaRN**（频率分带插值）与 **Dual Chunk Attention (DCA)** 实现 $4\times$ 外推（普通版至 `128K`，Turbo 版至 **`1M`**）。

---

## 3. 参数量与模型规模

运行 `calc_params.py` 对官方 `config.json` 的核验明细：

| 模块 | Qwen2.5-72B (`80L, d=8192`) | QwQ-32B (`64L, d=5120`) |
| :--- | :---: | :---: |
| Token Embedding + LM Head (`152064 × d`) | `2.491 B` | `1.557 B` |
| Attention 全部（GQA + QKV-Bias 忽略微项） | `12.080 B` | `4.027 B` |
| SwiGLU FFN 全部 (`3 × d × inter`) | `58.133 B`（`79.96%`） | `27.179 B`（`82.96%`） |
| **总参数 / 激活参数** | **`72.705 B` / `72.705 B`** | **`32.763 B` / `32.763 B`** |
| **BF16 KV Cache / Token** | **`327,680 B` (`320.00 KiB`)** | **`262,144 B` (`256.00 KiB`)** |

---

## 4. 预训练（18T 语料与超参缩放律 §3）

- **18T 高质量语料四重升级（§3.1）**：由 Qwen2 的 `7T` 翻倍至 **`18T`** tokens：
  1. 用 `Qwen2-Instruct` 对全网语料做多维质量打分筛选；
  2. 直接融入 `Qwen2.5-Math` 与 `Qwen2.5-Coder` 专精预训练语料；
  3. 用 `Qwen2-72B-Instruct` 与 `Qwen2-Math-72B-Instruct` 合成大量数学/代码/知识数据并经 `Qwen2-Math-RM-72B` 严格过滤；
  4. 领域配比平衡：降采样过剩的电商/娱乐/模板网页，上采样科技、学术与工程语料。
- **超参缩放律（§3.2）**：在 `44M–14B` 稠密与 `44M–1B` 激活 MoE 代理模型上系统拟合最优学习率 $\mu_{\text{opt}}(N, D)$ 与 Batch Size $B_{\text{opt}}(N, D)$，直接指导 `72B` 与 MoE API 版（Turbo / Plus）的超参设定与性能对齐。
- **防泄漏去污（§5）**：任意训练样本与测试集的最长公共子序列满足 $|\text{LCS}| \ge 13$ 且占比 $\ge 0.6$ 即整段剔除。

---

## 5. 后训练演进：Qwen2.5 双阶段对齐 → QwQ-32B 大规模 RL（§4 &amp; QwQ Blog）

### 5.1 Qwen2.5 三步后训练流水线（§4.1–§4.3）

1. **百万级 SFT（>1M 样本，2 epochs，`32K` 上下文）**：涵盖最高 `8K` 长响应生成（反翻译构建）、代码沙盒单测验证（近 40 门语言）、70K 多步逻辑题与结构化表格数据；LR 从 `7e-6` 退火至 `7e-7`。
2. **Offline RL（~150K DPO 对）**：在数学/代码/指令遵循等强客观领域利用执行反馈和规则重采样构建正负对比对，运行 1 epoch DPO（Online Merging Optimizer，LR `7e-7`）。
3. **Online RL（GRPO，8 样本/组，Batch `2,048`）**：利用按人类 6 大准则训练的 RM 打分；**动态课程采样策略——按 RM 评分方差降序优先训练高分歧查询**，最大化策略梯度信噪比。

### 5.2 QwQ-32B：32B 稠密模型上的大规模 RL 跃迁

基于 `Qwen2.5-32B`（`64L`），阿里先于 2024-11 发布 `QwQ-32B-Preview`，再于 **2025-03 推出正式版 QwQ-32B**：
- 通过多阶段强化学习（先用数学结果校验器与代码沙盒执行器跑大规模 RL 激发长 `<think>` 推理，再补充通用指令遵循/Agent 工具使用/人类偏好对齐 RL 防止推理过拟合），`QwQ-32B` 在仅 **32.76 B** 参数下即在 MATH-500 (`98.0%`)、AIME'24 (`79.5%`)、LiveCodeBench (`62.7%`)、Codeforces (`1982 Elo`) 上全面比肩甚至反超体量达 671B 的 `DeepSeek-R1` 同期早段指标与 `o1-mini`（`Qwen3` 论文 Table 13）。
- 这一实践直接为随后 **Qwen3** 将“思考/非思考双模式”与“强教师向弱学生蒸馏”合二为一奠定了全部方法学基石。

---

## 6. AI Infra

- **长上下文渐进阶段训练（§3.3）**：`Qwen2.5-Turbo` 按 `32K → 65K → 131K → 262K` 四段逐级扩容，每阶段保持 **`40%` 当前最大长度 + `60%` 短序列**混训，防止长文本微调破坏短程能力。
- **推理部署**：广泛支持 vLLM/SGLang 静态与动态 YaRN 扩展；注意官方明确提示 vLLM 早期静态 YaRN 会恒定缩放全长度旋转角从而轻度影响短文本精度，故建议按需挂载 `rope_scaling`（`QwQ-32B README`）。
