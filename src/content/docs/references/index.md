---
title: 官方资料与论文索引
description: 七大模型家族及核心算法专题的一手官方技术报告、arXiv 论文、GitHub 仓库与 Hugging Face 权重汇总
---

> **资料检索日期**：`2026-12-03`  
> 本页面系统汇总本研究库中经过直接核验的七大模型家族官方技术报告、arXiv 论文、官方源代码仓库、Hugging Face `config.json` / 模型页面及基础设施参考文献。所有不可考闭源参数均已严格标注为 **`未公开`**。

## 1. 七大模型家族官方入口

| 模型家族 | 开发机构 | 官方 GitHub | 官方 Hugging Face | 官方博客 / 安全门户 |
| :--- | :--- | :--- | :--- | :--- |
| **DeepSeek** | 深度求索 | [deepseek-ai](https://github.com/deepseek-ai) | [deepseek-ai](https://huggingface.co/deepseek-ai) | [deepseek.com](https://www.deepseek.com/) |
| **Qwen** | 阿里巴巴 | [QwenLM](https://github.com/QwenLM) | [Qwen](https://huggingface.co/Qwen) | [qwen.ai](https://qwen.ai/) |
| **GLM** | 智谱 AI / Z.ai | [THUDM](https://github.com/THUDM) · [zai-org](https://github.com/zai-org) | [zai-org](https://huggingface.co/zai-org) | [z.ai](https://z.ai/) |
| **Kimi** | 月之暗面 | [MoonshotAI](https://github.com/MoonshotAI) | [moonshotai](https://huggingface.co/moonshotai) | [kimi.com](https://www.kimi.com/) |
| **MiniMax** | 稀宇科技 | [MiniMax-AI](https://github.com/MiniMax-AI) | [MiniMaxAI](https://huggingface.co/MiniMaxAI) | [minimax.io](https://www.minimax.io/) |
| **GPT** | OpenAI | [openai](https://github.com/openai) | [openai](https://huggingface.co/openai) | [openai.com](https://openai.com/) · [Safety Hub](https://deploymentsafety.openai.com/) |
| **Llama** | Meta AI / MSL | [meta-llama](https://github.com/meta-llama) | [meta-llama](https://huggingface.co/meta-llama) · [meta-models](https://huggingface.co/meta-models) | [ai.meta.com](https://ai.meta.com/) |

---

## 2. 按家族分类的核心论文、官方仓库与模型卡索引

### 2.1 DeepSeek（深度求索）
- **DeepSeek LLM / DeepSeekMoE**: [arXiv:2401.02954](https://arxiv.org/abs/2401.02954) · [arXiv:2401.06066](https://arxiv.org/abs/2401.06066)
- **DeepSeek-V2**: [arXiv:2405.04434](https://arxiv.org/abs/2405.04434) · [GitHub](https://github.com/deepseek-ai/DeepSeek-V2)
- **DeepSeek-V3**: [arXiv:2412.19437](https://arxiv.org/abs/2412.19437) · [GitHub](https://github.com/deepseek-ai/DeepSeek-V3) · [HF](https://huggingface.co/deepseek-ai/DeepSeek-V3)
- **DeepSeek-R1**: [arXiv:2501.12948](https://arxiv.org/abs/2501.12948) · [HF](https://huggingface.co/deepseek-ai/DeepSeek-R1)
- **DeepSeek-V3.2 / V4 / V4.1-Flash**: [arXiv:2512.02556](https://arxiv.org/abs/2512.02556) · [HF V4-Pro](https://huggingface.co/deepseek-ai/DeepSeek-V4) · [HF V4.1-Flash](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash)
- **基础设施**: [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM) · [DeepEP](https://github.com/deepseek-ai/DeepEP) · [DualPipe](https://github.com/deepseek-ai/DualPipe) · [FlashMLA](https://github.com/deepseek-ai/FlashMLA)

### 2.2 Qwen（阿里巴巴）
- **Qwen2.5 &amp; QwQ-32B**: [arXiv:2412.15115](https://arxiv.org/abs/2412.15115) · [Qwen2.5 HF](https://huggingface.co/Qwen/Qwen2.5-72B-Instruct) · [QwQ-32B HF](https://huggingface.co/Qwen/QwQ-32B)
- **Qwen3**: [arXiv:2505.09388](https://arxiv.org/abs/2505.09388) · [GitHub](https://github.com/QwenLM/Qwen3)
- **Qwen3-Next / Qwen3.5 / Qwen3.8 &amp; Qwen4**: [HF Qwen3-Next](https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct) · [HF Qwen3.5-397B](https://huggingface.co/Qwen/Qwen3.5-397B-A17B) · [HF Qwen3.8-2.4T](https://huggingface.co/Qwen/Qwen3.8-2.4T-A95B) · [Flash-Next (`2608.30320`)](https://arxiv.org/abs/2608.30320) *(注：闭源 `Qwen4-Max` 暂无公开独立技术报告)*

### 2.3 GLM（智谱 AI / Z.ai）
- **GLM-130B &amp; GLM-4**: [arXiv:2210.02414](https://arxiv.org/abs/2210.02414) · [arXiv:2406.12793](https://arxiv.org/abs/2406.12793)
- **GLM-4.5 / 4.7**: [arXiv:2508.06471](https://arxiv.org/abs/2508.06471) · [HF GLM-4.5](https://huggingface.co/zai-org/GLM-4.5)
- **GLM-5 / 5.3-Flash / 5.4**: [arXiv:2602.15763](https://arxiv.org/abs/2602.15763) · [GitHub slime](https://github.com/THUDM/slime) · [HF GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash) · [GLM-5.4 官方博客](https://z.ai/blog/glm-5.4)

### 2.4 Kimi（月之暗面）
- **Kimi k1.5 &amp; Kimi K2**: [arXiv:2501.12599](https://arxiv.org/abs/2501.12599) · [arXiv:2507.20534](https://arxiv.org/abs/2507.20534) · [checkpoint-engine](https://github.com/MoonshotAI/checkpoint-engine)
- **Kimi Linear &amp; K2.5**: [arXiv:2510.26692](https://arxiv.org/abs/2510.26692) · [arXiv:2602.02276](https://arxiv.org/abs/2602.02276)
- **AttnRes &amp; Kimi-K3 / K3.1-Pro**: [arXiv:2603.15031](https://arxiv.org/abs/2603.15031) · [arXiv:2607.24653](https://arxiv.org/abs/2607.24653) · [HF K3.1-Pro](https://huggingface.co/moonshotai/Kimi-K3.1-Pro) · [MoonEP](https://github.com/MoonshotAI/MoonEP)

### 2.5 MiniMax（稀宇科技）
- **MiniMax-01 &amp; MiniMax-M1 (CISPO)**: [arXiv:2501.08313](https://arxiv.org/abs/2501.08313) · [arXiv:2506.13585](https://arxiv.org/abs/2506.13585)
- **MiniMax-M2 / Forge &amp; MSA (M3/M3.1-Flash)**: [arXiv:2605.26494](https://arxiv.org/abs/2605.26494) · [arXiv:2606.13392](https://arxiv.org/abs/2606.13392) · [HF M3.1-Flash](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash)

### 2.6 GPT（OpenAI）
- **GPT-3 &amp; InstructGPT**: [arXiv:2005.14165](https://arxiv.org/abs/2005.14165) · [arXiv:2203.02155](https://arxiv.org/abs/2203.02155)
- **GPT-4 / GPT-4o / o1**: [arXiv:2303.08774](https://arxiv.org/abs/2303.08774) · [arXiv:2410.21276](https://arxiv.org/abs/2410.21276) · [arXiv:2412.16720](https://arxiv.org/abs/2412.16720) · [Deliberative Alignment (2412.16339)](https://arxiv.org/abs/2412.16339)
- **gpt-oss (120B / 20B · Apache 2.0)**: [arXiv:2508.10925](https://arxiv.org/abs/2508.10925) · [GitHub openai/gpt-oss](https://github.com/openai/gpt-oss) · [HF gpt-oss-120b](https://huggingface.co/openai/gpt-oss-120b)
- **GPT-5 ~ GPT-6.2 System Cards**: [Deployment Safety Hub](https://deploymentsafety.openai.com/) · [GPT-5](https://deploymentsafety.openai.com/gpt-5) · [GPT-6 Astra](https://deploymentsafety.openai.com/gpt-6-astra) · [GPT-6.2](https://deploymentsafety.openai.com/gpt-6-2-astra-sol)

### 2.7 Llama（Meta AI / MSL）
- **LLaMA-1 / Llama 2 / Llama 3 Herd**: [arXiv:2302.13971](https://arxiv.org/abs/2302.13971) · [arXiv:2307.09288](https://arxiv.org/abs/2307.09288) · [arXiv:2407.21783](https://arxiv.org/abs/2407.21783)
- **Llama 4 (Scout &amp; Maverick)**: [Meta AI Blog](https://ai.meta.com/blog/llama-4-multimodal-intelligence/) · [HF Scout](https://huggingface.co/meta-llama/Llama-4-Scout-17B-16E-Instruct) · [Attention Temp Tuning (2501.19399)](https://arxiv.org/abs/2501.19399)
- **Muse Glimmer-30B (Apache 2.0) &amp; DFlash**: [HF Muse-Glimmer-30B](https://huggingface.co/meta-models/Muse-Glimmer-30B) · [DFlash (2602.06036)](https://arxiv.org/abs/2602.06036)

---

## 3. 绘图规范与色彩图例

本站所有高精度 SVG 技术架构图、模块图与系统流程图采用统一语义配色：

| 语义模块 | 主色调 | 说明 |
| :--- | :--- | :--- |
| **Attention** | 蓝色 (`#2563EB`) | MHA、GQA、MLA、DSA、CSA、Lightning / KDA 等注意力计算 |
| **MLP / FFN** | 绿色 (`#16A34A`) | SwiGLU、Dense FFN、Feed-Forward 投影 |
| **MoE** | 紫色 (`#7C3AED`) | Routed Experts、Shared Experts、LatentMoE |
| **Router / Gate** | 橙色 (`#EA580C`) | Top-K 路由、Aux-Loss-Free 偏置、门控权重 |
| **Memory / State** | 青色 (`#0891B2`) | KV Cache、Latent Vector、Recurrent State |
| **Normalization / Residual** | 灰色 (`#475569`) | RMSNorm、QK-Norm、mHC、AttnRes |
| **GPU Communication** | 红色 (`#DC2626`) | All-to-All、AllReduce、DualPipe、序列并行通信 |
