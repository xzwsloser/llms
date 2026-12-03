---
title: 官方资料与论文索引
description: 七大模型家族及核心算法专题的一手官方技术报告、arXiv 论文、GitHub 仓库与 Hugging Face 权重汇总
---

> **资料检索日期**：`2026-12-03`  
> 本页面持续汇总研究过程中经过直接核验的官方资料链接。

## 1. 模型家族官方入口

| 模型家族 | 开发机构 | 官方 GitHub | 官方 Hugging Face | 官方博客 / 平台 |
| :--- | :--- | :--- | :--- | :--- |
| **DeepSeek** | 深度求索 | [deepseek-ai](https://github.com/deepseek-ai) | [deepseek-ai](https://huggingface.co/deepseek-ai) | [deepseek.com](https://www.deepseek.com/) |
| **Qwen** | 阿里巴巴 | [QwenLM](https://github.com/QwenLM) | [Qwen](https://huggingface.co/Qwen) | [qwen.ai](https://qwen.ai/) |
| **GLM** | 智谱 AI / Z.ai | [THUDM](https://github.com/THUDM) · [zai-org](https://github.com/zai-org) | [zai-org](https://huggingface.co/zai-org) | [z.ai](https://z.ai/) |
| **Kimi** | 月之暗面 | [MoonshotAI](https://github.com/MoonshotAI) | [moonshotai](https://huggingface.co/moonshotai) | [kimi.com](https://www.kimi.com/) |
| **MiniMax** | 稀宇科技 | [MiniMax-AI](https://github.com/MiniMax-AI) | [MiniMaxAI](https://huggingface.co/MiniMaxAI) | [minimax.io](https://www.minimax.io/) |
| **GPT** | OpenAI | [openai](https://github.com/openai) | [openai](https://huggingface.co/openai) | [openai.com](https://openai.com/) · [Safety Hub](https://deploymentsafety.openai.com/) |
| **Llama** | Meta AI | [meta-llama](https://github.com/meta-llama) | [meta-llama](https://huggingface.co/meta-llama) | [ai.meta.com](https://ai.meta.com/) |

## 2. 绘图规范与色彩图例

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
