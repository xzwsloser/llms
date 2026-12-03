已完成 [gpt-oss 技术报告](/home/xzw/projects/llms_arch/src/content/docs/models/gpt/gpt-oss.md) 与 [SVG 架构图](/home/xzw/projects/llms_arch/public/diagrams/gpt/gpt-oss-arch.svg)。报告包含六个章节，逐项核算了两款模型的参数量与 BF16 KV Cache，并区分了 OpenAI 官方参考实现和 Hugging Face Transformers 适配。

报告将 FlashAttention 的训练版本和具体 QAT 配方标为「未公开」，并注明滑窗与全局层均使用 YaRN。

Python 核验通过，共 6 个独立公式块、62 个行内公式、0 处 `math-inline`，SVG XML 合法。按要求未运行 `pnpm build`。