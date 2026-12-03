已完成[预训练与数据策略综合研究](/home/xzw/projects/llms_arch/src/content/docs/synthesis/pretraining-data-evolution.md)和[七大家族演进路线图](/home/xzw/projects/llms_arch/public/diagrams/synthesis/pretraining-evolution.svg)。

综合文按原始出处采用 **Llama 3 最后 40M tokens 退火**的口径，将 Behemoth 协同蒸馏明确归于 Maverick，并区分 Qwen3 的 32K 训练阶段、Qwen3-Next 的 256K 原生窗口和约 1M 推理扩展。45T 标为 DeepSeek-V4.1-Flash 的整段预训练消耗。

Python 核验通过，共 3 个块公式、28 个行内公式，`math-inline` 零处，SVG XML 合法。未运行 `pnpm build`。