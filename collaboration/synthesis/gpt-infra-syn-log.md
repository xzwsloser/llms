已完成[跨家族 AI Infra 综合研究](/home/xzw/projects/llms_arch/src/content/docs/synthesis/ai-infra-evolution.md)，并嵌入可点击放大的[七大家族演进全景图](/home/xzw/projects/llms_arch/public/diagrams/synthesis/infra-evolution.svg)。正文对照四篇专题和七篇家族综述，覆盖训练并行与容错、低精度内核与 MoE 通信、分离式推理与投机解码，以及异步 RL。

正文按披露口径标明 GPT-3 的约 10K V100 为集群规模，MiniMax 的 NVFP4 / MXFP8 QAT 对应 M3.1-Flash，Llama 3.1 的 TorchSnapshot 归因来自本地家族报告。

按要求仅用 Python 校验。3 个独立公式块、49 处行内公式均通过检查，`math-inline` 出现 0 次，SVG XML 合法且七组配色齐全。`pnpm build` 未运行。