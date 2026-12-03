已按模板的 11 节结构写完两篇简体中文专题。

- [《推理强化学习算法演进》](/home/xzw/projects/llms_arch/src/content/docs/topics/posttraining/reasoning-rl-algorithms.md) 从 RLVR 的奖励目标推导到 GRPO、Dr. GRPO、DAPO、GSPO 和 CISPO，比较了长度与难度偏差、组内梯度方差、裁剪后的梯度，以及动态补采成本，并给出统一的损失伪代码。
- [《MoE 低精度计算与通信重叠》](/home/xzw/projects/llms_arch/src/content/docs/topics/infra/moe-fp8-and-comm-overlap.md) 结合 DeepSeek-V3 训练报告和官方推理内核，拆解 FP8 分组量化、MXFP4、Hopper 约 14 位内部累加与 FP32 晋升，并推导 Grouped GEMM、DeepEP 通信量和 DualPipe 空泡公式。

新增两张带张量形状和来源的 SVG 流程图。[推理 RL 流程](/home/xzw/projects/llms_arch/public/diagrams/topics/reasoning-rl-flow.svg) · [MoE 专家并行流程](/home/xzw/projects/llms_arch/public/diagrams/topics/moe-ep-flow.svg)

已核验两篇的 `title`、`description`、11 节标题及全部 25 个独立公式块。公式定界符均独占一行，公式块前后留有空行，KaTeX 渲染和 SVG 引用均通过。`pnpm build` 遇到只读缓存锁，改用仓库已安装的 Astro 完成静态构建。GPU 数值与吞吐未实测。