已按模板的 11 节结构撰写[技术专题](/home/xzw/projects/llms_arch/src/content/docs/topics/posttraining/distillation-and-agentic-rl.md)，并绘制、嵌入了可点击查看的 [SVG 流程图](/home/xzw/projects/llms_arch/public/diagrams/topics/distillation-and-agentic-rl.svg)。

正文推导了离线序列蒸馏、反向 KL OPD 的局部梯度与完整轨迹梯度，以及多轮工具 RL 的 POMDP 轨迹概率和信用分配。Qwen3 §4.5 未公开 KL 方向，DeepSeek-V4.1 的实现细节则按报告披露范围标注。

Python 核验通过了 SVG XML、图片引用、11 节结构和全部 10 个公式块，也确认正文没有未转义的单美元符号。`pnpm build` 按要求未运行。