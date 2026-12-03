已按模板完成 11 节[技术专题](/home/xzw/projects/llms_arch/src/content/docs/topics/pretraining/scaling-laws-and-optimizers.md)，并绘制了可点击放大的 [SVG 流程图](/home/xzw/projects/llms_arch/public/diagrams/topics/scaling-laws-and-optimizers.svg)。

正文区分了 Kaplan 的经验最优前沿与有限数据损失曲线，推导了 Chinchilla 的解析最优点，以及推理预算和数据质量对最优分配的影响。优化器部分依据四份本地技术报告核对了 MuonClip、Muon Split、Polar Express 与 Canzona，以及 DeepSeek-V4.1-Flash 的分头更新范围。

Python 检查已通过，覆盖 SVG XML、图片路径、11 节结构及 11 个公式块的分隔符和空行。按要求跳过了 `pnpm build`。