已按模板完成 [11 节技术专题](/home/xzw/projects/llms_arch/src/content/docs/topics/infra/rl-training-infra.md)，并绘制、引用了 [Slime 异步 RL 数据流图](/home/xzw/projects/llms_arch/public/diagrams/topics/rl-training-infra.svg)。

正文推导了同卡同步与分池全异步架构的长尾气泡、通信量和显存成本，分析了 Slime 的多任务编排、TITO、双侧重要性采样掩码、DP 缓存亲和、PD 分离及 Heartbeat 容错，并用 verl 的 HybridFlow 做框架对照。

机制归属按本地报告标注。DSA 的 `torch.topk` 稳定性实验来自 GLM-5。DeepSeek-V4.1-Flash 披露了 DSpark、同卡分时异步调度，以及跨 checkpoint 拼接的 MoE Routing Replay。框架源码链接作为阅读入口，未逐文件核验。

Python 核验通过，SVG XML、图片引用、11 节标题和 7 个公式块均符合要求。未运行 `pnpm build`。