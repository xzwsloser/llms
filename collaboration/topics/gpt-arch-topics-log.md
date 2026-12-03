已按模板的 11 节结构写完三篇中文技术专题，每篇均包含公式推导、张量维度、复杂度分析、代码实现和 SVG 流程图。

- [attention-evolution.md](/home/xzw/projects/llms_arch/src/content/docs/topics/architecture/attention-evolution.md) 推导 MHA、MQA、GQA 的 KV 头共享与 MLA 的矩阵吸收，比较 DSA、CSA/HCA 和 CSA2 的索引开销、因果边界及跨层缓存复用。标题保留了 MSA，正文标明所核验的 DeepSeek 报告采用的正式名称。
- [moe-and-deepseekmoe.md](/home/xzw/projects/llms_arch/src/content/docs/topics/architecture/moe-and-deepseekmoe.md) 对比 GShard、Switch、DeepSeekMoE 的路由与容量机制，推导均衡损失的梯度和 Aux-Loss-Free 的偏置更新，并区分训练时的专家并行通信与官方推理源码中的归并方式。
- [residual-and-mtp.md](/home/xzw/projects/llms_arch/src/content/docs/topics/architecture/residual-and-mtp.md) 核对 DeepSeek-V3 MTP 的 token 对齐与因果性，推导 DeepSeek-V4 mHC 的双随机约束、Sinkhorn-Knopp 迭代和纯残差路径的范数界，并分析残差缩放与循环权重复用。

三个文件的 `title`、`description` 和章节结构均通过自检。18 个 `$$` 公式块均独占一行、前后留空行，无游离美元符号。站点构建成功，逐页确认全部公式均由 KaTeX 渲染，SVG 路径正确。