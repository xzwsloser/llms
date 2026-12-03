已完成 [11 节技术专题](/home/xzw/projects/llms_arch/src/content/docs/topics/architecture/transformer-fundamentals.md) 和[可点击放大的 SVG](/home/xzw/projects/llms_arch/public/diagrams/topics/transformer-fundamentals.svg)。专题包含三种归一化布局的梯度推导、Zero-Centered RMSNorm、SwiGLU 参数对齐与限幅、RoPE 长上下文扩展、Qwen3 QK-Norm，以及 Qwen3.8-Flash-Next 的多路残差读写。

按本地资料核对了两处实现细节。DeepSeek-V4 将 SwiGLU 线性支路夹紧到 `[-10,10]`，门支路只设上限 `10`。Qwen3.8-Flash-Next 的读门逐通道计算，写门则为每条支路计算一个随输入变化的标量。

Python 检查通过，覆盖 11 节结构、13 个公式块、美元符号、SVG XML 和图片引用。按要求跳过了 `pnpm build`。