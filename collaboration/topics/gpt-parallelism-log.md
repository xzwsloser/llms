已完成 [11 节技术专题](/home/xzw/projects/llms_arch/src/content/docs/topics/infra/parallelism-and-zero.md) 和 [可点击放大的 5D 并行 SVG](/home/xzw/projects/llms_arch/public/diagrams/topics/parallelism-and-zero.svg)。文章从混合精度 AdamW 的逐字节账本出发，推导了 ZeRO 通信、TP/SP 布局转换、PP 气泡率以及 CP、EP 的通信量，并对照了 Megatron-Core、PyTorch FSDP1/FSDP2 和 DeepSpeed 的源码入口。

文中明确了两个影响算账的口径。ZeRO 的 $2\Psi$、$3\Psi$ 是归一化传输元素数，换算成每卡实际发送字节时需计入数据类型和分片组大小。MiniMax-01 原报告使用 LASP+，文章另行推导了 LASP-2 的状态交换开销。

Python 核验通过，包含 11 节结构、11 个独立公式块、200 个行内公式、零 `math-inline`，以及 SVG 引用和 XML 合法性。按要求跳过了 `pnpm build`。