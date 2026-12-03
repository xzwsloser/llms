已按模板完成 [11 节技术专题](/home/xzw/projects/llms_arch/src/content/docs/topics/architecture/linear-attention-and-hybrid.md)，并嵌入可点击放大的 [SVG 流程图](/home/xzw/projects/llms_arch/public/diagrams/topics/linear-attention-and-hybrid.svg)。

正文推导了核化线性递推、DeltaNet 误差擦除、GDN 标量衰减、KDA 对角遗忘与 DPLR/UT 分块求解，以及 Mamba-2 的 SSD。文中将约 100% 的提速限定为论文中 KDA 相对通用 DPLR 的算子测速，并逐一核对了 Kimi、MiniMax、Qwen 和 GLM 的层排布与位置编码。

Python 已通过 SVG XML、引用路径、11 节结构及 19 个公式块的格式检查。按要求未运行 `pnpm build`。