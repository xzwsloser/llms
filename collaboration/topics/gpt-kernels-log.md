已按模板的 11 节结构完成[技术专题](/home/xzw/projects/llms_arch/src/content/docs/topics/infra/attention-and-inference-kernels.md)和[可点击放大的 SVG 全景图](/home/xzw/projects/llms_arch/public/diagrams/topics/attention-and-inference-kernels.svg)。资料检索日期为 `2026-12-03`。

专题给出了在线 Softmax 的分块递推、PD 交接的链路时延模型，以及投机采样的分布一致性证明和每 token 的 HBM 流量模型。文中将 KV 浪费低于 4% 标为 vLLM 的实践观察，并按公开资料分别说明 DeepSeek-V3、GLM-5 和 Kimi K3 的部署场景。

Python 核验通过，11 节与模板一致，11 个独立公式块及 94 个行内公式的分隔符符合要求，`math-inline` 为零，SVG XML 和 Markdown 引用均有效。未运行 `pnpm build`。