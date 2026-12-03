**审查结论：不通过，修订后复审。** 主干架构和大部分维度与资料一致，但有四项影响发布的错误：参数脚本漏计路由校正偏置，逻辑参数量被写成 checkpoint 参数量，HF 的交叉熵路径被写成接有 MTP，以及现有站点产物直接显示 LaTeX 源码。

## 报告

| 位置 | 错误点与修改建议 |
|---|---|
| [L29–30、L140、L152–160]( /home/xzw/projects/llms_arch/src/content/docs/models/deepseek/deepseek-v3.md:152) | **精确参数量漏计路由校正偏置。** 官方 `Gate.__init__` L563–564 与 HF `MoEGate.__init__` L411–414 都定义了每层 256 个校正偏置。[`calc_params.py` L87–92](/home/xzw/projects/llms_arch/research/scripts/calc_params.py:87) 只计了门控矩阵，正文却写成已计入。补计后，单层 MoE 总量为 `11,320,164,608`，单层激活为 `398,196,992`，主体总量为 **`671,026,419,200`**。按全文计入整张 Embedding 矩阵的口径，激活量为 `37,552,297,472`。将该数字标为“按模块计数”，因为单 token 查表只访问一行。官方论文报 `37B`，权重说明另报 `36.7B`，两处官方数字应分别归因。 [官方权重说明](https://github.com/deepseek-ai/DeepSeek-V3/blob/main/README_WEIGHTS.md) |
| [L29、L121–122、L160](/home/xzw/projects/llms_arch/src/content/docs/models/deepseek/deepseek-v3.md:160) | **混用了去重后的模型参数与发布权重。** `682.64B` 是共享 Embedding 和输出投影只计一次时的结构估算。官方模型卡将 HF 发布权重标为 **685B（671B 主模型 + 14B MTP）**。按脚本现有 MTP 结构假设并补入该层 256 个校正偏置，去重结构估算为 `682,636,487,424`。L160 还应解释脚本 L114 额外计入的 `+7168` 输出侧 Norm，并为这个张量补上权重清单依据。 [官方模型卡](https://huggingface.co/deepseek-ai/DeepSeek-V3) |
| [L62–65](/home/xzw/projects/llms_arch/src/content/docs/models/deepseek/deepseek-v3.md:63) | **HF 与论文训练路径混淆。** HF `forward` L1613–1628 只执行全序列 LM Head 和可选的移位交叉熵，`noaux_tc` 在 L438 会断言处于推理模式。建议分三句写清：官方参考推理在投影前取末位，输出 `[B,129280]`。HF 适配输出 `[B,L,129280]` 并可计算主目标交叉熵。论文训练另有 \(D=1\) 的 MTP 目标。 |
| [L55、L78、L85–96](/home/xzw/projects/llms_arch/src/content/docs/models/deepseek/deepseek-v3.md:78) | **MLA 有三处需要改公式或口径。** ① \(T=\text{start\_pos}+L\) 是写入当前输入后的有效 KV 长度，历史长度为 `start_pos`。② L78 的点积漏了 Query 投影，且把 \(W^{UK}\) 放错了位置。应写为 \((c_t^Q)^\top(W_h^{UQ})^\top R_t^\top R_j W_h^{UK}c_j^{KV}\)。③ L86 的 `mscale²` 应注明 YaRN 条件和定义。官方代码 L434–437 仅在配置的最大序列长度超过原始长度时，将基准 \(1/\sqrt{192}\) 乘以 \((1+0.1\,\texttt{args.mscale}\ln\texttt{rope\_factor})^2\)。L94 的 `3.4×` 只覆盖 QK 和加权聚合的成对计算，L96 的 `732 GiB` 应注明 BF16、\(B=1\)、61 层、128 Ki token 和全头逻辑容量。 |
| [L103–114](/home/xzw/projects/llms_arch/src/content/docs/models/deepseek/deepseek-v3.md:104) | **路由公式和实际残差路径需要拆开。** L104 可保留为论文抽象式。按 `Block.forward` 的 Pre-RMSNorm 实现，Gate 与专家接收 \(x_t=\mathrm{RMSNorm}(u_t)\)，残差仍为 \(u_t\)。L110 当前在全部 256 个专家上做 Top-8，对应论文式 (16) 的示意。给出源码式时应先按每组两个最高校正分选 Top-4 组，再在候选组内取 Top-8 专家索引，最后用入选专家的原始 Sigmoid 分归一化并乘 `2.5`。HF 分母还加了 `1e-20`。训练的节点映射与参考推理代码中的逻辑分组也应分别说明。 |
| [L41、L178–183](/home/xzw/projects/llms_arch/src/content/docs/models/deepseek/deepseek-v3.md:178) | **训练调度表暗示了错误的同步边界。** 前 2,000 步是 LR warmup，Batch Size 在前 469B tokens 独立增长。应把 Batch Size 写成跨阶段规则。FIM 的 `0.1` 应写成文档级 PSM 应用率。“NIAH 128K 全绿通过”改为“论文 Fig. 8 报告 SFT 后在最长 128K 的 NIAH 测试中表现良好”。 |
| [L126、L197、L206–212](/home/xzw/projects/llms_arch/src/content/docs/models/deepseek/deepseek-v3.md:212) | **后训练的测量对象与估计条件。** L126 的 `1.8× TPS` 是 §5.4.3 报告的解码吞吐，应删去“端到端”。L197 的 `769→1510` 来自 V2.5 短 CoT 基线与专家生成蒸馏数据的对照。L208 应分别描述 §5.2.1 的模型奖励、§5.4.2 的自反馈，以及 Table 8 的 RewardBench `maj@6=89.6`。L212 的 \(r-\log r-1\) 逐样本非负，在 \(o_i\sim\pi_\theta\) 等条件下期望等于该 KL。L210 的采样分布是旧策略，因此应为“无偏”补上条件，并把逐样本估计量与 KL 本身区分。 |
| [L42、L228、L236–242](/home/xzw/projects/llms_arch/src/content/docs/models/deepseek/deepseek-v3.md:236) | **限定系统结论的适用范围。** DualPipe 的 Table 2 给出符号空泡与峰值激活对比，应把“完全重叠”限定在 Fig. 4 的成对调度条件下。FP8 部分应将 E4M3 限定到采用 FP8 的 GEMM 张量，并保留高精度路径与 E5M6 激活存储例外。`~2%` 是 \(K=4096\) 随机矩阵初测的**最大**相对误差。训练论文只披露缩放值取 2 的整数幂，`ue8m0` 是参考推理内核的选项名，`official_kernel.py` L29–35、L53–54 仍以 FP32 存储 activation scale。`tl.dot` 片段能验证分块缩放与外层 FP32 累加，训练内核的 WGMMA 和双 warpgroup 异步调度应单独归因于论文。 |
| [L27、L35](/home/xzw/projects/llms_arch/src/content/docs/models/deepseek/deepseek-v3.md:27) | arXiv v1 提交日期为 **2024-12-27**，权重发布日期单列。L35 的行名写了 “KV Heads”，值栏应补上配置 L32 的 `num_key_value_heads=128`，并说明 512/64 是 MLA 压缩缓存的两个维度。 [arXiv 版本记录](https://arxiv.org/abs/2412.19437) |

## SVG

| 位置 | 错误点与修改建议 |
|---|---|
| [端到端架构图 L77–82、L96–125、L161](/home/xzw/projects/llms_arch/public/diagrams/deepseek/deepseek-v3-arch.svg:82) | 将官方推理的“先取末位，再投影到 `[B,129280]`”和全序列路径分开标注。L112 的 8 个路由专家合计 **`352,321,536`，约 `0.352B`**，`0.354B` 需要额外计入 Gate。Gate 与专家应标出归一化输入，残差单独接入。FP8 Dispatch、BF16 Combine、20 SM 属于论文训练系统，官方参考推理的 `MoE.forward` 对 routed 输出用 `all_reduce`。L161 应按逻辑去重口径标明 `682.64B`。 |
| [参数图 L10–14、L45–50、L55–71](/home/xzw/projects/llms_arch/public/diagrams/deepseek/deepseek-v3-params.svg:10) | 总量堆叠条用 `874/900` 表示 97.85% 的 MoE，实际绘出约 **97.11%**。建议从精确计数生成条宽。补齐激活条各段图例，将“推理实际激活”改为模块计数口径。横向对比应注明条长编码**激活量**，标签同时列总量。 |
| [MLA 图 L15、L83–98、L102–106](/home/xzw/projects/llms_arch/public/diagrams/deepseek/mla-detail.svg:83) | 标题称对照两种路径，但主图只画了 `absorb` 的运算流。建议补画 `naive` 的 KV 展开与缓存分支，或收窄标题。Softmax 框补上因果掩码，并将 `scores @ kv_cache` 写成明确的 Softmax 权重聚合。`wo` 的 `16384` 是全头口径，建议标明其 TP 本地输入为 `H_p×128`。在缓存图例补齐 \(B=1\)、61 层、128 Ki token、逻辑容量。 |
| [后训练图 L17–19、L35–43、L49–56、L68](/home/xzw/projects/llms_arch/public/diagrams/deepseek/deepseek-v3-posttrain.svg:17) | Base 目前直接指向 V2.5 非推理数据支路，却没有指向它实际初始化的最终 SFT。应将数据来源线和模型初始化线分开，领域专家初始化来源按论文披露范围标注。L49 的“方差”改为“标准差”，L56 区分 CoT 奖励模型与投票自反馈。L68 将两组数值归因于 **V2.5 消融**。 |
| [DualPipe 图 L15–50、L56–73](/home/xzw/projects/llms_arch/public/diagrams/deepseek/dualpipe-schedule.svg:56) | Table 2 是关于 `PP` 的符号对比。应把 16-way PP 训练配置、8 PP/20 微批示例与符号表分别标清。微观双泳道应标为示意并补依赖关系，避免把同列视觉对齐读成逐时隙复现。“其余 112 SM 全速计算”改为“余下 112 SM 可用于计算”。 |

## LaTeX 与资源检查

- **站点数学渲染需要修复。** 使用本地统一 Markdown 处理器单独解析，识别出 145 个数学节点，KaTeX 严格渲染无语法异常。现有 `dist` 页面里没有 KaTeX 输出，且显示原始 `$...$`。根因见 [astro.config.mjs L10](/home/xzw/projects/llms_arch/astro.config.mjs:10)，当前 Astro 要求使用 `markdown: { processor: unified({ ... }) }`。另外，报告 L81、L84、L86、L89、L91、L104、L106、L110、L122、L211 的同一行 `$$…$$` 被解析为行内数学。应将定界符各自独占一行，尤其是 L211 的长公式，适合用 `aligned` 分行。
- **五个 SVG 引用路径通过。** 报告 L51、L73、L134、L191、L220 的 `/llms/diagrams/deepseek/*.svg` 均与 `base: '/llms'` 和实际资产对应。五个 SVG 均通过 XML 解析，且与现有 `dist` 中的副本逐字节相同。参数图、后训练图和 DualPipe 图可在图底补齐图注与来源，正文图注也应统一标注检索日期。

本次为只读审查，验证范围包括源码、论文、参数复算、独立数学渲染和现有构建产物。未重建站点或在浏览器中验收点击放大。