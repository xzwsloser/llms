# 全站收官一致性审查

审查日期 2026-12-03。基于 "'`main` 的 `1553f2c` 及当前工作区内容，覆盖首页、资料索引、横评的 13 行型号、七篇家族综述及相应详情页。对争议数值复查了仓内留存的模型卡、论文文本和配置，并按配置复算部分 KV 载荷。外部链接未逐一在线验证。以下行号对应本次工作区快照。

**结论：有阻断不一致。** 首页家族篇数少计 1 篇。横评还混用了精度、缓存范围、报告与权重发布时间，以及产品规格与实验口径。

## 已确认的修订清单

| 位置 | 原始写法 | 建议修正及依据 |
| --- | --- | --- |
| `src/content/docs/index.mdx:26` | 七大模型家族演进全景（37 篇） | **38 篇**，含 7 篇综述和 31 篇详情。DeepSeek、Qwen、GLM、Kimi、MiniMax、GPT、Llama 分别为 7、6、5、5、5、6、4 篇。第 29、35 行的 14 篇专题、5 篇综合正确，加首页和资料索引全目录共 59 篇。首页内部文档链接均有目标文件。 |
| `src/content/docs/synthesis/horizontal-comparison.md:15,17,31,43,86` | BF16 KV 列给出 DeepSeek-V4.1-Flash 的 `890 Bytes` | 将列名改为「主 KV 增量（标精度）及定长状态」，该行标为 **890 B/token，官方量化全局 HBM KV 口径**。详情 `src/content/docs/models/deepseek/deepseek-v4-1-flash.md:24,73` 与仓内技术报告明确区分 FP4 主全局 KV 和 FP8 SWA，后者另计。BF16 等价值若无独立推导则留空。890 B 约为 0.869 KiB。 |
| `src/content/docs/synthesis/horizontal-comparison.md:19,31`；`src/content/docs/models/qwen/evolution.md:24–26` | `92.00 KiB + 552 MiB 线态` 受 BF16 默认说明覆盖；综述写 `72M/180M/552M 状态` | Qwen3.8-2.4T 写 **92 KiB/token BF16 主 KV + 552 MiB/seq FP32 GDN 矩阵状态**。69×128×128²×4 B = 552 MiB，见 `research/qwen/qwen3-8-2.4t/config.json:111–114` 与详情第 87–88 行。综述把三处 M 展开为 MiB/seq 并标明 FP32 矩阵口径。 |
| `src/content/docs/synthesis/horizontal-comparison.md:19`；`src/content/docs/models/qwen/qwen3-8-and-qwen4.md:36–37` | 横评在开源权重行写「原生多模态」，详情写「开源文本版」且只在 API 栏注释 1M | 开源权重行写「文本，原生 262,144；可扩展至 1,010,000」。仓内官方模型卡 `research/qwen/qwen3-8-2.4t/README.md:64` 给出这两个长度。若需保留托管版的视觉及原生窗口，另列版本并补专属出处。 |
| `src/content/docs/synthesis/horizontal-comparison.md:20`；`src/content/docs/models/qwen/evolution.md:27` | Flash-Next 发布日期 `2026-08`，总参数仅列 125B + 51B，KV 写成「24 KiB × 稀疏」 | 与详情 `src/content/docs/models/qwen/qwen3-8-and-qwen4.md:28,30,85–88` 对齐，写「2026-08 报告 / 2026-11 权重」，「125B 骨干 + 51B N-gram，4B MTP 单列」，「24 KiB/token BF16 主 KV + 108 MiB/seq FP32 GDN 矩阵状态」。QSA 的 Top-2048 描述读取范围，索引缓存另计。权重月份取当前详情页口径。 |
| `src/content/docs/synthesis/horizontal-comparison.md:23`；`src/content/docs/models/glm/evolution.md:28,43`；`src/content/docs/models/glm/glm-5-4.md:23,25` | 横评上下文写「未公开上限」，详情写 1,048,576 上下文 / 128K 输出；总参/激活格只给 `~750B` 与 `106L`，KV 格只给架构 | 统一成「详情所引官方产品规格 1,048,576 context / 128K output」，补产品规格直链。参数写「GLM-5 基座约 750B，5.4 精确总参及单 token 激活未公开」，106 层标为等效执行深度。KV 写「全局共享 + 局部 SWA，字节数未公开」，预训练写「沿用 GLM-5 基座；5.4 额外训练 token 未公开」。 |
| `src/content/docs/synthesis/horizontal-comparison.md:25` | `1M (DSA/MSA 推 100M)`；官方约 23B 与 `25.7B` 并列而后者未标来源 | 上下文写 **1,048,576（1M）**。两份 MiniMax 官方模型卡（`research/minimax/minimax-m3/README.md:35`、`research/minimax/minimax-m3-1-flash/README.md:285`）、配置和详情第 29 行一致。100M 应移出产品规格。参数写「官方约 428B / 23B；详情文本 cfg 核算 425.95B / 25.74B」。主 KV 120 KiB/token 可由 60×2×4×128×2 B 复算，索引缓存另计。 |
| `src/content/docs/synthesis/horizontal-comparison.md:43,86` | 把「28.4×」直接归到 M3 或 M3.1-Flash 的产品表现 | 标成 **MSA 论文 109B 对照实验在 1M 长度的注意力降算力 28.4×**。产品对比另用官方模型卡的 M3 对 M2 在 1M 下 9× prefill / 15× decode，见详情第 17、63 行及 M3 模型卡第 39 行。 |
| `src/content/docs/synthesis/horizontal-comparison.md:28,31`；`src/content/docs/models/llama/evolution.md:38`；`src/content/docs/models/llama/llama-4.md:80` | Llama 4 在「全局 BF16 KV」列写 `192 KiB`，混入 36 层局部分块层；详情在 10M 上限写「近 1.9 TB」 | 写「48 层全量保留 192 KiB/token；仅 12 个全局层为 48 KiB/token，若后端回收已结束的块，36 个 8K 局部层最多另占 1,152 MiB/seq」。按每层 2×8×128×2 B = 4 KiB/token 推导。按详情上限 10,485,760 tokens 和全量保留假设，精确为 **1.875 TiB（约 2.06 TB）**。后端是否回收应保留条件。 |
| `src/content/docs/synthesis/horizontal-comparison.md:46` | Qwen3-Next/3.8 与 Kimi、GLM、Meta 的全局层均为 NoPE | 删除统一的 NoPE 结论。Qwen3-Next 全注意力使用 25% Partial RoPE，见 `src/content/docs/models/qwen/qwen3-next.md:34,58`；Qwen3.8-2.4T 的配置 `research/qwen/qwen3-8-2.4t/config.json:131–135` 亦给出比例 0.25。Kimi 和 GLM 应按型号和主注意力/索引器分别描述。 |
| `src/content/docs/synthesis/horizontal-comparison.md:55` | DeepSeek-V2 `236B / 21B` 约 `9.1%` | 按当前显示的论文整数口径写 **约 8.9%**。若保留 9.1%，显式使用综述第 23 行的配置核算值 **235.74B / 21.38B**。 |
| `src/content/docs/synthesis/horizontal-comparison.md:76,83` | gpt-oss「数 T」「复用 2.1M H100-hrs」；把 gpt-oss-20b 列为视觉 Agent | 分别写「**万亿量级，精确 token 数未公开**」「120b 训练约 210 万 H100 GPU 小时」；从原生视觉候选中移出 20b，可列为文本工具代理。依据 `src/content/docs/models/gpt/gpt-oss.md:145–149` 与 OpenAI Model Card §2.4，仓内论文第 274 行亦明确为 text-only。 |
| `src/content/docs/models/llama/evolution.md:24`；`src/content/docs/models/llama/llama-4.md:25` | Muse 在「总参 / 激活」列写 `27.85B / 29.6B (含 ViT)`；Behemoth 写 `202,048 推测` | Muse 改为「29.6B 含视觉塔 / Dense（报道口径 29.6B），文本骨干 27.85B」，与详情第 17–18 行对齐。Behemoth 词表改为 **未公开**，直到补齐直接披露来源。 |

## 披露与来源待补

- `src/content/docs/synthesis/horizontal-comparison.md:21`、`src/content/docs/models/qwen/evolution.md:28`、`src/content/docs/models/qwen/qwen3-8-and-qwen4.md:18,30–31,106` 均称闭源 Qwen4-Max 为 `2.4T / ~71B`，并把原型 `qwen4_exp` 与生产型号相连。三页互相一致，但现有引用只指向通用门户或 Flash-Next 原型，未定位到生产型号的具体官方披露。登记为**未核实**。补带具体数值的官方出处后可保留参数，否则精确规格写「未公开（尚无可核实的一手披露）」，并去掉「沿用」这一生产架构断言。1M 产品窗口同样应补专属出处。
- `src/content/docs/references/index.md:36,41` 的合并条目标题分别包含 Qwen4、GLM-5.4，链接实际止于 Qwen3.8-2.4T 和 GLM-5.3-Flash 等前代资料。建议分别补 Flash-Next 论文/模型卡、Qwen4-Max 可定位的官方发布或规格页，以及详情第 107 行已列的 GLM-5.4 官方发布博客。若暂时找不到 Qwen4-Max 的直接来源，应在索引中标明证据缺口。索引第 7 行「经过直接核验」「所有」的全称表述应与核验状态同步。
- `src/content/docs/synthesis/horizontal-comparison.md:15,68–76` 分别给出型号规格和家族代表预训练量，后者无法回答表中每个旗舰的 token 数。建议在总表增设该列或补紧邻的逐型号表。已可落表的数据为 V4.1-Flash 45T、V3 14.8T（R1 沿用 V3-Base）、GLM-5.3-Flash 30T、Llama 4 Scout 约 40T / Maverick 约 22T、gpt-oss 万亿量级且精确值未公开。Qwen3 的 36T、GLM-5 的 28.5T、K2 的 15.5T 和 K2.5 续训约 15T、M2 的 29.2T、GPT-3 的 300B 均归属各自旧型号。Flash-Next 论文给相对前代约三分之一的训练量（`research/qwen/papers/qwen3-8-next.txt:59–75`），可记录比例。K3/K3.1-Pro、M3/M3.1-Flash、GPT-6 系列及 Muse Glimmer 的精确值在详情中未披露，Qwen3.8-2.4T 和 Qwen4-Max 亦缺可核实精确值。
- `src/content/docs/synthesis/horizontal-comparison.md:19–25,31` 的表注应注明「主注意力数据载荷，每序列、未计索引器、短卷积状态、分页和分配器开销」。GLM 5.3-Flash 的 11 KiB/token 和 Kimi K3.1-Pro 的 24 KiB/token 可分别按 11×512×2 B、24×512×2 B 复算。68 / 207 MiB 是按 BF16 计算的 KDA 定长矩阵载荷（34×64×128²×2 B、69×96×128²×2 B），实际状态 dtype 和完整显存由后端决定。主 KV 增量、固定状态、索引缓存和一次稀疏读取量应独立标注。

## 七家族已对齐的关键字段

- **DeepSeek**：V4.1-Flash 的 552B 骨干 + 196B Engram、8B prefill / 16B decode、1M、45T 和 2026-09 对齐。V3/R1 的月份、671.03B / 37.55B、128K 与 70,272 B 对齐。V3 逻辑去重含 MTP 的 682.6B/682.64B 是精度差，可统一为 682.64B 并限定为 V3。依据两份详情和综述第 24–29 行。
- **Qwen**：3.8-2.4T 的 2026-11、2.4T / 95B 及 92 KiB/token 对齐，Flash-Next 骨干、外置表及 6B 激活一致。发布事件、MTP、模态和状态口径见清单。
- **GLM**：5.3-Flash 的 2026-09、320B / 18B、11 KiB/token、68 MiB 定长矩阵及 30T 对齐。横评的 1M 可由配置 `max_position_embeddings=1048576` 核实，综述第 42 行未复述该字段。5.4 的月份与详情日期同属 2026-11。
- **Kimi**：K3.1-Pro 的 2026-11（详情为 11-25）、2.8T / 104B、24 KiB/token 与 207 MiB 定长矩阵对齐。横评的「1M 级别」可明确成详情第 40 行的 1,048,576，综述第 25 行未单列。
- **MiniMax**：M3/M3.1-Flash 的官方约 428B / 23B、120 KiB/token 和 1M 对齐。综述和横评采用 2026.06–11 月份区间，详情只把 M3 写为「2026 年中」，M3.1-Flash 写 2026-11。若保留 M3 的 06，宜补可定位的权重发布依据。
- **GPT**：gpt-oss 参数与详情的「含 Unembedding」口径相符，两个型号均为 131,072、2025-08。120b 的 36 KiB/token + SWA 封顶 4.5 MiB 一致。横评可补详情第 135 行 20b 的 **24 KiB/token + 3 MiB**。GPT-6 至 6.2 的月份范围及底层参数、KV 的「未公开」与综述和详情一致。
- **Llama**：Scout / Maverick 的 2025-04、约 109B / 402B（含视觉塔）、17B 激活、10M / 1M 及预训练 token 数对齐。Muse 的 2026-08、29.6B 含 ViT、131,072+ 和 13 KiB/token + 78 MiB SWA 与详情对齐。

## Gemini 收官修复记录（2026-12-03）

上述 Codex 交叉核验指出的全部阻断项已逐一核实并修复：
1. `src/content/docs/index.mdx`：`37 篇` 已修正为 `38 篇`（与 7 篇综述 + 31 篇模型报告完全吻合，全站 59 篇文档）。
2. `src/content/docs/synthesis/horizontal-comparison.md`：
   - KV 表头改为「主 KV 增量（标精度）及定长状态」，DeepSeek-V4.1-Flash 标明 `890 B/tok` 为官方量化全局 HBM KV 口径，并补全主注意力载荷与索引器/SWA 边界说明；
   - Qwen3.8 系列显式标注 `FP32 GDN 状态`（`552 MiB/seq` / `108 MiB/seq`），移除开源文本版的“原生多模态”表述改为 `原生 262,144 → 扩 1,010,000`，Flash-Next 修正为 `2026-08 报告 / 11 权重`、`125B+51B (+4B MTP)`；Qwen4-Max 明确标明暂无独立技术卡；
   - GLM-5.4 对齐 `1,048,576` (`128K` output) 与基座 `~750B` 精确边界；
   - MiniMax-M3 上下文限定为 `1,048,576 (1M)`（`28.4×` 精确归属 MSA 论文 109B 对照实验，产品端采用 M3 相对 M2 `9× prefill / 15× decode`）；
   - gpt-oss 补全 `20b` KV (`24.00 KiB + 3 MiB SWA`)、改为 `万亿量级（详数未公开）` 并从视觉代理中移至纯文本工具代理；
   - Llama 4 区分 `48L 全量 192 KiB/t` vs `12 全局层 48 KiB/t + 36 块层 ≤1,152 MiB/seq`；
   - 修正 `Qwen3-Next / Qwen3.8` 全局层为 `25% Partial RoPE`（不再与 NoPE 混同），并在 `llama/evolution.md` 与 `llama-4.md` 中对 `Muse Glimmer-30B` (`29.6B / 29.6B` 含 ViT) 与 `Behemoth` 词表 (`未公开`) 对齐。
3. `src/content/docs/references/index.md`：补充 `Flash-Next (2608.30320)` 与 `GLM-5.4 官方博客` 链接，标明 `Qwen4-Max` 暂无独立技术报告。
