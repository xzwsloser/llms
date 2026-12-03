# LLMs 主流大模型技术研究与学习网站

[English README](./README.md)

本项目是一个以**官方技术报告、arXiv 学术论文、官方源代码与模型配置**为第一手依据的大语言模型深度技术研究库与静态学习网站，由 **Gemini** 与本机 **Codex CLI（GPT）** 真实协同完成。

## 覆盖范围

1. **七大主流模型家族（从早期版本演进至 2026 年 12 月最新正式版本）**：
   - Qwen（阿里巴巴）
   - DeepSeek（深度求索）
   - GLM（智谱 / Z.ai）
   - Kimi（月之暗面）
   - MiniMax（稀宇科技）
   - GPT（OpenAI）
   - Llama（Meta）
2. **四大核心技术专题**：模型架构、预训练、后训练与强化学习、AI Infra。
3. **家族演进总结 & 跨家族综合横向对比**。

## 目录结构

- `AGENTS.md`：Gemini 与 GPT 共同遵守的协作、引用、绘图与防编造规范。
- `docs/plan.md`：七大家族模型清单与研究路线图。
- `docs/progress.md`：实时研究进度追踪表。
- `docs/references.md`：官方论文、源码、权重与技术博客索引。
- `research/`：原始论文摘录、官方 `config.json` 快照、参数核算脚本与写作模板。
- `collaboration/`：Gemini 与 GPT（Codex CLI）真实协同的原始分析、讨论与审校记录。
- `public/diagrams/`：遵循统一语义配色的高清 SVG 架构图、流程图与数据图表。
- `src/content/docs/`：Astro + Starlight 网站正文（部署地址：`https://xzwsloser.github.io/llms/`）。

## 本地预览与构建

```bash
pnpm install
pnpm dev      # 本地预览
pnpm build    # 构建静态 HTML 至 dist/
```
