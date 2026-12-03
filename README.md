# LLMs — Frontier LLM Technical Research & Study Knowledge Base

[简体中文说明](./README.zh-CN.md)

An in-depth, primary-source technical research repository and static knowledge base covering the architecture, pre-training, post-training (RL / distillation), and AI infrastructure of seven major LLM families:

- **Qwen** (Alibaba)
- **DeepSeek**
- **GLM** (Zhipu / Z.ai)
- **Kimi** (Moonshot AI)
- **MiniMax**
- **GPT** (OpenAI)
- **Llama** (Meta)

Built collaboratively by **Gemini** (project lead, retrieval, synthesis, diagrams, site engineering) and **GPT via Codex CLI** (deep mathematical/source analysis & technical review).

- **Live Site**: https://xzwsloser.github.io/llms/
- **Repository**: `git@github.com:xzwsloser/llms.git`

## Repository Structure

```text
├── AGENTS.md               # Shared Gemini + GPT collaboration protocol
├── docs/                   # Research plan, live progress tracker, and reference index
├── research/               # Primary-source extracts, config snapshots, scripts, templates
├── collaboration/          # Real Codex CLI (GPT) analyses, discussions, and reviews
├── public/diagrams/        # Unified-palette SVG architecture, flow, and data charts
├── public/images/          # Concept architecture visuals
├── src/content/docs/       # Astro + Starlight technical reports, topics, and syntheses
└── .github/workflows/      # GitHub Pages automated build & deployment
```

## Local Development

```bash
pnpm install
pnpm dev      # Start local dev server
pnpm build    # Build static HTML into dist/
```
