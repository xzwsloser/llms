import { defineConfig } from 'astro/config';
import starlight from '@astrojs/starlight';
import { unified } from '@astrojs/markdown-remark';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

export default defineConfig({
  site: 'https://xzwsloser.github.io',
  base: '/llms',
  markdown: {
    processor: unified({
      remarkPlugins: [remarkMath],
      rehypePlugins: [rehypeKatex],
    }),
  },
  integrations: [
    starlight({
      title: 'LLMs 技术研究库',
      description: '主流大语言模型架构、算法、训练与 AI Infra 深度技术研究与学习知识库',
      defaultLocale: 'root',
      locales: {
        root: {
          label: '简体中文',
          lang: 'zh-CN',
        },
      },
      social: [
        { icon: 'github', label: 'GitHub', href: 'https://github.com/xzwsloser/llms' },
      ],
      customCss: [
        './src/styles/katex-cdn.css',
        './src/styles/custom.css',
      ],
      head: [
        {
          tag: 'script',
          attrs: { defer: true },
          content: `
            document.addEventListener('DOMContentLoaded', () => {
              const modal = document.createElement('div');
              modal.id = 'llms-lightbox';
              modal.className = 'llms-lightbox';
              modal.innerHTML = '<button class="llms-lightbox-close" aria-label="关闭">&times;</button><div class="llms-lightbox-inner"><img alt="" /><p class="llms-lightbox-caption"></p></div>';
              document.body.appendChild(modal);
              const imgEl = modal.querySelector('img');
              const capEl = modal.querySelector('.llms-lightbox-caption');
              const closeModal = () => modal.classList.remove('open');
              modal.addEventListener('click', (e) => {
                if (e.target === modal || e.target.classList.contains('llms-lightbox-close')) closeModal();
              });
              document.addEventListener('keydown', (e) => {
                if (e.key === 'Escape') closeModal();
              });
              document.addEventListener('click', (e) => {
                const target = e.target.closest('.sl-markdown-content img, .diagram-figure img');
                if (!target) return;
                imgEl.src = target.currentSrc || target.src;
                imgEl.alt = target.alt || '';
                const figCap = target.closest('figure')?.querySelector('figcaption')?.innerText || target.alt || '';
                capEl.textContent = figCap;
                modal.classList.add('open');
              });
            });
          `,
        },
      ],
      sidebar: [
        { label: '首页', slug: '' },
        {
          label: 'Qwen（阿里巴巴）',
          collapsed: true,
          items: [{ autogenerate: { directory: 'models/qwen' } }],
        },
        {
          label: 'DeepSeek（深度求索）',
          collapsed: false,
          items: [{ autogenerate: { directory: 'models/deepseek' } }],
        },
        {
          label: 'GLM（智谱 / Z.ai）',
          collapsed: true,
          items: [{ autogenerate: { directory: 'models/glm' } }],
        },
        {
          label: 'Kimi（月之暗面）',
          collapsed: true,
          items: [{ autogenerate: { directory: 'models/kimi' } }],
        },
        {
          label: 'MiniMax（稀宇科技）',
          collapsed: true,
          items: [{ autogenerate: { directory: 'models/minimax' } }],
        },
        {
          label: 'GPT（OpenAI）',
          collapsed: true,
          items: [{ autogenerate: { directory: 'models/gpt' } }],
        },
        {
          label: 'Llama（Meta）',
          collapsed: true,
          items: [{ autogenerate: { directory: 'models/llama' } }],
        },
        {
          label: '模型架构专题',
          collapsed: true,
          items: [{ autogenerate: { directory: 'topics/architecture' } }],
        },
        {
          label: '预训练专题',
          collapsed: true,
          items: [{ autogenerate: { directory: 'topics/pretraining' } }],
        },
        {
          label: '后训练专题',
          collapsed: true,
          items: [{ autogenerate: { directory: 'topics/posttraining' } }],
        },
        {
          label: 'AI Infra 专题',
          collapsed: true,
          items: [{ autogenerate: { directory: 'topics/infra' } }],
        },
        {
          label: '技术演进总结',
          collapsed: true,
          items: [{ autogenerate: { directory: 'synthesis' } }],
        },
        {
          label: '参考资料',
          collapsed: true,
          items: [{ autogenerate: { directory: 'references' } }],
        },
      ],
    }),
  ],
});
