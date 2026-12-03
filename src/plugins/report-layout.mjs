const element = (tagName, properties, children) => ({
  type: 'element',
  tagName,
  properties,
  children,
});

function isElement(node, tagName) {
  return node?.type === 'element' && node.tagName === tagName;
}

function meaningfulChildren(node) {
  return node.children.filter((child) => child.type !== 'text' || child.value.trim());
}

function textContent(node) {
  return node.type === 'text' ? node.value : (node.children ?? []).map(textContent).join('');
}

export default function reportLayout() {
  return function transform(tree) {
    formatChildren(tree);
  };
}

function formatChildren(parent) {
  if (!parent.children) return;

  for (let index = 0; index < parent.children.length; index++) {
    const node = parent.children[index];

    if (isElement(node, 'span') && node.properties.className?.includes('katex-display')) {
      node.properties.tabIndex = 0;
      node.properties.role = 'group';
      node.properties.ariaLabel = '独立公式';
    } else if (isElement(node, 'table')) {
      const header = node.children.find((child) => isElement(child, 'thead'));
      const row = header?.children.find((child) => isElement(child, 'tr'));
      const columns = row?.children.filter((child) => isElement(child, 'th')).length ?? 0;
      const className = columns >= 4 ? ['report-table', 'report-table-wide'] : ['report-table'];
      parent.children[index] = element('div', {
        className, tabIndex: 0, role: 'group', ariaLabel: '技术资料表',
      }, [node]);
    } else {
      const figure = diagramFigure(parent.children, index);
      if (figure) {
        parent.children.splice(index, figure.length, figure.node);
      } else {
        formatChildren(node);
      }
    }
  }
}

function diagramFigure(siblings, index) {
  const paragraph = siblings[index];
  if (!isElement(paragraph, 'p')) return;

  const [content, extra] = meaningfulChildren(paragraph);
  if (extra) return;

  const [image, extraLinkContent] = isElement(content, 'a') ? meaningfulChildren(content) : [content];
  if (extraLinkContent || !isElement(image, 'img')) return;
  const { src, alt } = image.properties;
  if (!src.startsWith('/llms/diagrams/')) return;
  // 保留指向其他内容的图片链接。
  if (isElement(content, 'a') && content.properties.href !== src) return;

  let next = index + 1;
  while (siblings[next]?.type === 'text' && !siblings[next].value.trim()) next++;
  const caption = siblings[next];
  const hasCaption = isElement(caption, 'p') && /^图\s*\d/u.test(textContent(caption).trim());
  const captionChildren = hasCaption ? meaningfulChildren(caption) : [];
  if (captionChildren.length === 1 && isElement(captionChildren[0], 'em')) {
    captionChildren.splice(0, 1, ...captionChildren[0].children);
  }

  image.properties.loading = 'lazy';
  image.properties.decoding = 'async';
  const link = element('a', { href: src, className: ['diagram-open'], ariaLabel: `放大查看：${alt}` }, [image]);
  const children = [link];
  if (hasCaption) children.push(element('figcaption', {}, captionChildren));

  return {
    node: element('figure', { className: ['diagram-figure'] }, children),
    length: hasCaption ? next - index + 1 : 1,
  };
}
