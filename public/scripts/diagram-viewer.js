const viewer = document.createElement('dialog');
viewer.className = 'diagram-viewer';
viewer.setAttribute('aria-label', '架构图查看器');
viewer.innerHTML = `
  <div class="diagram-viewer-controls">
    <button type="button" aria-pressed="false">放大细节</button>
    <a target="_blank" rel="noopener">打开图片 ↗</a>
    <form method="dialog"><button autofocus>关闭</button></form>
  </div>
  <div class="diagram-viewer-image" tabindex="0" role="group" aria-label="架构图滚动区域"><img alt=""></div>
  <p class="diagram-viewer-caption"></p>
`;
document.body.append(viewer);

const viewport = viewer.querySelector('.diagram-viewer-image');
const preview = viewport.querySelector('img');
const caption = viewer.querySelector('.diagram-viewer-caption');
const sourceLink = viewer.querySelector('a');
const zoomButton = viewer.querySelector('button');

function setZoom(zoomed) {
  viewport.classList.toggle('is-zoomed', zoomed);
  zoomButton.setAttribute('aria-pressed', String(zoomed));
  zoomButton.textContent = zoomed ? '适合窗口' : '放大细节';
  viewport.scrollTo(0, 0);
}

zoomButton.addEventListener('click', () => setZoom(!viewport.classList.contains('is-zoomed')));
viewer.addEventListener('click', (event) => {
  if (event.target === viewer) viewer.close();
});

let trigger;
viewer.addEventListener('close', () => trigger?.focus());

document.addEventListener('click', (event) => {
  const link = event.target.closest('a.diagram-open');
  if (!link || event.defaultPrevented || event.button !== 0
      || event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;

  const image = link.querySelector('img');
  if (!image) return;
  event.preventDefault();
  trigger = link;
  preview.src = image.currentSrc || image.src;
  preview.alt = image.alt;
  sourceLink.href = link.href;
  const figureCaption = link.closest('figure').querySelector('figcaption');
  caption.textContent = figureCaption?.textContent || image.alt;
  viewer.showModal();
  setZoom(false);
});
