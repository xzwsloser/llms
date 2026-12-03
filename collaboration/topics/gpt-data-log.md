已按模板的 11 节结构写完[《大模型预训练数据工程》](/home/xzw/projects/llms_arch/src/content/docs/topics/pretraining/data-curation-and-mixing.md)，并绘制了可点击放大的 [SVG 流程图](/home/xzw/projects/llms_arch/public/diagrams/topics/data-curation-and-mixing.svg)。

正文推导了 MinHash-LSH 候选概率、DoReMi 极小极大目标与在线权重更新、重复数据有效规模衰减，并对照 DCLM、FineWeb-Edu 和四个模型家族的公开配方。文章区分了唯一语料、训练消耗和阶段预算，未披露的细节已标注。

Python 已核验 11 节结构、8 个独立公式块、行内数学定界符、SVG XML 和引用路径。按要求未运行 `pnpm build`。