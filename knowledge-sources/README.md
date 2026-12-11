---
category: 知识库维护
content_type: manual
---

# 知识源编写约定

每个可入库 Markdown 文件必须以 YAML front matter 开始，并且只能声明字符串字段 `category` 和 `content_type`。目录 `policies`、`product-faq`、`after-sales` 分别对应 policy、faq、manual；目录映射可省略 `content_type`，其他位置必须显式填写。

## 标题和正文

用标题表示可检索章节。面向客户的问题必须写成真实问句标题；政策和手册使用准确的章节标题。正文写在对应标题下，避免把无关主题混在同一节。

> [!IMPORTANT]
> 关键条款使用这个标记。对应块会标记为关键条款元数据。

## 增量处理

同一文件内容未变化时，`ingest-docs` 会跳过它。已入库文件发生内容变化时，任务会硬失败而不会自动替换内容；请先完成受控的数据迁移，再重新运行任务。
