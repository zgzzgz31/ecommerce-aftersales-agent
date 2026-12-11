# 第 9 章：可观测性与反馈闭环

以下是部署环境的浏览器冒烟步骤，会访问已配置的 MySQL、knowledge-runtime/Milvus、模型和 Langfuse 服务。自动化验收使用隔离 SQLite 和 fake 边界，不能证明这些服务已连通。

## 启动

在仓库根目录配置 `.env`，填写有效的模型端点与凭据、`ADMIN_TOKEN`，以及 `.env.example` 中要求的 Langfuse 密钥。共享部署不要使用示例密钥。启动 Compose 服务：

```powershell
docker compose up -d mysql etcd minio milvus-standalone logistics-mcp after-sales-mcp langfuse-postgres langfuse-clickhouse langfuse-redis langfuse-minio langfuse-minio-create-bucket langfuse-web langfuse-worker app worker
```

如果 knowledge runtime 尚不可用，请单独启动：

```powershell
python -m uvicorn knowledge_runtime.main:app --host 127.0.0.1 --port 8010
```

已有安装在启动 worker 前，先对应用数据库执行第 9 章 MySQL migration：

```powershell
Get-Content scripts/migrations/ch09.sql | docker compose exec -T mysql mysql -umewhelp_user -pmewhelp_pass mewhelp
```

Compose 的 `app` 和 `worker` 使用对应的 MySQL 服务。如果 knowledge runtime 运行在宿主机，可能需要把 `KNOWLEDGE_RUNTIME_URL` 设为 app 容器可访问的宿主机地址。等待 `docker compose ps` 显示依赖健康，并先检查 `http://127.0.0.1:8000/`。

## 对话与审核

打开 `http://127.0.0.1:8000/static/chat.html`。先问一个已知问题，例如 `MEW-X100多少瓦`，确认回答带有引用。再问 `MEW-X300支持什么接口`；如果知识库中没有该型号，系统应拒答。确认低置信度记录及其检索快照出现在审核台 `http://127.0.0.1:8000/admin`。

在审核台输入配置好的 `ADMIN_TOKEN`。对一个已知问题的回答点踩，并确认审核队列中的证据关联到该 assistant 回答及其对应的用户问题。检查合并后的出现次数，选择审核类别、编辑批准答案并发布。发布失败时应保留重试能力；worker 成功后，审核记录应显示 `done`。再次查询已批准的问题，确认能检索到发布内容及引用。

## 评估与 Trace

在 Evaluation 标签中入队并等待两轮评估。刷新趋势视图，确认两条记录均显示时间、数据集大小和指标。在 Usage 标签中查询有界时间范围，确认 token 总量按 trace intent 分组。在 Langfuse 中检查 trace 的 intent 标签及 generation observations；不要把 prompt 或用户内容复制到工单或报告中。

只读 SQL 检查示例：

```sql
SELECT id, source, source_message_id, matched_review_id, processing_status,
       JSON_LENGTH(retrieved_chunks) AS evidence_count
FROM low_confidence_questions ORDER BY id DESC LIMIT 20;

SELECT id, normalized_question, occurrence_count, review_status, publish_status,
       published_chunk_id
FROM review_queue ORDER BY id DESC LIMIT 20;

SELECT id, content_type, vectorize_status, vector_id
FROM knowledge_chunks WHERE content_type = 'review_qa' ORDER BY id DESC LIMIT 20;

SELECT id, triggered_by, dataset_size, created_at
FROM eval_runs ORDER BY id DESC LIMIT 10;
```

线上验收时，请从实际部署记录拒答行 ID、两次评估 run ID、trace ID 和当前校准指标。这里不预填 fake 验收测试产生的值。
