# ch04 混合检索验收指南

## 前置条件

```powershell
docker compose up -d mysql etcd minio milvus-standalone
$env:DEBUG='false'
$env:HF_HOME='D:\MewHelp AI\.models\huggingface'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
```

分别启动 Runtime 和应用：

```powershell
python -m uvicorn knowledge_runtime.main:app --host 127.0.0.1 --port 8010
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

健康检查与索引重建：

```powershell
Invoke-RestMethod http://127.0.0.1:8010/health
python scripts/knowledge_cli.py reindex-knowledge
```

预期重建结果为 `success_count` 等于 `done_count`，`pending_count=0`。

若复用旧 MySQL 数据卷，先按用户指南执行 `scripts/migrations/ch04.sql`；不要整份重跑包含 FAQ 测试种子的 `scripts/init.sql`。

## 自动化门禁

```powershell
$env:DEBUG='false'
python -m pytest tests/unit tests/integration tests/e2e -q
python scripts/evaluate_ch04.py --dataset evals/ch04/retrieval-v1.jsonl --output reports/ch04
```

检查 `reports/ch04/latest.md`：必须有四种策略的 Overall、Buckets 和 Difficulties 数字，不能是全零占位报告。

## 浏览器场景

打开 `http://127.0.0.1:8000/static/chat.html`。

1. 输入“MEW-X100多少瓦”。应显示“知识库检索”，回答包含 65W 和引用编号；点击引用能看到 `product-faq/models.md > MEW-X100 规格` 原文。
2. 输入“邮费咋算”。应通过 Hybrid+Rerank 返回普通订单 8 元、满 99 元包邮等证据支持的内容。
3. 输入“MEW-X300支持什么接口”。应明确说明知识库信息不足，不生成虚假引用；`low_confidence_questions` 增加一行且 `reason` 非空。
4. 点击满意或不满意。所选按钮点亮、两个按钮锁定并显示“已反馈”；刷新后同一会话重渲染相同答案时仍为锁定状态。
5. 在 390×844 移动视口点击引用。来源面板应从底部出现，关闭后输入区仍可使用。

## ch05 Workflow 与投诉动作

打开 `http://127.0.0.1:8000/static/chat.html`，按 `tests/browser/test_workflow_actions.md` 验收：

- “我要投诉”只显示两个独立动作；转人工只更新前端，不产生建工单请求。
- 建工单点击一次只发一条 `POST /api/chat/actions/create-ticket`，成功后显示工单号并锁定建工单按钮。
- 两个按钮都不点时可继续普通对话，不产生 tickets 行。
- “退货政策是什么”应先出现 workflow 检索阶段；“订单1001的物流到哪了”应出现 `query_order`/`query_logistics` 工具事件；“你好”直接返回固定闲聊话术。

确定性验收：

```powershell
$env:OPENAI_API_BASE='http://127.0.0.1:9999/v1'
$env:OPENAI_API_KEY='test-key'
$env:MODEL_NAME='test-model'
$env:DATABASE_URL='sqlite+aiosqlite:///./.data/ch05-test.db'
python -m pytest tests/integration/test_ch05_acceptance.py -q
node --test tests/frontend/chat-actions.test.mjs
```

本地真实服务验收前必须执行 `docker compose up -d mysql etcd minio milvus-standalone`、启动 `knowledge_runtime` 和 `main:app`，再访问浏览器页面。若只运行确定性测试，不代表 Milvus/MySQL/模型接口已联通。

## 中断恢复

仅在验收环境执行：

```powershell
$env:DEBUG='false'
$env:KNOWLEDGE_FAIL_AFTER_UPSERT='1'
python scripts/knowledge_cli.py reindex-knowledge
$LASTEXITCODE  # 预期为 1

Remove-Item Env:KNOWLEDGE_FAIL_AFTER_UPSERT
python scripts/knowledge_cli.py reindex-knowledge
```

第一次运行会在 Milvus upsert 后故意失败，MySQL 行保持 `pending`；第二次应全部恢复为 `done`。最终 MySQL `id/vector_id` 与 Milvus 主键一一对应，不能出现重复实体。

## 验收通过标准

- BM25 对具体型号命中正确知识块。
- 口语运费问题能被混合检索回答。
- 未知问题明确拒答并进入低置信度池。
- 引用可定位 MySQL 权威原文及章节路径。
- 故障注入后重跑能补齐全部 pending，主键无重复。
- 四策略报告有真实总体和分桶数值。
- 全量确定性测试退出码为 0，浏览器完整请求无 console error。

## 回滚

代码可回滚到 ch04 前的提交；数据层以 MySQL 备份恢复。Milvus 集合无需作为权威备份，可在恢复 MySQL 后运行 `reindex-knowledge` 重建。不要删除 `.data/knowledge.db`，它保留为旧 Lite 迁移备份。
## ch08 tool system and MCP

Chapter 8 deterministic acceptance uses SQLite and fake MCP/model boundaries;
a live browser smoke additionally requires Docker Compose and a configured
model endpoint:

```powershell
docker compose up -d mysql etcd minio milvus-standalone logistics-mcp after-sales-mcp app
docker compose config
curl.exe -i http://127.0.0.1:9101/mcp
curl.exe -i http://127.0.0.1:9102/mcp
python -m pytest tests/integration/test_ch08_acceptance.py -q
node --test tests/frontend/*.test.mjs
```

Follow [tests/browser/ch08-tool-system.md](../tests/browser/ch08-tool-system.md)
for the app URL, chat SSE curl, MCP logistics check, ticket preview
confirm/cancel requests, and SQL audit queries. For cancellation, use a fresh
`ticket_preview` in the same session (or start an explicit second preview) and
send that preview's `tool_call_id`; do not reuse the confirmed preview id. Open
`http://127.0.0.1:8000/static/chat.html`, verify `ticket_preview`, and confirm
that cancel leaves `tickets` unchanged. Compose defaults wire the app to
`http://logistics-mcp:9101/mcp` and `http://after-sales-mcp:9102/mcp`; a model
gateway running on the host should be exposed as
`http://host.docker.internal:9999/v1` (override `OPENAI_API_BASE` as needed).
Passing the SQLite/fake suite does not claim that external MySQL, Milvus, MCP,
or model services are connected.

## Chapter 9 observability and feedback flywheel

The isolated end-to-end acceptance test is `tests/integration/test_ch09_acceptance.py`.
It exercises refusal evidence, feedback ownership/idempotency, review merging,
admin authorization, retryable publication, evaluation persistence, and
intent-grouped usage with SQLite and fake model/runtime/Langfuse boundaries.
These checks do not establish live MySQL, Milvus, model, or Langfuse
connectivity. For the deployment browser procedure, SQL checks, and live
verification fields, follow
[tests/browser/ch09-observability-flywheel.md](../tests/browser/ch09-observability-flywheel.md).
