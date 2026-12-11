# MewHelp AI 使用指南

当前系统使用 MySQL 作为知识原文权威源，Milvus Standalone 负责 BGE-M3 Dense、中文 BM25、RRF 混合召回，`bge-reranker-v2-m3` 在本地重排。聊天页支持引用回源和本地满意度反馈。

## 首次准备

```powershell
cd "D:\MewHelp AI"
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

在 `.env` 中保留现有模型接口配置，并确认 `DATABASE_URL`、`OPENAI_API_BASE`、`OPENAI_API_KEY`、`MODEL_NAME` 正确。若系统环境已有 `DEBUG=release`，启动前必须在当前终端执行 `$env:DEBUG='false'`，因为进程环境变量优先于 `.env`。

本地模型下载到项目外层共享缓存：

```powershell
$env:HF_HOME='D:\MewHelp AI\.models\huggingface'
huggingface-cli download BAAI/bge-m3
huggingface-cli download BAAI/bge-reranker-v2-m3
```

模型已下载后可强制离线加载：

```powershell
$env:HF_HOME='D:\MewHelp AI\.models\huggingface'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
```

## 启动

终端 1，启动数据库和 Milvus：

```powershell
docker compose up -d mysql etcd minio milvus-standalone
docker compose ps
```

`scripts/init.sql` 只会在全新 MySQL 数据卷初始化时自动执行。已有数据库升级时先备份，再只执行 ch04 独立迁移，不能整份重跑含测试种子的 `init.sql`：

```powershell
docker cp scripts/migrations/ch04.sql mewhelp_mysql:/tmp/ch04.sql
docker exec mewhelp_mysql mysql --default-character-set=utf8mb4 -umewhelp_user -pmewhelp_pass mewhelp -e "source /tmp/ch04.sql"
```

终端 2，启动本地知识运行时：

```powershell
$env:DEBUG='false'
$env:HF_HOME='D:\MewHelp AI\.models\huggingface'
$env:HF_HUB_OFFLINE='1'
$env:TRANSFORMERS_OFFLINE='1'
python -m uvicorn knowledge_runtime.main:app --host 127.0.0.1 --port 8010
```

终端 3，首次或知识变更后重建索引：

```powershell
$env:DEBUG='false'
python scripts/knowledge_cli.py ingest-docs
python scripts/knowledge_cli.py reindex-knowledge
```

终端 4，启动聊天应用：

```powershell
$env:DEBUG='false'
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

浏览器访问 `http://127.0.0.1:8000/static/chat.html`。若 8000 被占用，可改用 `--port 8001`，并访问对应端口。

本章 Workflow 验收重点：政策/商品问题会先经过知识检索和置信度闸；订单、物流、售后问题由受限 ReAct Agent 调用既有工具；投诉会显示独立的“转人工”和“建工单”按钮。转人工只做前端模拟，不请求后端；建工单只有点击后才调用 `POST /api/chat/actions/create-ticket`，请求成功后返回工单号并锁定该按钮。LangGraph checkpoint 默认写入 `.data/workflow-checkpoints.db`，部署到多实例前需替换为共享 checkpointer。

## 第六章正式分流器

Workflow 按固定顺序执行 `resolve_reference -> rewrite_query -> classify_intent -> route_intent`。分类结果是七类业务意图加 `other`，输出字段固定为 `intent` 和 `confidence`；非法 JSON 或低置信度结果进入 `other` 澄清话术。物流、订单和其他业务数据问题直接进入 Agent，商品咨询先检索知识库；退款退货、售后先确认订单，再做检索侧 Query 扩写、政策检索和置信度闸，证据不足时拒答并写入低置信度问题池。

带指代的消息会结合当前会话历史补全为独立问题，但订单号只有来自原始消息或用户点击确认的订单选择才会进入业务上下文。没有订单号时，聊天流发送 `order_options` 事件，页面显示固定演示订单卡片；点击卡片后页面向 `POST /api/chat/order-selection` 提交 `{session_id, order_id}`，再用同一 `session_id` 续跑 `POST /api/chat/stream`。退款原因表单只有五个固定选项（质量问题、与描述不符、不想要了、商品损坏、其他），选择只保存在当前页面上下文，不会自动创建工单。投诉返回两个互相独立的按钮：转人工只显示前端模拟问候，建工单在用户确认后才调用工单接口。

第六章离线验收使用标注样例和内存 fake 依赖，不请求外部模型。完整验证命令如下：

```powershell
python -m pytest tests/integration/test_ch06_acceptance.py -q
python -m pytest -q
node --test tests/frontend/*.test.mjs
git diff --check
```

标注样例位于 `tests/evals/ch06_router_samples.jsonl`，过程记录位于 `dev-notes/ch06.md`；订单选择器和退款表单的浏览器行为可直接在聊天页输入“我要退款”验证。

本章确定性验收命令：

```powershell
$env:OPENAI_API_BASE='http://127.0.0.1:9999/v1' # 测试替身地址，仅用于 fake 依赖测试
$env:OPENAI_API_KEY='test-key'
$env:MODEL_NAME='test-model'
$env:DATABASE_URL='sqlite+aiosqlite:///./.data/ch05-test.db'
python -m pytest tests/integration/test_ch05_acceptance.py -q
node --test tests/frontend/chat-actions.test.mjs
```

真实浏览器验收步骤见 `tests/browser/test_workflow_actions.md`；需要先启动 MySQL、Milvus、Knowledge Runtime 和应用。当前仓库未强制安装 Playwright，浏览器网络/布局检查需在本地浏览器按清单执行。

## 使用与验证

- 输入“邮费咋算”：应出现“知识库检索”徽章、运费答案和可点击引用。
- 输入“MEW-X100多少瓦”：应回答 65W，并可从引用跳回型号规格原文。
- 输入“MEW-X300支持什么接口”：知识不足时应明确拒答，不生成虚假引用，并写入低置信度问题池。
- 点击回答左下角的满意或不满意：首次点击后锁定并显示“已反馈”；该信号当前仅保存在浏览器 `localStorage`。

引用来源来自 MySQL，不从 Milvus 正文或浏览器缓存读取。桌面端显示右侧抽屉，移动端显示底部面板。

## 离线评估

```powershell
$env:DEBUG='false'
python scripts/evaluate_ch04.py --dataset evals/ch04/retrieval-v1.jsonl --output reports/ch04
```

稳定入口为 `reports/ch04/latest.md` 和 `latest.json`。报告包含 Dense、BM25、Hybrid、Hybrid+Rerank 四策略的 Recall@K、MRR、拒答率和 Faithfulness，以及 query 类型/难度分桶。评估依赖远程 LLM 的 Query 改写与裁判，同一数据集重跑可能有数值波动；线上阈值以 `.env` 和 `app/config.py` 的已评审值为准，不能由单次波动结果自动覆盖。

## Langfuse 可观测性

本项目使用自托管 Langfuse，不需要 Langfuse 厂商账号或额外的模型 API。模型 API 仍由客服应用现有的 `OPENAI_API_BASE` / `OPENAI_API_KEY` 配置提供；Langfuse 项目密钥只用于把 trace 上报到本地 Langfuse，以及读取用量面板。

首次启用前，在 `.env` 配置 Langfuse 自身依赖的 PostgreSQL、ClickHouse、对象存储账号和 `LANGFUSE_NEXTAUTH_SECRET`、`LANGFUSE_SALT`、`LANGFUSE_ENCRYPTION_KEY` 等部署密钥（可按 `.env.example` 生成独立随机值）。启动 Langfuse 容器后访问 `http://localhost:3000`，创建本地账号和项目，在项目设置中生成 API keys。不要把密钥提交到 Git 或粘贴到聊天中。

将项目 API keys 写入本机 `.env`，并设置：

```dotenv
LANGFUSE_ENABLED=true
LANGFUSE_HOST=http://localhost:3000
LANGFUSE_PUBLIC_KEY=<本地 Langfuse 项目的 public key>
LANGFUSE_SECRET_KEY=<本地 Langfuse 项目的 secret key>
```

宿主机直接运行的客服应用使用 `http://localhost:3000`；若客服应用也运行在 Compose 容器中，使用服务地址 `http://langfuse-web:3000`。改完 `.env` 后重启客服应用使配置生效，再在聊天页发起请求；trace 会出现在本地 Langfuse 项目中，`/admin` 的意图用量面板也复用这组 Langfuse 项目密钥。当前默认 `LANGFUSE_ENABLED=false` 且项目 keys 为空，所以未配置前不会有 trace。

## 停止与备份

在运行 Uvicorn 的终端按 `Ctrl+C`。停止基础设施但保留数据：

```powershell
docker compose stop mysql milvus-standalone minio etcd
```

不要用 `docker compose down -v`，除非明确要删除 MySQL、Milvus、MinIO 和 etcd 数据卷。升级或重建前至少备份 MySQL；Milvus 可由 `knowledge_chunks` 重建。`.data/knowledge.db` 是旧 Milvus Lite 迁移备份，不参与生产运行，也不要删除。

## 常见问题

- `debug Input should be a valid boolean`：当前终端继承了非法 `DEBUG` 值，执行 `$env:DEBUG='false'` 后重试。
- Runtime 连接失败：检查 `http://127.0.0.1:8010/health` 和 `docker compose ps`。
- 引用点开 404：确认 MySQL 原文行仍存在，且应用连接的是与建库任务相同的数据库。
- 已有 MySQL 报缺表：备份后执行 `scripts/migrations/ch04.sql`；不要重跑含种子数据的整份 `scripts/init.sql`，也不要删除现有数据卷来规避迁移。
