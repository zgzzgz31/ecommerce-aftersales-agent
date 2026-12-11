# E-Commerce After-Sales AI Agent & RAG System

面向电商售后场景的高可靠智能客服与知识运营系统，采用 **确定性 Workflow + 有界 ReAct Agent** 混合编排架构，打通 **混合检索精排、两级幻觉拒答门控、人工审批（HITL）、三层动态上下文记忆、MCP 工具生态、可观测数据飞轮与多标签主题分类** 全链路闭环。

---

## 核心架构

系统在对话主链路上用 **LangGraph** 对业务红线与推理自由度进行显式切分：必经的指代消解、意图分流、知识检索/订单槽位校验、置信度门控与高风险工单审批由状态机硬约束；仅在证据齐备或需灵活查单时交由受步数与 Token 上限约束的 `agent_node`（默认 `max_steps=4`、`max_tokens=6000`，含重复工具调用拦截）完成生成。

```mermaid
flowchart TD
    S(["START"]) --> RR["resolve_reference<br/>指代消解"]
    RR --> RQ["rewrite_query<br/>查询改写"]
    RQ --> CI["classify_intent<br/>规则 Fast-Path + LLM JSON 8 类意图"]
    CI --> RI["route_intent<br/>6 路条件分流"]

    RI -->|knowledge| KR["knowledge_retrieval<br/>BGE-M3 + BM25 + RRF + Reranker"]
    RI -->|refund| RS["refund_order_slot<br/>订单槽位校验"]
    RI -->|business| AG["agent_node<br/>有界 ReAct + MCP 工具"]
    RI -->|complaint| CR["complaint_response<br/>投诉安抚与转人工"]
    RI -->|chitchat| CH["chitchat_response"]
    RI -->|other| OT["other_response"]

    RS -->|缺失订单号| RO["refund_order_options"]
    RS -->|已选订单| RL["refund_order_lookup -> refund_query_expansion -> refund_policy_retrieval"]
    RL --> CG["confidence_gate<br/>三信号合取门控 + LLM Self-Check"]
    KR --> CG

    CG -->|知识不足 / 服务不可用| RF["refusal_response<br/>拒答并沉淀低置信池"]
    CG -->|通过校验| AG

    AG -->|terminal_reason == ticket_pending| TC["ticket_confirmation<br/>LangGraph interrupt 人工审批"]
    AG -->|完成答复| LE["log_event -> END"]

    TC --> LE
    RF --> LE
    CR --> LE
    CH --> LE
    OT --> LE
    RO --> LE
```

---

## 核心技术亮点

- **Workflow + Bounded Agent 混合编排**（[graph.py](app/workflow/graph.py)、[intent.py](app/workflow/intent.py)、[agent_loop.py](app/workflow/agent_loop.py)）
  - **两级意图分类与 6 路细粒度路由**：规则 Fast-Path 直接拦截高确定性话术以降低首字延迟与 LLM 开销，其余输入经 LLM 结构化输出 `8` 类意图（`logistics` / `order` / `product_consultation` / `refund_return` / `after_sales` / `complaint` / `chitchat` / `other`，置信度 `< 0.70` 兜底降级），再结合语境（政策询问 vs 进度查询 vs 明确建单）分流至 `6` 条执行链路。
  - **工具标准化与人机协同审批**：物流查询与售后能力通过 **MCP（Streamable HTTP）** 服务（`logistics-mcp:9101`、`after-sales-mcp:9102`）解耦暴露；创建售后工单等写操作进入 `ticket_confirmation`，借助 LangGraph `interrupt` 挂起等待人工 `confirm / cancel`。
- **混合检索与精排服务**（[knowledge_runtime/](knowledge_runtime/)、[retrieval.py](app/knowledge/retrieval.py)）
  - 独立部署 `Knowledge Runtime`，基于 **Milvus 3.0 Standalone**（内置中文分词与 `BM25` 稀疏检索 + `BAAI/bge-m3` 稠密向量检索）配合 **RRF（Reciprocal Rank Fusion）** 融合召回，再经 **`BAAI/bge-reranker-v2-m3`** 精排，并对高匹配 FAQ 问题相似度做保护重排。
- **两级幻觉治理与拒答闭环**（[generation_control.py](app/knowledge/generation_control.py)、[confidence-threshold-v1.json](evals/ch09/confidence-threshold-v1.json)）
  - **第一级（机械门控）**：基于 `rerank_top1` 最低分、有效证据条数、Top1-Top2 分差三信号合取门控过滤弱相关上下文（阈值由评估脚本网格校准）。
  - **第二级（LLM Self-Check）**：结构化 Pydantic 校验检索证据是否足以支撑作答，不足则触发拒答兜底、提供转人工入口，并将低置信问题自动写入 `LowConfidenceQuestion` 待审池。
- **三层动态上下文管理与后台异步摘要**（[context_manager.py](app/services/context_manager.py)、[summary_service.py](app/services/summary_service.py)）
  - 通过 `ContextManager` 在不篡改数据库全量历史的前提下按需投影两套视图：`history_context_messages`（去除了工具 JSON 噪声，专供指代消解与改写）和 `model_context_messages`：
    1. **Layer 1**：按完整“用户 + 助手”轮次保留最近原文窗口，超出 Token 预算按整轮裁剪；
    2. **Layer 2**：中间历史保留用户原话，助手长回复截断至前 80 字，工具输出压缩为轻量占位符；
    3. **Layer 3**：由 `SummaryService` 加同会话异步锁在后台执行 append-only 分段摘要，不阻塞前台 SSE 流式输出。
- **数据飞轮、可观测与 17 类主题分类模型**（[jobs/runner.py](app/jobs/runner.py)、[topic_training/](topic_training/)、[topic_runtime/](topic_runtime/)）
  - 持久化异步 Worker 基于租约锁（`with_for_update(skip_locked=True)`）拉取低置信问题与点踩反馈，自动归并标准化并送入知识运营审核台（`static/admin.html`），审核发布后自动向量化回写知识库。
  - 集成 **Langfuse** 追踪各阶段耗时、意图分布与 Token/成本统计（Fail-Open 设计，服务不可用时不影响主对话）。
  - 旁路基于 `hfl/chinese-roberta-wwm-ext` 全参微调 **17 类多标签主题分类器**（`2587` 训练 / `161` 验证 / `161` 测试），经验证集阈值定标（`0.30`）与 SHA-256 清单校验后由独立 CPU 服务（`topic_runtime`）运行，用于分析知识库覆盖缺口与线上问题分布。

---

## 评测与实测表现

### 1. 检索与生成基准评测（50 题五桶数据集：`evals/ch04/retrieval-v1.jsonl`）

> 评测桶包含 `A_policy`（政策规则）、`B_model`（型号参数）、`C_colloquial`（口语问法）、`D_unknown`（库外拒答控制）、`E_multi`（多条件复合），详细数据见 [reports/ch04/latest.md](reports/ch04/latest.md)。

| 检索策略 | Recall@1 | Recall@5 | Recall@10 | MRR@10 | Answer Coverage | Unknown Refusal | Faithfulness |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense` (`BAAI/bge-m3`) | 70.0% | 91.3% | 92.5% | 87.1% | 92.5% | 90.0% | 88.0% |
| `bm25` | 71.3% | 90.0% | 90.0% | 86.7% | 90.0% | 90.0% | 88.0% |
| `hybrid` (RRF) | 71.3% | **92.5%** | 92.5% | 88.8% | **92.5%** | 90.0% | 88.0% |
| `hybrid_rerank` (+BGE-Reranker) | **76.3%** | 91.3% | **92.5%** | **90.8%** | 87.5% | **100.0%** | **88.0%** |

### 2. 线上知识库真实召回排查（68 题：`reports/ch09/knowledge-recall-audit.md`）

| 策略 | Recall@1 | Recall@5 | Recall@10 | MRR@10 |
| :--- | ---: | ---: | ---: | ---: |
| `dense` | 89.1% | 95.3% | 95.3% | 93.8% |
| `bm25` | 85.9% | 95.3% | 95.3% | 92.2% |
| `hybrid` | **90.6%** | **95.3%** | **95.3%** | **94.5%** |
| `hybrid_rerank` | 89.1% | 95.3% | 95.3% | 93.8% |

### 3. 17 类多标签主题分类模型（`reports/ch10/evaluation-summary.md`）

| 评估阶段 | 样本数 | Macro-F1 | Micro-F1 | Exact Match |
| :--- | ---: | ---: | ---: | ---: |
| 验证集基准阈值（`0.50`） | 161 | 96.26% | - | - |
| 验证集校准阈值（`0.30`） | 161 | 96.68% | - | - |
| **独立测试集（`0.30`）** | **161** | **97.14%** | **97.25%** | **154 / 161 (95.65%)** |

---

## 界面展示

| 智能客服与工单审批交互窗口 | 知识运营与数据飞轮审核台 |
| :---: | :---: |
| ![用户对话界面](reports/ch09/operations-user-window-v3.png) | ![知识运营控制台](reports/ch09/operations-console.png) |

---

## 技术栈

| 类别 | 组件与技术 |
| :--- | :--- |
| **Web 与服务** | Python 3.10+、FastAPI、Uvicorn、SSE (`sse-starlette`)、Pydantic v2 |
| **Agent 编排** | LangGraph（StateGraph、Checkpointer、`interrupt`）、LangChain |
| **检索与向量库** | Milvus 3.0 Standalone（Dense + BM25 + RRF）、`BAAI/bge-m3`、`BAAI/bge-reranker-v2-m3` |
| **工具协议** | MCP (Model Context Protocol, Streamable HTTP) |
| **数据存储** | MySQL 8.0（SQLAlchemy Async + aiomysql）、MinIO、etcd |
| **可观测与微调** | Langfuse v4（ClickHouse + Redis + Postgres）、PyTorch、Transformers (`chinese-roberta-wwm-ext`) |
| **部署与测试** | Docker、Docker Compose、Pytest（`unit` / `integration` / `e2e`） |

---

## 项目结构

```text
.
├── app/
│   ├── api/                 # FastAPI 聊天流式接口、退货申请与知识运营后台路由
│   ├── workflow/            # LangGraph 状态机、8 类意图分流、有界 ReAct、Checkpointer
│   ├── knowledge/           # 文档切分、混合检索客户端、三信号门控、Self-Check、去重与抽取
│   ├── services/            # ChatService、三层上下文管理、异步摘要、工单/退货服务
│   ├── observability/       # Langfuse 追踪集成、脱敏日志、成本与意图统计
│   ├── jobs/                # 持久化后台 Worker（低置信池标准化、自动向量化）
│   ├── models/              # SQLAlchemy ORM 与 Pydantic 请求/响应模型
│   ├── repositories/        # 数据访问层
│   ├── prompts/             # 对话、意图识别、查询改写、自检与摘要 Prompt
│   └── worker.py            # 后台 Worker 进程入口
├── knowledge_runtime/       # 独立向量化、Milvus 混合检索与 BGE-Reranker 推理服务
├── mcp_servers/             # 物流查询与售后工具 MCP Server（9101 / 9102）
├── topic_training/          # RoBERTa 17 类多标签主题训练、阈值定标与制品导出
├── topic_runtime/           # SHA-256 校验与 CPU 主题分类推理服务
├── knowledge-sources/       # 示例电商售后规则与商品 FAQ Markdown 知识库
├── static/                  # 对话前端与知识运营后台页面
├── evals/                   # 检索、去重、抽取与阈值校准数据集
├── scripts/                 # 建表迁移、评测脚本、校准工具与端到端验证脚本
├── reports/                 # 评测基准报告与界面截图
├── tests/                   # 单元测试、集成测试与端到端测试
├── docker-compose.yml       # MySQL、Milvus、MCP、Langfuse 与 App/Worker 全栈编排
├── main.py                  # FastAPI 主入口
└── .env.example             # 环境变量模板
```

---

## 快速开始

### 1. 环境准备与配置

```bash
cp .env.example .env
# 编辑 .env，填入真实的大模型 OPENAI_API_BASE / OPENAI_API_KEY / MODEL_NAME
# 如需启用 Langfuse v4，请替换 .env 中的 LANGFUSE_* 随机密钥占位符
```

### 2. 启动基础中间件与服务

方式 A：使用 Docker Compose 一键拉起基础设施与应用服务（MySQL、Milvus、MCP Servers、Langfuse、App、Worker）：

```bash
docker compose up -d
```

方式 B：本地开发调试（需先启动 MySQL、Milvus 及所需 MCP/Knowledge Runtime 服务）：

```bash
pip install -r requirements.txt
python main.py
```

### 3. 服务端口说明

| 服务 | 默认端口 | 说明 |
| :--- | :--- | :--- |
| 主应用 API & 运营后台 | `8000` | Swagger 文档 `/docs`，知识运营台 `/admin` |
| Knowledge Runtime | `8010` | BGE-M3 向量编码与 Reranker 独立推理服务 |
| Topic Runtime | `8020` | RoBERTa 多标签主题分类 CPU 推理服务 |
| Logistics MCP Server | `9101` | 物流查询 MCP 工具服务 |
| After-Sales MCP Server | `9102` | 售后工单与订单 MCP 工具服务 |
| Milvus / MySQL / Langfuse | `19530` / `3306` / `3000` | 向量检索、关系库与可观测看板 |

### 4. 运行测试

```bash
# 运行单元测试（无外部依赖）
pytest tests/unit/ -v

# 运行知识库离线数据校验
python -m pytest tests/unit/test_ch04_dataset.py -q
```

---

## 相关文档

- [用户使用指南](docs/USER_GUIDE.md)
- [知识运营台使用说明](docs/知识运营台使用说明.md)
- [验收测试指南](docs/acceptance-test-guide.md)
- [Langfuse 可观测看图指南](docs/LANGFUSE_中文看图说明.md)
- [主题分类使用说明](docs/CH10_主题分类使用说明.md)
