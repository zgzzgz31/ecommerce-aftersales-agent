<div align="center">

<img src="docs/assets/hero-banner.png" alt="E-Commerce After-Sales AI Agent" width="100%" />

# E-Commerce After-Sales AI Agent & RAG System

**面向电商售后场景的高可靠智能客服与知识运营系统**  
采用 **确定性 Workflow + 有界 ReAct Agent** 混合编排，打通混合检索、两级拒答门控、人工审批（HITL）、三层动态记忆与闭环数据飞轮。

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-SSE_Stream-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![LangGraph](https://img.shields.io/badge/LangGraph-Hybrid_Agent-1C3C3C?style=flat-square)](https://github.com/langchain-ai/langgraph)
[![Milvus](https://img.shields.io/badge/Milvus_3.0-Hybrid_RAG-00A1EA?style=flat-square)](https://milvus.io/)
[![MCP](https://img.shields.io/badge/MCP-Streamable_HTTP-6366F1?style=flat-square)](https://modelcontextprotocol.io/)
[![Langfuse](https://img.shields.io/badge/Langfuse-Observability-F59E0B?style=flat-square)](https://langfuse.com/)
[![PyTorch](https://img.shields.io/badge/PyTorch-RoBERTa_17--Class-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)

</div>

---

## 核心亮点一览

| 混合编排与风控 | 混合检索与幻觉治理 | 分层上下文记忆 | 闭环飞轮与主题微调 |
| :--- | :--- | :--- | :--- |
| **8 类意图 → 6 路分流**状态机，必经流程由 Workflow 硬控，仅放行后交由有界 ReAct（`≤4` 步 / `6k` Token）+ **HITL `interrupt`** 工单审批 | **BGE-M3 + BM25 + RRF** 融合召回 + **BGE-Reranker-v2-m3** 精排；**三信号合取门控 + LLM Self-Check** 双重拒答兜底 | `ContextManager` 动态三层投影（完整轮窗口 / 半压缩 / 异步分段摘要），视图隔离避免工具噪声污染历史 | 持久化租约 Worker 回流低置信问题至审核台；**RoBERTa 17 类多标签分类**（Micro-F1 **97.25%**）定位知识缺口 |

---

## 界面展示（概念设计预览）

> 以下为系统前端交互与运营控制台的概念设计预览（实际可运行页面位于 [`static/chat.html`](static/chat.html) 与 [`static/admin.html`](static/admin.html)）。

| 智能客服对话、引用溯源与 HITL 工单审批 | 知识运营审核台与 17 类主题缺口飞轮 |
| :---: | :---: |
| <img src="docs/assets/ui-chat-preview.png" alt="Chat UI Preview" width="100%" /> | <img src="docs/assets/ui-ops-console.png" alt="Knowledge Ops Console Preview" width="100%" /> |
| *三栏工作台：实时展示工作流状态胶囊、检索引用 `[1][2]`、可信度校验与工单确认卡片* | *运营闭环看板：汇总评测指标、低置信待审队列、RoBERTa 主题缺口分布与 Langfuse 成本趋势* |

---

## 系统架构

<p align="center">
  <img src="docs/assets/architecture-overview.png" alt="System Architecture Overview" width="100%" />
</p>

<details>
<summary>展开查看 LangGraph 完整节点状态机（Mermaid）</summary>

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

</details>

---

## 核心机制图解：分层记忆与闭环飞轮

<p align="center">
  <img src="docs/assets/memory-and-flywheel.png" alt="Three-Layer Context Memory & Closed-Loop Data Flywheel" width="100%" />
</p>

- **混合状态机编排**：由 [graph.py](app/workflow/graph.py)、[intent.py](app/workflow/intent.py) 与 [agent_loop.py](app/workflow/agent_loop.py) 实现两级意图识别（Fast-Path + LLM `< 0.70` 兜底降级）、重复工具调用拦截，以及基于 LangGraph `interrupt` 的写操作人工审批。
- **两级幻觉治理**：[generation_control.py](app/knowledge/generation_control.py) 先执行三信号合取门控（[网格校准配置](evals/ch09/confidence-threshold-v1.json)），再通过 Pydantic 严格约束的 LLM Self-Check 验证依据充分性，不足则拒答并写入低置信待审池。
- **三层上下文与异步摘要**：[context_manager.py](app/services/context_manager.py) 与 [summary_service.py](app/services/summary_service.py) 在不改写数据库原始记录的情况下，投影 `history_ctx` 与 `model_ctx` 双视图，后台加锁 append-only 摘要不阻塞前台 SSE 首字输出。
- **持久化 Worker 与主题分类**：[jobs/runner.py](app/jobs/runner.py) 通过租约锁批量归并拒答/点踩问题；[topic_training/](topic_training/) 基于 `hfl/chinese-roberta-wwm-ext` 微调 17 类多标签分类器，经 SHA-256 校验后在 [topic_runtime/](topic_runtime/) 独立提供 CPU 推理。

---

## 实测评测数据

<details open>
<summary><b>1. 检索与生成基准评测（50 题五桶数据集：evals/ch04/retrieval-v1.jsonl）</b></summary>

> 涵盖 `A_policy`、`B_model`、`C_colloquial`、`D_unknown`、`E_multi` 五个测试桶，详见 [reports/ch04/latest.md](reports/ch04/latest.md)。

| 检索策略 | Recall@1 | Recall@5 | Recall@10 | MRR@10 | Answer Coverage | Unknown Refusal | Faithfulness |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense` (`BAAI/bge-m3`) | 70.0% | 91.3% | 92.5% | 87.1% | 92.5% | 90.0% | 88.0% |
| `bm25` | 71.3% | 90.0% | 90.0% | 86.7% | 90.0% | 90.0% | 88.0% |
| `hybrid` (RRF) | 71.3% | **92.5%** | 92.5% | 88.8% | **92.5%** | 90.0% | 88.0% |
| `hybrid_rerank` (+BGE-Reranker) | **76.3%** | 91.3% | **92.5%** | **90.8%** | 87.5% | **100.0%** | **88.0%** |

</details>

<details>
<summary><b>2. 线上知识库真实召回排查（68 题：reports/ch09/knowledge-recall-audit.md）</b></summary>

| 策略 | Recall@1 | Recall@5 | Recall@10 | MRR@10 |
| :--- | ---: | ---: | ---: | ---: |
| `dense` | 89.1% | 95.3% | 95.3% | 93.8% |
| `bm25` | 85.9% | 95.3% | 95.3% | 92.2% |
| `hybrid` | **90.6%** | **95.3%** | **95.3%** | **94.5%** |
| `hybrid_rerank` | 89.1% | 95.3% | 95.3% | 93.8% |

</details>

<details open>
<summary><b>3. 17 类多标签主题分类模型（reports/ch10/evaluation-summary.md）</b></summary>

| 评估阶段 | 样本数 | Macro-F1 | Micro-F1 | Exact Match |
| :--- | ---: | ---: | ---: | ---: |
| 验证集基准阈值（`0.50`） | 161 | 96.26% | - | - |
| 验证集校准阈值（`0.30`） | 161 | 96.68% | - | - |
| **独立测试集（`0.30`）** | **161** | **97.14%** | **97.25%** | **154 / 161 (95.65%)** |

</details>

---

## 技术栈

| 类别 | 组件与技术 |
| :--- | :--- |
| **Web 与服务** | Python 3.10+、FastAPI、Uvicorn、SSE (`sse-starlette`)、Pydantic v2 |
| **Agent 编排** | LangGraph（StateGraph、Checkpointer、`interrupt`）、LangChain |
| **检索与向量库** | Milvus 3.0 Standalone（Dense + BM25 + RRF）、`BAAI/bge-m3`、`BAAI/bge-reranker-v2-m3` |
| **工具协议** | MCP (Model Context Protocol, Streamable HTTP) |
| **数据与可观测** | MySQL 8.0（SQLAlchemy Async）、MinIO、etcd、Langfuse v4（ClickHouse + Redis） |
| **微调与部署** | PyTorch、Transformers (`chinese-roberta-wwm-ext`)、Docker Compose、Pytest |

---

## 快速开始

### 1. 配置环境变量并启动服务

```bash
cp .env.example .env
# 编辑 .env，填入 OPENAI_API_BASE / OPENAI_API_KEY / MODEL_NAME 等配置

# 方式 A：Docker Compose 一键启动全部中间件、MCP、Langfuse 与应用
docker compose up -d

# 方式 B：本地开发调试
pip install -r requirements.txt
python main.py
```

### 2. 服务端口与测试

| 服务 | 默认端口 | 说明 |
| :--- | :---: | :--- |
| 主应用 API & 运营后台 | `8000` | 接口文档 `/docs`，知识运营台 `/admin` |
| Knowledge Runtime / Topic Runtime | `8010` / `8020` | 向量重排推理服务 / 17 类主题分类 CPU 服务 |
| Logistics MCP / After-Sales MCP | `9101` / `9102` | 物流查询与售后工单 MCP 工具服务 |
| Milvus / MySQL / Langfuse | `19530` / `3306` / `3000` | 向量检索、关系存储与全链路观测看板 |

```bash
# 运行核心单元测试（无外部服务依赖）
pytest tests/unit/ -v
```

---

<details>
<summary><b>展开查看项目目录结构与详细文档链接</b></summary>

```text
.
├── app/
│   ├── api/                 # FastAPI 聊天流式接口、退货申请与知识运营后台路由
│   ├── workflow/            # LangGraph 状态机、8 类意图分流、有界 ReAct、Checkpointer
│   ├── knowledge/           # 文档切分、混合检索客户端、三信号门控、Self-Check、去重与抽取
│   ├── services/            # ChatService、三层上下文管理、异步摘要、工单/退货服务
│   ├── observability/       # Langfuse 追踪集成、脱敏日志、成本与意图统计
│   ├── jobs/                # 持久化后台 Worker（低置信池标准化、自动向量化）
│   ├── models/              # SQLAlchemy ORM 与 Pydantic 模型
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
├── reports/                 # 评测基准报告
├── docs/assets/             # README 可视化配图资源
├── tests/                   # 单元测试、集成测试与端到端测试
├── docker-compose.yml       # MySQL、Milvus、MCP、Langfuse 与 App/Worker 全栈编排
├── main.py                  # FastAPI 主入口
└── .env.example             # 环境变量模板
```

- [用户使用指南](docs/USER_GUIDE.md)
- [知识运营台使用说明](docs/知识运营台使用说明.md)
- [验收测试指南](docs/acceptance-test-guide.md)
- [Langfuse 可观测看图指南](docs/LANGFUSE_中文看图说明.md)
- [主题分类使用说明](docs/CH10_主题分类使用说明.md)

</details>
