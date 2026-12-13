<div align="center">

<img src="docs/assets/hero-banner.png" alt="E-Commerce After-Sales AI Agent" width="100%" />

<br />

<h3>面向生产级电商售后场景的确定性工作流 + 有界 ReAct 多智能体客服与知识飞轮系统</h3>

<p>
  <b>简体中文</b> &nbsp;|&nbsp; <a href="README_EN.md">English</a>
</p>

<p>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/Python-3.10+-38BDF8?style=flat-square&labelColor=0F172A&logo=python&logoColor=white" alt="Python" /></a>
  <a href="https://fastapi.tiangolo.com/"><img src="https://img.shields.io/badge/FastAPI-SSE_Stream-10B981?style=flat-square&labelColor=0F172A&logo=fastapi&logoColor=white" alt="FastAPI" /></a>
  <a href="https://github.com/langchain-ai/langgraph"><img src="https://img.shields.io/badge/LangGraph-Hybrid_Workflow-6366F1?style=flat-square&labelColor=0F172A" alt="LangGraph" /></a>
  <a href="https://milvus.io/"><img src="https://img.shields.io/badge/Milvus_3.0-Hybrid_RAG-0EA5E9?style=flat-square&labelColor=0F172A" alt="Milvus" /></a>
  <a href="https://modelcontextprotocol.io/"><img src="https://img.shields.io/badge/MCP-Streamable_HTTP-818CF8?style=flat-square&labelColor=0F172A" alt="MCP" /></a>
  <a href="https://langfuse.com/"><img src="https://img.shields.io/badge/Langfuse-v4_Tracing-F59E0B?style=flat-square&labelColor=0F172A" alt="Langfuse" /></a>
  <a href="https://pytorch.org/"><img src="https://img.shields.io/badge/PyTorch-RoBERTa_17--Class-64748B?style=flat-square&labelColor=0F172A&logo=pytorch&logoColor=white" alt="PyTorch" /></a>
</p>

<p>
  <a href="#-核心能力">核心能力</a> &nbsp;·&nbsp;
  <a href="#-界面预览">界面预览</a> &nbsp;·&nbsp;
  <a href="#-系统架构">系统架构</a> &nbsp;·&nbsp;
  <a href="#-分层记忆与数据飞轮">核心机制</a> &nbsp;·&nbsp;
  <a href="#-评测基准">评测基准</a> &nbsp;·&nbsp;
  <a href="#-快速开始">快速开始</a> &nbsp;·&nbsp;
  <a href="#-文档与目录">文档索引</a>
</p>

</div>

<br />

<div align="center">
<table>
  <tr>
    <td align="center" width="25%">
      <h3>95.3%</h3>
      <sub><b>线上知识库 Recall@5</b><br />BGE-M3 + BM25 + RRF 混合检索</sub>
    </td>
    <td align="center" width="25%">
      <h3>100%</h3>
      <sub><b>库外问题拒答率</b><br />三信号合取门控 + Self-Check</sub>
    </td>
    <td align="center" width="25%">
      <h3>97.25%</h3>
      <sub><b>主题分类 Micro-F1</b><br />17 类 RoBERTa 多标签微调</sub>
    </td>
    <td align="center" width="25%">
      <h3>8 → 6</h3>
      <sub><b>确定性状态机路由</b><br />有界 ReAct + HITL 工单审批</sub>
    </td>
  </tr>
</table>
</div>

> [!TIP]
> **为什么采用“确定性 Workflow + 有界 Agent”混合架构？**  
> 在电商售后这类高合规场景中，查单、查政策、证据不足拒答与创建工单绝不能依赖 LLM 自由发挥。本系统由 **LangGraph** 强约束主干流转与风控红线，仅在证据充分时交由步数/Token 有界的 ReAct Agent 组织回复与按需调用 MCP 工具。

---

## ✨ 核心能力

<table width="100%">
  <tr>
    <td width="50%" valign="top">
      <h4>🔀 混合状态机与人机协同（HITL）</h4>
      <ul>
        <li><b>两级意图识别</b>：规则 Fast-Path 直通高频确定性请求，LLM 结构化输出 8 类意图（置信度 <code>&lt;0.70</code> 自动降级），结合业务上下文收束至 6 条执行路由。</li>
        <li><b>有界执行与风控审批</b>：<code>agent_node</code> 硬限 <code>max_steps=4 / max_tokens=6000</code> 并拦截重复工具调用；写操作工单走 LangGraph <code>interrupt</code> 挂起人工确认。</li>
      </ul>
      <sub>源码：<a href="app/workflow/graph.py">graph.py</a> · <a href="app/workflow/intent.py">intent.py</a> · <a href="app/workflow/agent_loop.py">agent_loop.py</a></sub>
    </td>
    <td width="50%" valign="top">
      <h4>🔍 混合检索与两级幻觉治理</h4>
      <ul>
        <li><b>独立检索服务</b>：基于 Milvus 3.0（<code>BAAI/bge-m3</code> 稠密 + 中文 <code>BM25</code> 稀疏）+ <b>RRF 融合</b> + <code>BAAI/bge-reranker-v2-m3</code> 精排。</li>
        <li><b>双重拒答闭环</b>：第一级由网格校准的三信号合取门控过滤弱证据，第二级由 Pydantic 强约束 <b>LLM Self-Check</b> 校验，证据不足自动拒答并回流待审池。</li>
      </ul>
      <sub>源码：<a href="knowledge_runtime/">knowledge_runtime/</a> · <a href="app/knowledge/generation_control.py">generation_control.py</a></sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h4>🧠 三层动态上下文投影与异步摘要</h4>
      <ul>
        <li><b>视图与原文彻底隔离</b>：数据库与 Checkpointer 永久保存完整历史；每次推理动态投影 <code>history_ctx</code>（去工具噪声，供改写）与 <code>model_ctx</code>（供 Agent）。</li>
        <li><b>分层压缩不卡首字</b>：近期完整轮保真、中期助手回复截断 80 字 + 工具结果占位折叠、远期由后台异步锁执行 append-only 分段摘要。</li>
      </ul>
      <sub>源码：<a href="app/services/context_manager.py">context_manager.py</a> · <a href="app/services/summary_service.py">summary_service.py</a></sub>
    </td>
    <td width="50%" valign="top">
      <h4>🔄 数据飞轮、可观测与主题微调</h4>
      <ul>
        <li><b>持久化租约 Worker</b>：基于 <code>SKIP LOCKED</code> 异步拉取拒答与点踩反馈，自动归并标准化并送入知识运营台审核，发布即自动同步向量库。</li>
        <li><b>17 类 RoBERTa 分类与 Langfuse</b>：微调 <code>chinese-roberta-wwm-ext</code> 定位知识缺口，SHA-256 校验后独立部署 CPU 推理；Langfuse v4 Fail-Open 追踪全链路成本。</li>
      </ul>
      <sub>源码：<a href="app/jobs/runner.py">jobs/runner.py</a> · <a href="topic_training/">topic_training/</a> · <a href="topic_runtime/">topic_runtime/</a></sub>
    </td>
  </tr>
</table>

---

## 🖥️ 界面预览

### 1. 智能客服对话工作台 · 证据溯源与 HITL 审批

<div align="center">
  <img src="docs/assets/ui-chat-preview.png" alt="Smart After-Sales Chat Workspace" width="96%" />
  <br />
  <sub>
    <i>界面设计预览 · 实时展示工作流状态胶囊、检索引用标注 <code>[1][2]</code>、可信度门控与工单人工确认卡片（参考实现：<a href="static/chat.html">static/chat.html</a>）</i>
  </sub>
</div>

<br />

### 2. 知识运营审核台 · 数据飞轮与 17 类主题缺口看板

<div align="center">
  <img src="docs/assets/ui-ops-console.png" alt="Knowledge Ops and Data Flywheel Console" width="96%" />
  <br />
  <sub>
    <i>界面设计预览 · 聚合检索/分类核心指标、低置信待审队列一键回写 Milvus、RoBERTa 主题缺口分布与 Langfuse 成本延迟趋势（参考实现：<a href="static/admin.html">static/admin.html</a>）</i>
  </sub>
</div>

---

## 🏗️ 系统架构

<div align="center">
  <img src="docs/assets/architecture-overview.png" alt="System Architecture Overview" width="98%" />
</div>

<br />

### 架构选型权衡

| 维度 | 纯 ReAct 自由 Agent | 纯静态规则 Workflow | **本系统（混合 Workflow + 有界 Agent）** |
| :--- | :--- | :--- | :--- |
| **必经风控（查单 / 拒答 / 审批）** | 依赖 Prompt 软约束，存在跳步与越权风险 | 强约束，但难以处理复合追问 | **状态机硬约束必经节点 + `interrupt` 人工审批** |
| **复杂工具协同与多轮理解** | 灵活度高，但易死循环、Token 失控 | 扩展成本高，规则爆炸 | **有界 ReAct（`≤4` 步 / `6k` Token + 去重）按需调 MCP** |
| **可观测与可迭代性** | 黑盒推理难定界归因 | 链路清晰但缺乏数据驱动 | **节点级 Langfuse 追踪 + 评测校准 + 飞轮闭环** |

<details>
<summary><b>展开查看 LangGraph 完整节点状态机（Mermaid 源码）</b></summary>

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

## ⚙️ 分层记忆与数据飞轮

<div align="center">
  <img src="docs/assets/memory-and-flywheel.png" alt="Three-Layer Context Projection and Closed-Loop Data Flywheel" width="98%" />
</div>

<table width="100%">
  <tr>
    <td width="50%" valign="top">
      <b>三层上下文投影（<code>ContextManager</code>）</b>
      <ul>
        <li><b>Layer 1（近期窗口）</b>：按完整“用户 + 助手”轮次保留原文，超出预算整轮裁剪。</li>
        <li><b>Layer 2（中期半压缩）</b>：保留用户提问，助手回复截断至 80 字，工具 JSON 折叠为轻量占位符。</li>
        <li><b>Layer 3（远期摘要）</b>：后台 <code>SummaryService</code> 按会话加锁执行 append-only 追加摘要，零首字延迟损耗。</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <b>闭环数据飞轮（<code>Worker + Topic Runtime</code>）</b>
      <ul>
        <li><b>低置信沉淀</b>：门控拒答与用户负反馈自动写入 <code>LowConfidenceQuestion</code>。</li>
        <li><b>租约批处理</b>：持久化 Worker 借助数据库行锁异步归并、清洗并生成标准 FAQ 草稿。</li>
        <li><b>缺口定位与回写</b>：17 类 RoBERTa 聚合缺口主题分布，运营审核通过后自动向量化同步至 Milvus。</li>
      </ul>
    </td>
  </tr>
</table>

---

## 📊 评测基准

<div align="center">
  <img src="docs/assets/benchmark-charts.png" alt="Verified RAG and Topic Classification Benchmarks" width="98%" />
</div>

<details open>
<summary><b>展开查看详细实测指标表（50 题检索基准 · 68 题线上排查 · 161 题主题测试集）</b></summary>

#### 1. 五桶检索与拒答基准（`evals/ch04/retrieval-v1.jsonl`，详见 [reports/ch04/latest.md](reports/ch04/latest.md)）

| 检索策略 | Recall@1 | Recall@5 | Recall@10 | MRR@10 | Answer Coverage | Unknown Refusal | Faithfulness |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense` (`BAAI/bge-m3`) | 70.0% | 91.3% | 92.5% | 87.1% | 92.5% | 90.0% | 88.0% |
| `bm25` | 71.3% | 90.0% | 90.0% | 86.7% | 90.0% | 90.0% | 88.0% |
| `hybrid` (RRF) | 71.3% | **92.5%** | 92.5% | 88.8% | **92.5%** | 90.0% | 88.0% |
| `hybrid_rerank` (+BGE-Reranker) | **76.3%** | 91.3% | **92.5%** | **90.8%** | 87.5% | **100.0%** | **88.0%** |

#### 2. 线上知识库真实召回排查（68 题，详见 [reports/ch09/knowledge-recall-audit.md](reports/ch09/knowledge-recall-audit.md)）

| 策略 | Recall@1 | Recall@5 | Recall@10 | MRR@10 |
| :--- | ---: | ---: | ---: | ---: |
| `dense` | 89.1% | 95.3% | 95.3% | 93.8% |
| `bm25` | 85.9% | 95.3% | 95.3% | 92.2% |
| `hybrid` | **90.6%** | **95.3%** | **95.3%** | **94.5%** |
| `hybrid_rerank` | 89.1% | 95.3% | 95.3% | 93.8% |

#### 3. 17 类多标签主题分类模型（`hfl/chinese-roberta-wwm-ext`，详见 [reports/ch10/evaluation-summary.md](reports/ch10/evaluation-summary.md)）

| 评估阶段 | 样本数 | Macro-F1 | Micro-F1 | Exact Match |
| :--- | ---: | ---: | ---: | ---: |
| 验证集基准阈值（`0.50`） | 161 | 96.26% | — | — |
| 验证集校准阈值（`0.30`） | 161 | 96.68% | — | — |
| **独立测试集（`0.30`）** | **161** | **97.14%** | **97.25%** | **154 / 161 (95.65%)** |

</details>

---

## 🚀 快速开始

### 1. 配置环境与一键启动

```bash
# 1. 复制并配置环境变量（填入 OPENAI_API_BASE / OPENAI_API_KEY / MODEL_NAME）
cp .env.example .env

# 2. Docker Compose 一键启动 MySQL、Milvus、MCP Servers、Langfuse、App 与 Worker
docker compose up -d

# 3. 或本地开发启动主服务与单元测试
pip install -r requirements.txt
python main.py
pytest tests/unit/ -v
```

### 2. 核心服务端口矩阵

| 服务组件 | 端口 | 职责与访问入口 |
| :--- | :---: | :--- |
| **Main App & Ops Console** | `8000` | 流式对话 API · Swagger `/docs` · 运营审核台 `/admin` |
| **Knowledge Runtime** | `8010` | `BAAI/bge-m3` 向量化 + `bge-reranker-v2-m3` 精排推理服务 |
| **Topic Runtime** | `8020` | 17 类 RoBERTa 多标签主题分类 CPU 推理服务（SHA-256 校验） |
| **MCP Tool Servers** | `9101` / `9102` | `logistics-mcp`（物流查询）· `after-sales-mcp`（订单与售后工单） |
| **Infra & Observability** | `19530` / `3306` / `3000` | Milvus 3.0 Standalone · MySQL 8.0 · Langfuse v4 观测看板 |

---

## 📁 文档与目录

<details>
<summary><b>展开查看完整仓库目录结构</b></summary>

```text
.
├── app/
│   ├── api/                 # FastAPI SSE 聊天接口、退货申请与知识运营后台路由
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
├── docs/assets/             # README 可视化配图与评测图表
├── tests/                   # 单元测试、集成测试与端到端测试
├── docker-compose.yml       # 全栈容器编排
└── main.py                  # FastAPI 主入口
```

</details>

- 📖 [用户使用指南](docs/USER_GUIDE.md) · [知识运营台使用说明](docs/知识运营台使用说明.md) · [验收测试指南](docs/acceptance-test-guide.md)
- 📈 [Langfuse 可观测看图指南](docs/LANGFUSE_中文看图说明.md) · [主题分类使用说明](docs/CH10_主题分类使用说明.md)

### 🗺️ Roadmap

- [x] LangGraph 8 类意图 6 路混合状态机与 `interrupt` 人工工单审批
- [x] Milvus 3.0 混合检索（BGE-M3 + BM25 + RRF）+ Reranker 与两级幻觉拒答
- [x] 三层动态上下文投影、后台异步摘要与持久化数据飞轮 Worker
- [x] 17 类 RoBERTa 多标签主题分类模型微调与独立 CPU 服务
- [ ] 支持多模态商品破损图片质检节点与自动理赔定损链路
- [ ] 引入 ONNX Runtime / INT8 量化进一步压缩主题分类与重排推理延迟
