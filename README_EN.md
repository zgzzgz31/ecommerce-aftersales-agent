<div align="center">

<img src="docs/assets/hero-banner.png" alt="E-Commerce After-Sales AI Agent" width="100%" />

<br />

<h3>Production-Grade Hybrid Workflow + Bounded ReAct Agent for E-Commerce After-Sales &amp; Knowledge Flywheel</h3>

<p>
  <a href="README.md">简体中文</a> &nbsp;|&nbsp; <b>English</b>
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
  <a href="#-key-capabilities">Capabilities</a> &nbsp;·&nbsp;
  <a href="#-interface-showcase">Showcase</a> &nbsp;·&nbsp;
  <a href="#-system-architecture">Architecture</a> &nbsp;·&nbsp;
  <a href="#-context-memory--data-flywheel">Core Mechanisms</a> &nbsp;·&nbsp;
  <a href="#-benchmarks">Benchmarks</a> &nbsp;·&nbsp;
  <a href="#-quick-start">Quick Start</a> &nbsp;·&nbsp;
  <a href="#-documentation">Docs</a>
</p>

</div>

<br />

<div align="center">
<table>
  <tr>
    <td align="center" width="25%">
      <h3>95.3%</h3>
      <sub><b>Live KB Recall@5</b><br />BGE-M3 + BM25 + RRF Hybrid RAG</sub>
    </td>
    <td align="center" width="25%">
      <h3>100%</h3>
      <sub><b>Unknown Refusal Rate</b><br />3-Signal Gate + LLM Self-Check</sub>
    </td>
    <td align="center" width="25%">
      <h3>97.25%</h3>
      <sub><b>Topic Micro-F1</b><br />17-Class Fine-Tuned RoBERTa</sub>
    </td>
    <td align="center" width="25%">
      <h3>8 → 6</h3>
      <sub><b>Deterministic Routing</b><br />Bounded ReAct + HITL Interrupt</sub>
    </td>
  </tr>
</table>
</div>

> [!TIP]
> **Why Hybrid Workflow + Bounded Agent?**  
> In compliance-sensitive after-sales support, order lookups, policy verification, refusal on weak evidence, and ticket creation cannot rely on unconstrained LLM reasoning. This system enforces mandatory guardrails via a deterministic **LangGraph** state machine and delegates synthesis & tool orchestration to a strictly bounded ReAct agent only after evidence passes verification.

---

## ✨ Key Capabilities

<table width="100%">
  <tr>
    <td width="50%" valign="top">
      <h4>🔀 Hybrid State Machine &amp; HITL Guardrails</h4>
      <ul>
        <li><b>Two-Stage Intent Routing</b>: Deterministic Fast-Path intercepts unambiguous utterances, while an LLM outputs structured 8-class intents (fallback to <code>other</code> below <code>0.70</code>) mapped to 6 business routes.</li>
        <li><b>Bounded Loop &amp; Approval</b>: Hard caps on <code>agent_node</code> (<code>max_steps=4</code>, <code>max_tokens=6000</code>, duplicate tool call guard); write actions pause via LangGraph <code>interrupt</code> for human approval.</li>
      </ul>
      <sub>Code: <a href="app/workflow/graph.py">graph.py</a> · <a href="app/workflow/intent.py">intent.py</a> · <a href="app/workflow/agent_loop.py">agent_loop.py</a></sub>
    </td>
    <td width="50%" valign="top">
      <h4>🔍 Hybrid RAG &amp; Two-Stage Hallucination Control</h4>
      <ul>
        <li><b>Decoupled Retrieval Service</b>: Milvus 3.0 Standalone combining <code>BAAI/bge-m3</code> dense vectors + Chinese <code>BM25</code> sparse search via <b>RRF</b>, followed by <code>BAAI/bge-reranker-v2-m3</code>.</li>
        <li><b>Fail-Closed Verification</b>: Grid-calibrated 3-signal conjunctive confidence gate plus strict Pydantic <b>LLM Self-Check</b>; unsupported queries gracefully refuse and feed the low-confidence pool.</li>
      </ul>
      <sub>Code: <a href="knowledge_runtime/">knowledge_runtime/</a> · <a href="app/knowledge/generation_control.py">generation_control.py</a></sub>
    </td>
  </tr>
  <tr>
    <td width="50%" valign="top">
      <h4>🧠 Three-Layer Context Projection &amp; Async Summary</h4>
      <ul>
        <li><b>Immutable History &amp; Dual Views</b>: Full messages remain intact in MySQL + Checkpointer; each turn projects isolated <code>history_ctx</code> (tool-free, for rewrite) and <code>model_ctx</code> (for ReAct).</li>
        <li><b>Zero-Latency Compression</b>: Full recent turns (Layer 1), 80-char assistant + tool-stub compression (Layer 2), and per-session locked background append-only summaries (Layer 3).</li>
      </ul>
      <sub>Code: <a href="app/services/context_manager.py">context_manager.py</a> · <a href="app/services/summary_service.py">summary_service.py</a></sub>
    </td>
    <td width="50%" valign="top">
      <h4>🔄 Closed-Loop Data Flywheel &amp; Topic Classifier</h4>
      <ul>
        <li><b>Lease-Locked Background Worker</b>: Polls refusals and negative feedback via <code>SKIP LOCKED</code>, normalizes drafts into the Ops Console, and auto-vectorizes approved FAQs back into Milvus.</li>
        <li><b>17-Class RoBERTa &amp; Langfuse v4</b>: Full fine-tuning of <code>chinese-roberta-wwm-ext</code> served with SHA-256 artifact binding on CPU; Fail-Open Langfuse tracing tracks latency and intent cost.</li>
      </ul>
      <sub>Code: <a href="app/jobs/runner.py">jobs/runner.py</a> · <a href="topic_training/">topic_training/</a> · <a href="topic_runtime/">topic_runtime/</a></sub>
    </td>
  </tr>
</table>

---

## 🖥️ Interface Showcase

### 1. Customer Support Workspace · Evidence Attribution &amp; HITL Ticket Approval

<div align="center">
  <img src="docs/assets/ui-chat-preview.png" alt="Smart After-Sales Chat Workspace" width="96%" />
  <br />
  <sub>
    <i>UI Design Preview · Live workflow stage pills, inline policy citations <code>[1][2]</code>, confidence verification drawer &amp; HITL approval card (reference app: <a href="static/chat.html">static/chat.html</a>)</i>
  </sub>
</div>

<br />

### 2. Knowledge Ops Console · Data Flywheel &amp; 17-Class Topic Gap Analytics

<div align="center">
  <img src="docs/assets/ui-ops-console.png" alt="Knowledge Ops and Data Flywheel Console" width="96%" />
  <br />
  <sub>
    <i>UI Design Preview · Retrieval/classifier KPIs, low-confidence review queue syncing to Milvus, RoBERTa topic gap chart &amp; Langfuse cost telemetry (reference app: <a href="static/admin.html">static/admin.html</a>)</i>
  </sub>
</div>

---

## 🏗️ System Architecture

<div align="center">
  <img src="docs/assets/architecture-overview.png" alt="System Architecture Overview" width="98%" />
</div>

<br />

### Architectural Trade-offs

| Dimension | Pure ReAct Agent | Static Rule Workflow | **Hybrid Workflow + Bounded Agent (Ours)** |
| :--- | :--- | :--- | :--- |
| **Mandatory Guardrails** | Soft prompt guidance; prone to skipping lookup or refusal | Rigidly enforced, poor multi-turn adaptability | **Hard state-machine gates + `interrupt` approval** |
| **Multi-Tool Flexibility** | High flexibility, risk of loops & token spikes | High maintenance cost as intents grow | **Bounded ReAct (`≤4` steps / `6k` tokens + dedupe) over MCP** |
| **Observability & Iteration** | Difficult to attribute end-to-end failures | Transparent but manually updated | **Node-level Langfuse tracing + calibrated evals + flywheel** |

<details>
<summary><b>Expand Full LangGraph State Machine (Mermaid)</b></summary>

```mermaid
flowchart TD
    S(["START"]) --> RR["resolve_reference"]
    RR --> RQ["rewrite_query"]
    RQ --> CI["classify_intent<br/>Fast-Path + LLM 8-Intent JSON"]
    CI --> RI["route_intent<br/>6 Conditional Routes"]

    RI -->|knowledge| KR["knowledge_retrieval<br/>BGE-M3 + BM25 + RRF + Reranker"]
    RI -->|refund| RS["refund_order_slot"]
    RI -->|business| AG["agent_node<br/>Bounded ReAct + MCP Tools"]
    RI -->|complaint| CR["complaint_response"]
    RI -->|chitchat| CH["chitchat_response"]
    RI -->|other| OT["other_response"]

    RS -->|missing order id| RO["refund_order_options"]
    RS -->|order selected| RL["refund_order_lookup -> refund_query_expansion -> refund_policy_retrieval"]
    RL --> CG["confidence_gate<br/>3-Signal Gate + LLM Self-Check"]
    KR --> CG

    CG -->|weak evidence / unavailable| RF["refusal_response<br/>Refuse & Log to Low-Confidence Pool"]
    CG -->|verified| AG

    AG -->|terminal_reason == ticket_pending| TC["ticket_confirmation<br/>LangGraph interrupt HITL"]
    AG -->|done| LE["log_event -> END"]

    TC --> LE
    RF --> LE
    CR --> LE
    CH --> LE
    OT --> LE
    RO --> LE
```

</details>

---

## ⚙️ Context Memory &amp; Data Flywheel

<div align="center">
  <img src="docs/assets/memory-and-flywheel.png" alt="Three-Layer Context Projection and Closed-Loop Data Flywheel" width="98%" />
</div>

<table width="100%">
  <tr>
    <td width="50%" valign="top">
      <b>Three-Layer Context Projection (<code>ContextManager</code>)</b>
      <ul>
        <li><b>Layer 1 (Raw Window)</b>: Retains complete recent user-assistant turns without splitting half-turns.</li>
        <li><b>Layer 2 (Half-Compressed)</b>: Preserves user intent, truncates assistant replies to 80 chars, folds verbose tool JSON into stub tags.</li>
        <li><b>Layer 3 (Async Summary)</b>: Background per-session locked append-only summarization with zero SSE TTFT penalty.</li>
      </ul>
    </td>
    <td width="50%" valign="top">
      <b>Closed-Loop Data Flywheel (<code>Worker + Topic Runtime</code>)</b>
      <ul>
        <li><b>Gap Capture</b>: Gate refusals and user dislikes persist into <code>LowConfidenceQuestion</code>.</li>
        <li><b>Lease-Locked Batching</b>: Persistent async worker deduplicates and drafts reviewable FAQ entries.</li>
        <li><b>Topic Analytics &amp; Sync</b>: 17-class RoBERTa surfaces topic coverage gaps; approved entries auto-vectorize into Milvus.</li>
      </ul>
    </td>
  </tr>
</table>

---

## 📊 Benchmarks

<div align="center">
  <img src="docs/assets/benchmark-charts.png" alt="Verified RAG and Topic Classification Benchmarks" width="98%" />
</div>

<details open>
<summary><b>Expand Detailed Benchmark Tables (50-Case Eval · 68-Case Live KB Audit · 161-Sample Topic Test)</b></summary>

#### 1. 5-Bucket Retrieval &amp; Refusal Benchmark (`evals/ch04/retrieval-v1.jsonl`, see [reports/ch04/latest.md](reports/ch04/latest.md))

| Strategy | Recall@1 | Recall@5 | Recall@10 | MRR@10 | Answer Coverage | Unknown Refusal | Faithfulness |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dense` (`BAAI/bge-m3`) | 70.0% | 91.3% | 92.5% | 87.1% | 92.5% | 90.0% | 88.0% |
| `bm25` | 71.3% | 90.0% | 90.0% | 86.7% | 90.0% | 90.0% | 88.0% |
| `hybrid` (RRF) | 71.3% | **92.5%** | 92.5% | 88.8% | **92.5%** | 90.0% | 88.0% |
| `hybrid_rerank` (+BGE-Reranker) | **76.3%** | 91.3% | **92.5%** | **90.8%** | 87.5% | **100.0%** | **88.0%** |

#### 2. Live Knowledge Base Recall Audit (68 Cases, see [reports/ch09/knowledge-recall-audit.md](reports/ch09/knowledge-recall-audit.md))

| Strategy | Recall@1 | Recall@5 | Recall@10 | MRR@10 |
| :--- | ---: | ---: | ---: | ---: |
| `dense` | 89.1% | 95.3% | 95.3% | 93.8% |
| `bm25` | 85.9% | 95.3% | 95.3% | 92.2% |
| `hybrid` | **90.6%** | **95.3%** | **95.3%** | **94.5%** |
| `hybrid_rerank` | 89.1% | 95.3% | 95.3% | 93.8% |

#### 3. 17-Class Multi-Label Topic Classifier (`hfl/chinese-roberta-wwm-ext`, see [reports/ch10/evaluation-summary.md](reports/ch10/evaluation-summary.md))

| Split &amp; Threshold | Samples | Macro-F1 | Micro-F1 | Exact Match |
| :--- | ---: | ---: | ---: | ---: |
| Validation (`thr=0.50` baseline) | 161 | 96.26% | — | — |
| Validation (`thr=0.30` calibrated) | 161 | 96.68% | — | — |
| **Held-out Test (`thr=0.30`)** | **161** | **97.14%** | **97.25%** | **154 / 161 (95.65%)** |

</details>

---

## 🚀 Quick Start

```bash
# 1. Configure environment variables (set OPENAI_API_BASE / OPENAI_API_KEY / MODEL_NAME)
cp .env.example .env

# 2. Launch MySQL, Milvus, MCP Servers, Langfuse, App & Worker via Docker Compose
docker compose up -d

# 3. Or run locally & execute unit tests
pip install -r requirements.txt
python main.py
pytest tests/unit/ -v
```

| Service | Port | Description |
| :--- | :---: | :--- |
| **Main App &amp; Ops Console** | `8000` | SSE Chat API · Swagger `/docs` · Ops Console `/admin` |
| **Knowledge Runtime** | `8010` | Standalone `BAAI/bge-m3` + `bge-reranker-v2-m3` service |
| **Topic Runtime** | `8020` | SHA-256 verified 17-class RoBERTa CPU inference service |
| **MCP Tool Servers** | `9101` / `9102` | `logistics-mcp` · `after-sales-mcp` |
| **Infra &amp; Observability** | `19530` / `3306` / `3000` | Milvus 3.0 Standalone · MySQL 8.0 · Langfuse v4 |

---

## 📁 Documentation

<details>
<summary><b>Expand Repository Layout</b></summary>

```text
.
├── app/                   # FastAPI routes, LangGraph workflow, RAG gates, ContextManager, Worker
├── knowledge_runtime/     # Standalone Milvus hybrid search + BGE-M3 + Reranker runtime
├── mcp_servers/           # Logistics & After-Sales MCP tool servers (9101 / 9102)
├── topic_training/        # 17-class RoBERTa multi-label fine-tuning & threshold calibration
├── topic_runtime/         # SHA-256 verified CPU inference service
├── knowledge-sources/     # Sample e-commerce policy & product FAQ Markdown corpus
├── static/                # Chat UI & Knowledge Ops frontend pages
├── evals/                 # Retrieval, deduplication, extraction & calibration datasets
├── scripts/               # DB migrations, evaluation runners & calibration utilities
├── reports/               # Verified benchmark reports
├── docs/assets/           # Visual architecture diagrams, UI mockups & benchmark charts
├── tests/                 # Unit, integration & E2E test suites
└── docker-compose.yml     # Full-stack container orchestration
```

</details>

- 📖 [User Guide](docs/USER_GUIDE.md) · [Knowledge Ops Console Guide](docs/知识运营台使用说明.md) · [Acceptance Test Guide](docs/acceptance-test-guide.md)
- 📈 [Langfuse Observability Guide](docs/LANGFUSE_中文看图说明.md) · [Topic Classification Guide](docs/CH10_主题分类使用说明.md)

### 🗺️ Roadmap

- [x] LangGraph 8-intent / 6-route hybrid state machine with HITL `interrupt` ticket approval
- [x] Milvus 3.0 hybrid retrieval (BGE-M3 + BM25 + RRF) + Reranker &amp; two-stage refusal control
- [x] Three-layer dynamic context projection, background async summary &amp; lease-locked flywheel worker
- [x] 17-class RoBERTa multi-label topic classifier &amp; standalone CPU runtime
- [ ] Multimodal damaged-item image inspection node for automated claims triage
- [ ] ONNX Runtime / INT8 quantization for lower-latency topic classification &amp; reranking
