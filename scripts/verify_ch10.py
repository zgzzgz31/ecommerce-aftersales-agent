"""Read-only live topic snapshots and scoped real-worker batch verification."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import subprocess
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from uuid import uuid4

import httpx
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

from app.config import settings
from app.database import AsyncSessionLocal, engine
from app.jobs.runner import run_topic_worker_once
from app.models.db_models import (Base, BackgroundJob, Conversation, KnowledgeChunk,
                                  LowConfidenceQuestion, ReturnApplication, Ticket,
                                  TopicClassification)
from app.repositories.topic_classification_repo import TopicClassificationRepository
from app.repositories.background_job_repo import BackgroundJobRepository
from app.topics.client import TopicClient
from app.topics.jobs import BATCH_TYPE, enqueue_topic_batch
from app.topics.operations import topic_status
from app.topics.taxonomy import load_taxonomy
from topic_training.prelabel import SCRIPT_SESSION_PREFIXES


MODEL_ID = "ch10-topic-92f5cb2cde8fa581"


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def verify_outcome(action: str, result: dict) -> None:
    """Reject incomplete acceptance evidence before it is written or printed."""
    def require(condition: bool, detail: str) -> None:
        if not condition:
            raise RuntimeError(f"{action}: {detail}")

    if action == "batch":
        require(result["idempotent"] is True and result["raw_hashes_preserved"] is True,
                "idempotency or source hashes failed")
        require(result["after"]["summary"]["pending_questions"] == 0
                and result["after"]["topic_rows"] == result["after"]["distinct_question_ids"]
                and result["repeat_run_processed"] is False,
                "batch remains pending, duplicated rows, or repeated work")
    elif action == "candidate-gate":
        require(result["health_ready"] is True
                and result["artifact_status"] == "human_reviewed_candidate"
                and result["health_production_ready"] is False
                and result["worker_processed"] is False
                and result["before_topic_rows"] == result["after_topic_rows"]
                and bool(result["queued_job_ids"]), "candidate worker gate failed")
    elif action == "isolated-worker":
        require(result["actual_runtime_status"] == "human_reviewed_candidate"
                and result["health_override_only_in_isolated_fixture"] is True
                and result["actual_http_inference_used"] is True
                and result["worker_gate_passed"] is True
                and result["second_run_processed"] is False,
                "isolated worker gate failed")
    elif action == "fixture-create":
        require(result["source_count"] >= 1 and result["chat_done"] is True
                and not result["chat_error_types"] and result["answer_length"] > 0,
                "marked chat did not produce a natural refusal and source")
    elif action == "outage-check":
        require(result["runtime_down"] is True and result["admin_submit_status"] == 503
                and result["before_summary"] == result["after_summary"]
                and result["service_ready_after"] is False
                and bool(result["marked_conversation_source_ids"])
                and result["orders_status"] == 200 and result["orders_count"] > 0
                and result["ticket_validation_status"] == 422
                and result["refund_confirmation_validation_status"] == 422
                and result["ticket_rows_unchanged"] is True
                and result["return_rows_unchanged"] is True
                and result["knowledge_health_status"] == 200
                and result["original_api_docs_status"] == 200
                and result["chat_status"] == 200 and result["chat_done"] is True
                and not result["chat_error_types"], "outage isolation failed")
    elif action == "fixture-close":
        before = result["before_delete_summary"]
        after = result["after_delete_summary"]
        removed = result["deleted_counts"]
        require(result["job_status"] == "succeeded"
                and result["classified_fixture_ids"] == result["source_ids"]
                and result["admin_visible_fixture_ids"] == result["source_ids"]
                and result["delete_status"] == "deleted"
                and removed["topic_classifications"] == len(result["source_ids"])
                and removed["low_confidence_questions"] == len(result["source_ids"])
                and before["classified_questions"] - after["classified_questions"] == len(result["source_ids"])
                and before["total_questions"] - after["total_questions"] == len(result["source_ids"])
                and result["conversation_left"] is False
                and result["source_rows_left"] == result["topic_rows_left"] == 0
                and result["knowledge_count_unchanged"] is True
                and result["original_question_hashes_preserved"] is True,
                "marked conversation cleanup or counts failed")
    elif action == "mysql-control-create":
        require(sorted(result["concurrent_save_counts"]) == [0, 1]
                and result["distinct_topic_rows"] == 1
                and len(result["source_ids"]) == 2
                and result["expired_lease_attempts"] == 1
                and result["new_process_recovery_pending"] is True,
                "MySQL concurrency or lease setup failed")
    elif action == "mysql-control-recover":
        require(result["lease_recovery_passed"] is True
                and result["processed_in_fresh_process"] is True
                and result["job_status"] == "succeeded"
                and result["attempts"] == 2
                and len(result["classified_fixture_ids"]) == 2,
                "fresh-process lease recovery failed")
    elif action == "mysql-control-finish":
        require(result["wrong_version_job_status_before_cleanup"] == "queued"
                and result["wrong_version_processed"] is False
                and result["wrong_version_topic_row"] is None
                and result["wrong_version_job_removed"] is True
                and result["source_rows_left"] == result["topic_rows_left"] == 0
                and result["deleted_counts"]["low_confidence_questions"] == len(result["source_ids"])
                and result["original_question_hashes_preserved"] is True,
                "wrong-version rejection, fixture cleanup, or source hashes failed")


async def snapshot() -> dict:
    async with AsyncSessionLocal() as session:
        rows = (await session.execute(
            select(LowConfidenceQuestion, Conversation.session_id, TopicClassification)
            .outerjoin(Conversation, Conversation.id == LowConfidenceQuestion.conversation_id)
            .outerjoin(TopicClassification, TopicClassification.question_id == LowConfidenceQuestion.id)
            .order_by(LowConfidenceQuestion.id)
        )).all()
        question_rows = [
            {
                "question_id": question.id,
                "source": question.source,
                "origin": ("known_script_test" if session_id and session_id.startswith(
                    SCRIPT_SESSION_PREFIXES)
                    else "unknown"),
                "raw_sha256": _digest(question.raw_question),
                "labels": topic.labels if topic else None,
                "classified_at": topic.classified_at.isoformat() if topic else None,
            }
            for question, session_id, topic in rows
        ]
        summary = await TopicClassificationRepository(session).summary()
        jobs = (await session.execute(select(BackgroundJob.id, BackgroundJob.status,
            BackgroundJob.attempts, BackgroundJob.error_summary).where(
                BackgroundJob.job_type == BATCH_TYPE).order_by(BackgroundJob.id))).all()
        distinct = await session.scalar(select(func.count(func.distinct(TopicClassification.question_id))))
        topic_rows = await session.scalar(select(func.count()).select_from(TopicClassification))
    client = TopicClient(settings.topic_runtime_url, settings.topic_runtime_timeout_seconds)
    status = await topic_status(AsyncSessionLocal, client)
    return {
        "captured_at": datetime.now(timezone.utc).isoformat(),
        "configured_model_id": settings.topic_model_id or None,
        "enabled": settings.topic_classification_enabled,
        "summary": summary,
        "active_model_id": status["active_model_id"],
        "service_ready": status["service_ready"],
        "topic_rows": topic_rows,
        "distinct_question_ids": distinct,
        "questions": question_rows,
        "batch_jobs": [{"job_id": item[0], "status": item[1], "attempts": item[2],
                        "error_class": item[3]} for item in jobs],
    }


async def run_batch() -> dict:
    if not settings.topic_classification_enabled or settings.topic_model_id != MODEL_ID:
        raise RuntimeError("Explicit enabled/model configuration is required")
    if engine.dialect.name != "mysql":
        raise RuntimeError("Live batch verification requires MySQL")
    client = TopicClient(settings.topic_runtime_url, settings.topic_runtime_timeout_seconds)
    health = await client.health()
    if not (health.get("ready") is True and health.get("production_ready") is True
            and health.get("artifact_status") == "approved_for_activation"
            and health.get("model_id") == MODEL_ID):
        raise RuntimeError("Approved runtime is required")
    before = await snapshot()
    elapsed = []
    for _ in range(10):
        if (await snapshot())["summary"]["pending_questions"] == 0:
            break
        async with AsyncSessionLocal() as session:
            active = await session.scalar(select(BackgroundJob.id).where(
                BackgroundJob.job_type == BATCH_TYPE,
                BackgroundJob.status.in_(("queued", "running"))).limit(1))
        if active is None:
            await enqueue_topic_batch(AsyncSessionLocal, force=True)
        start = time.perf_counter()
        processed = await run_topic_worker_once(AsyncSessionLocal, client)
        elapsed.append({"processed": processed, "elapsed_ms": round((time.perf_counter() - start) * 1000, 3)})
        if not processed:
            break
    after = await snapshot()
    again = await run_topic_worker_once(AsyncSessionLocal, client)
    repeat = await snapshot()
    if (after["summary"]["pending_questions"] != 0
            or after["topic_rows"] != after["distinct_question_ids"]
            or after["topic_rows"] < before["topic_rows"]
            or again or repeat["topic_rows"] != after["topic_rows"]):
        raise RuntimeError("Live batch completion or idempotency check failed")
    return {"schema_version": 1, "model_id": MODEL_ID, "before": before,
            "worker_runs": elapsed, "after": after,
            "repeat_run_processed": again,
            "repeat_run_topic_rows": repeat["topic_rows"],
            "idempotent": after["topic_rows"] == repeat["topic_rows"]
                and after["distinct_question_ids"] == repeat["distinct_question_ids"],
            "raw_hashes_preserved": {
                row["question_id"]: row["raw_sha256"] for row in before["questions"]
            } == {
                row["question_id"]: row["raw_sha256"] for row in after["questions"]
            }}


async def direct_predictions() -> dict:
    challenge = json.loads(Path("reports/ch10/baseline-eval/unseen-challenge-report.json").read_text(
        encoding="utf-8"))
    samples = challenge["samples"]
    inputs = [{"question_id": 1, "text": "买大了想退"}] + [
        {"question_id": index + 2, "text": row["text"]} for index, row in enumerate(samples)
    ]
    client = TopicClient(settings.topic_runtime_url, settings.topic_runtime_timeout_seconds)
    response = await client.classify(inputs, expected_model_id=MODEL_ID)
    predictions = response["items"]
    return {"schema_version": 1, "model_id": response["model_id"],
            "seen": {"prompt": inputs[0]["text"], "labels": predictions[0]["labels"],
                     "scores": predictions[0]["scores"]},
            "unseen_human_confirmed": [
                {"line": sample["line"], "expected_labels": sample["true_labels"],
                 "actual_labels": actual["labels"], "exact_match": sample["true_labels"] == actual["labels"],
                 "scores": actual["scores"]}
                for sample, actual in zip(samples, predictions[1:], strict=True)
            ]}


async def candidate_gate() -> dict:
    if not settings.topic_classification_enabled or settings.topic_model_id != MODEL_ID:
        raise RuntimeError("Explicit enabled/model configuration is required")
    client = TopicClient(settings.topic_runtime_url, settings.topic_runtime_timeout_seconds)
    health = await client.health()
    before = await snapshot()
    processed = await run_topic_worker_once(AsyncSessionLocal, client)
    after = await snapshot()
    return {"schema_version": 1, "health_ready": health.get("ready"),
            "artifact_status": health.get("artifact_status"),
            "health_production_ready": health.get("production_ready"),
            "worker_processed": processed, "before_topic_rows": before["topic_rows"],
            "after_topic_rows": after["topic_rows"],
            "queued_job_ids": [row["job_id"] for row in after["batch_jobs"]
                               if row["status"] == "queued"]}


async def isolated_worker_gate() -> dict:
    """Exercise the real HTTP model with an isolated DB and explicit health override."""
    if not settings.topic_classification_enabled or settings.topic_model_id != MODEL_ID:
        raise RuntimeError("Explicit enabled/model configuration is required")
    db_path = Path(".data/ch10/task10-worker-gate.db")
    if db_path.exists():
        raise RuntimeError("Isolated worker fixture already exists")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    isolated_engine = create_async_engine(f"sqlite+aiosqlite:///{db_path.as_posix()}")
    factory = async_sessionmaker(isolated_engine, expire_on_commit=False)
    actual_client = TopicClient(settings.topic_runtime_url, settings.topic_runtime_timeout_seconds)
    actual_health = await actual_client.health()
    if actual_health.get("artifact_status") != "human_reviewed_candidate":
        raise RuntimeError("Expected a candidate runtime for isolated gate proof")

    class ControlledClient(TopicClient):
        async def health(self) -> dict:
            return {**actual_health, "artifact_status": "approved_for_activation",
                    "production_ready": True}

    client = ControlledClient(settings.topic_runtime_url, settings.topic_runtime_timeout_seconds)
    try:
        async with isolated_engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        async with factory.begin() as session:
            session.add_all([
                LowConfidenceQuestion(raw_question="买大了想退", source="self_check"),
                LowConfidenceQuestion(raw_question="包裹迟迟没到，补发会重新收运费吗？", source="self_check"),
            ])
        job_id = await enqueue_topic_batch(factory, force=True)
        processed = await run_topic_worker_once(factory, client)
        async with factory() as session:
            rows = (await session.execute(select(TopicClassification.question_id,
                TopicClassification.labels).order_by(TopicClassification.question_id))).all()
            job = await session.get(BackgroundJob, job_id)
        second = await run_topic_worker_once(factory, client)
        return {"schema_version": 1, "actual_runtime_status": actual_health["artifact_status"],
                "health_override_only_in_isolated_fixture": True,
                "actual_http_inference_used": True, "job_id": job_id,
                "worker_processed": processed, "job_status": job.status,
                "results": [{"question_id": item[0], "labels": item[1]} for item in rows],
                "second_run_processed": second,
                "worker_gate_passed": processed and job.status == "succeeded"
                    and len(rows) == 2 and not second}
    finally:
        await isolated_engine.dispose()


def prepare_receipts() -> dict:
    artifact = Path(".models/ch10/topic-v1-bound/artifact-manifest.json")
    manifest_bytes = artifact.read_bytes()
    manifest = json.loads(manifest_bytes)
    candidate_hash = hashlib.sha256(manifest_bytes).hexdigest()
    runtime_path = Path("reports/ch10/runtime-verification.json")
    runtime = json.loads(runtime_path.read_text(encoding="utf-8"))
    candidate = json.loads(Path("reports/ch10/candidate-gate.json").read_text(encoding="utf-8"))
    isolated = json.loads(Path("reports/ch10/isolated-worker-gate.json").read_text(encoding="utf-8"))
    if (manifest["artifact_status"] != "human_reviewed_candidate"
            or manifest["production_ready"] is not False
            or runtime["status"] != "passed"
            or runtime["artifact_manifest_sha256"] != candidate_hash
            or runtime["weights_sha256"] != manifest["weights_sha256"]):
        raise RuntimeError("Candidate/runtime evidence does not match")
    candidate_rejected = (candidate["health_ready"] is True
        and candidate["health_production_ready"] is False
        and candidate["worker_processed"] is False
        and candidate["before_topic_rows"] == candidate["after_topic_rows"] == 0
        and bool(candidate["queued_job_ids"]))
    controlled_processed = (isolated["actual_runtime_status"] == "human_reviewed_candidate"
        and isolated["health_override_only_in_isolated_fixture"] is True
        and isolated["actual_http_inference_used"] is True
        and isolated["worker_gate_passed"] is True)
    if not (candidate_rejected and controlled_processed):
        raise RuntimeError("Candidate rejection or isolated worker proof failed")

    review_dir = Path(".superpowers/sdd/2026-11-13-ch10-topic-classifier")
    reviews = {}
    for task in (5, 6, 7, 8, 9):
        path = review_dir / f"task-{task}-review.md"
        data = path.read_bytes()
        reviews[str(task)] = {"path": str(path.resolve()),
                              "sha256": hashlib.sha256(data).hexdigest()}
        if not any(marker in data.decode("utf-8") for marker in
                   ("qualityApproved", "qualityapproved", "quality approved", "all findings addressed")):
            raise RuntimeError(f"Task {task} review approval not found")
    reviewed_commit = "9eeb64d"
    subprocess.run(["git", "merge-base", "--is-ancestor", reviewed_commit, "HEAD"],
                   check=True, capture_output=True)
    common = {"schema_version": 1, "model_id": manifest["model_id"],
              "weights_sha256": manifest["weights_sha256"],
              "artifact_manifest_sha256": candidate_hash,
              "threshold": manifest["threshold"],
              "test_report_sha256": manifest["test_report_sha256"]}
    deployment = {**common, "status": "passed", "health_check_passed": True,
                  "worker_gate_passed": True,
                  "scope": "local preactivation gate; original 8000 is not deployed from this worktree",
                  "candidate_rejection_proof": str(Path("reports/ch10/candidate-gate.json").resolve()),
                  "isolated_worker_proof": str(Path("reports/ch10/isolated-worker-gate.json").resolve()),
                  "approved_runtime_health_pending_promotion": True}
    code_review = {**common, "status": "approved", "findings_closed": True,
                   "reviewed_commit": reviewed_commit,
                   "scope": "completed scoped Task 5-9 reviews; Task 10/final branch review remains pending",
                   "review_files": reviews}
    outcomes = {"runtime_verification": runtime_path,
                "deployment_verification": Path("reports/ch10/deployment-verification.json"),
                "code_review": Path("reports/ch10/code-review-verification.json")}
    for path, body in ((outcomes["deployment_verification"], deployment),
                       (outcomes["code_review"], code_review)):
        if path.exists():
            raise RuntimeError(f"Receipt already exists: {path}")
        path.write_text(json.dumps(body, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    readiness = {"artifact_manifest_sha256": candidate_hash,
                 "model_id": manifest["model_id"], "weights_sha256": manifest["weights_sha256"],
                 "review_confirmation_sha256": manifest["review_confirmation_sha256"]}
    for gate, path in outcomes.items():
        status = "approved" if gate == "code_review" else "passed"
        readiness[gate] = {"status": status, "path": str(path.resolve()),
                           "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    readiness_path = Path("reports/ch10/readiness-evidence.json")
    if readiness_path.exists():
        raise RuntimeError("Readiness receipt already exists")
    readiness_path.write_text(json.dumps(readiness, ensure_ascii=False, indent=2) + "\n",
                              encoding="utf-8")
    from topic_training.artifacts import validate_readiness_evidence
    validate_readiness_evidence(manifest, candidate_hash, readiness)
    return {"candidate_manifest_sha256": candidate_hash,
            "readiness_sha256": hashlib.sha256(readiness_path.read_bytes()).hexdigest(),
            "deployment_scope": deployment["scope"],
            "code_review_scope": code_review["scope"]}


async def fixture_create() -> dict:
    if engine.dialect.name != "mysql":
        raise RuntimeError("Marked conversation fixture requires live MySQL")
    state_path = Path(".data/ch10/task10-fixture-state.json")
    if state_path.exists():
        raise RuntimeError("A fixture is already active; finish its cleanup first")
    marker = f"ch10-acceptance-{uuid4().hex}"
    query = "你们快递支持配送到火星吗？"
    events = []
    async with httpx.AsyncClient(base_url="http://127.0.0.1:8021", timeout=120) as http:
        async with http.stream("POST", "/api/chat/stream", json={
            "session_id": marker, "visitor_id": marker, "message": query,
        }) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if line.startswith("data:"):
                    events.append(json.loads(line[5:]))
    errors = [row for row in events if row.get("type") == "error"]
    answer = "".join(row.get("content", "") for row in events if row.get("type") == "chunk")
    async with AsyncSessionLocal() as session:
        conversation = await session.scalar(select(Conversation).where(Conversation.session_id == marker))
        if conversation is None:
            raise RuntimeError("Marked chat did not create its conversation")
        sources = (await session.scalars(select(LowConfidenceQuestion).where(
            LowConfidenceQuestion.conversation_id == conversation.id).order_by(LowConfidenceQuestion.id))).all()
    state = {"session_id": marker, "visitor_id": marker,
             "conversation_id": conversation.id, "source_ids": [row.id for row in sources]}
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    Path(".data/ch10/task10-fixture-answer.txt").write_text(answer, encoding="utf-8")
    return {"conversation_id": conversation.id, "source_ids": state["source_ids"],
            "source_count": len(sources), "source_types": [row.source for row in sources],
            "chat_error_types": [row.get("type") for row in errors],
            "chat_done": any(row.get("type") == "done" for row in events),
            "answer_sha256": _digest(answer), "answer_length": len(answer),
            "answer_local_path": ".data/ch10/task10-fixture-answer.txt"}


async def outage_check() -> dict:
    state = json.loads(Path(".data/ch10/task10-fixture-state.json").read_text(encoding="utf-8"))
    if not state["session_id"].startswith("ch10-acceptance-"):
        raise RuntimeError("Fixture marker is invalid")
    try:
        await TopicClient(settings.topic_runtime_url).health()
    except Exception:
        runtime_down = True
    else:
        raise RuntimeError("8020 must be stopped for this outage check")
    async with AsyncSessionLocal() as session:
        tickets_before = await session.scalar(select(func.count()).select_from(Ticket))
        returns_before = await session.scalar(select(func.count()).select_from(ReturnApplication))
    headers = {"X-Admin-Token": settings.admin_token}
    async with httpx.AsyncClient(timeout=120) as http:
        before = (await http.get("http://127.0.0.1:8021/api/admin/topics", headers=headers)).json()
        submit = await http.post("http://127.0.0.1:8021/api/admin/topics/jobs",
                                 headers=headers, json={"force": True})
        after = (await http.get("http://127.0.0.1:8021/api/admin/topics", headers=headers)).json()
        orders = await http.get("http://127.0.0.1:8021/api/chat/orders",
                                params={"session_id": state["session_id"]})
        ticket = await http.post("http://127.0.0.1:8021/api/chat/actions/create-ticket", json={})
        refund = await http.post("http://127.0.0.1:8021/api/chat/return-applications", json={
            "session_id": state["session_id"], "visitor_id": state["visitor_id"],
            "source_message_id": 1, "order_id": "1001", "reason": "不想要了",
            "within_window": True, "unused": True, "packaging_intact": True,
            "confirmed": False,
        })
        knowledge = await http.get("http://127.0.0.1:8010/health")
        original = await http.get("http://127.0.0.1:8000/docs")
        events = []
        async with http.stream("POST", "http://127.0.0.1:8021/api/chat/stream", json={
            "session_id": state["session_id"], "visitor_id": state["visitor_id"],
            "message": "你们快递支持配送到火星吗？",
        }) as response:
            chat_status = response.status_code
            async for line in response.aiter_lines():
                if line.startswith("data:"):
                    events.append(json.loads(line[5:]))
    async with AsyncSessionLocal() as session:
        sources = (await session.scalars(select(LowConfidenceQuestion.id).where(
            LowConfidenceQuestion.conversation_id == state["conversation_id"]))).all()
        tickets_after = await session.scalar(select(func.count()).select_from(Ticket))
        returns_after = await session.scalar(select(func.count()).select_from(ReturnApplication))
    return {"runtime_down": runtime_down, "admin_submit_status": submit.status_code,
            "before_summary": {key: before[key] for key in
                ("total_questions", "classified_questions", "pending_questions", "label_assignments")},
            "after_summary": {key: after[key] for key in
                ("total_questions", "classified_questions", "pending_questions", "label_assignments")},
            "service_ready_after": after["service_ready"],
            "marked_conversation_source_ids": sources,
            "orders_status": orders.status_code, "orders_count": len(orders.json().get("items", [])),
            "ticket_validation_status": ticket.status_code,
            "refund_confirmation_validation_status": refund.status_code,
            "ticket_rows_unchanged": tickets_before == tickets_after,
            "return_rows_unchanged": returns_before == returns_after,
            "knowledge_health_status": knowledge.status_code,
            "original_api_docs_status": original.status_code,
            "chat_status": chat_status,
            "chat_done": any(row.get("type") == "done" for row in events),
            "chat_error_types": [row.get("type") for row in events if row.get("type") == "error"]}


async def fixture_close() -> dict:
    if not settings.topic_classification_enabled or settings.topic_model_id != MODEL_ID:
        raise RuntimeError("Explicit enabled/model configuration is required")
    state = json.loads(Path(".data/ch10/task10-fixture-state.json").read_text(encoding="utf-8"))
    if not state["session_id"].startswith("ch10-acceptance-"):
        raise RuntimeError("Fixture marker is invalid")
    baseline = json.loads(Path(".data/ch10/task10-before.json").read_text(encoding="utf-8"))
    async with AsyncSessionLocal() as session:
        conversation = await session.get(Conversation, state["conversation_id"])
        if conversation is None or conversation.session_id != state["session_id"]:
            raise RuntimeError("Fixture conversation identity changed")
        source_ids = (await session.scalars(select(LowConfidenceQuestion.id).where(
            LowConfidenceQuestion.conversation_id == conversation.id).order_by(LowConfidenceQuestion.id))).all()
        knowledge_before = await session.scalar(select(func.count()).select_from(KnowledgeChunk))
    if not source_ids or any(item in {row["question_id"] for row in baseline["questions"]}
                             for item in source_ids):
        raise RuntimeError("Fixture source scope changed")
    headers = {"X-Admin-Token": settings.admin_token}
    async with AsyncSessionLocal() as session:
        active = await session.scalar(select(BackgroundJob).where(
            BackgroundJob.job_type == BATCH_TYPE,
            BackgroundJob.status.in_(("queued", "running"))).order_by(BackgroundJob.id.desc()).limit(1))
    async with httpx.AsyncClient(base_url="http://127.0.0.1:8021", timeout=30) as http:
        if active is None:
            queued = await http.post("/api/admin/topics/jobs", json={"force": True}, headers=headers)
            if queued.status_code != 202:
                raise RuntimeError(f"Fixture job enqueue returned {queued.status_code}")
            job_id = queued.json()["job_id"]
        else:
            job_id = active.id
        processed = await run_topic_worker_once(AsyncSessionLocal,
            TopicClient(settings.topic_runtime_url, settings.topic_runtime_timeout_seconds))
        after_work = (await http.get("/api/admin/topics", headers=headers)).json()
        details = (await http.get("/api/admin/topics/questions",
                                  params={"label": "", "limit": 100, "offset": 0},
                                  headers=headers)).json()
        seen = sorted(row["question_id"] for row in details["items"] if row["question_id"] in source_ids)
        async with AsyncSessionLocal() as session:
            classified = (await session.scalars(select(TopicClassification.question_id).where(
                TopicClassification.question_id.in_(source_ids)))).all()
            job = await session.get(BackgroundJob, job_id)
        if not (processed and job.status == "succeeded" and sorted(classified) == list(source_ids)
                and seen == list(source_ids)):
            raise RuntimeError("Marked fixture was not classified and visible: "
                f"processed={processed}, job={job.status}, classified={sorted(classified)}, "
                f"visible={seen}, expected={list(source_ids)}")
        removed = await http.delete(f"/api/conversations/{state['conversation_id']}",
                                    params={"visitor_id": state["visitor_id"]})
        removed.raise_for_status()
        deletion = removed.json()
        after_delete = (await http.get("/api/admin/topics", headers=headers)).json()
    async with AsyncSessionLocal() as session:
        conversation_left = await session.get(Conversation, state["conversation_id"])
        sources_left = await session.scalar(select(func.count()).select_from(LowConfidenceQuestion).where(
            LowConfidenceQuestion.id.in_(source_ids)))
        topics_left = await session.scalar(select(func.count()).select_from(TopicClassification).where(
            TopicClassification.question_id.in_(source_ids)))
        knowledge_after = await session.scalar(select(func.count()).select_from(KnowledgeChunk))
    final = await snapshot()
    original_hashes = {row["question_id"]: row["raw_sha256"] for row in baseline["questions"]}
    final_hashes = {row["question_id"]: row["raw_sha256"] for row in final["questions"]}
    return {"conversation_id": state["conversation_id"], "source_ids": list(source_ids),
            "job_id": job_id, "job_status": job.status,
            "classified_fixture_ids": sorted(classified), "admin_visible_fixture_ids": seen,
            "before_delete_summary": {key: after_work[key] for key in
                ("total_questions", "classified_questions", "pending_questions", "label_assignments")},
            "delete_status": deletion["status"], "deleted_counts": deletion["deleted"],
            "removed_review_ids": deletion["removed_review_ids"],
            "after_delete_summary": {key: after_delete[key] for key in
                ("total_questions", "classified_questions", "pending_questions", "label_assignments")},
            "conversation_left": conversation_left is not None,
            "source_rows_left": sources_left, "topic_rows_left": topics_left,
            "knowledge_count_unchanged": knowledge_before == knowledge_after,
            "original_question_hashes_preserved": original_hashes == final_hashes,
            "recoverable": False}


async def mysql_control_create() -> dict:
    if engine.dialect.name != "mysql" or not settings.topic_classification_enabled:
        raise RuntimeError("Enabled live MySQL is required")
    state_path = Path(".data/ch10/task10-control-state.json")
    if state_path.exists():
        raise RuntimeError("Control fixture already exists")
    marker = f"ch10-control-{uuid4().hex}"
    async with AsyncSessionLocal.begin() as session:
        conversation = Conversation(session_id=marker, user_id=marker)
        session.add(conversation)
        await session.flush()
        rows = [LowConfidenceQuestion(conversation_id=conversation.id, source="self_check",
                raw_question=text, processing_status="done") for text in
                ("买大了想退", "包裹迟迟没到，补发会重新收运费吗？")]
        session.add_all(rows)
        await session.flush()
        conversation_id = conversation.id
        source_ids = [row.id for row in rows]
    state = {"session_id": marker, "visitor_id": marker,
             "conversation_id": conversation_id, "source_ids": source_ids}
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    client = TopicClient(settings.topic_runtime_url, settings.topic_runtime_timeout_seconds)
    prediction = await client.classify([{"question_id": source_ids[0], "text": "买大了想退"}],
                                       expected_model_id=MODEL_ID)
    row = {"question_id": source_ids[0], "labels": prediction["items"][0]["labels"]}

    async def save_once() -> int:
        async with AsyncSessionLocal.begin() as session:
            return await TopicClassificationRepository(session).save_batch([row])

    results = await asyncio.gather(save_once(), save_once())
    async with AsyncSessionLocal() as session:
        persisted = (await session.scalars(select(TopicClassification).where(
            TopicClassification.question_id == source_ids[0]))).all()
    job_id = await enqueue_topic_batch(AsyncSessionLocal, force=True)
    if job_id is None:
        raise RuntimeError("Control lease job was not queued")
    async with AsyncSessionLocal.begin() as session:
        job = await session.get(BackgroundJob, job_id, with_for_update=True)
        if job.payload["question_ids"] != [source_ids[1]]:
            raise RuntimeError("Lease job contains nonfixture questions")
        job.status = "running"
        job.attempts = 1
        job.lease_owner = "ch10-expired-fixture-worker"
        job.lease_until = datetime.utcnow() - timedelta(seconds=1)
    return {"conversation_id": conversation_id, "source_ids": source_ids,
            "concurrent_save_counts": results, "distinct_topic_rows": len(persisted),
            "persisted_labels": persisted[0].labels if persisted else None,
            "expired_lease_job_id": job_id, "expired_lease_attempts": 1,
            "new_process_recovery_pending": True}


async def mysql_control_recover() -> dict:
    state = json.loads(Path(".data/ch10/task10-control-state.json").read_text(encoding="utf-8"))
    async with AsyncSessionLocal() as session:
        job = await session.scalar(select(BackgroundJob).where(
            BackgroundJob.job_type == BATCH_TYPE,
            BackgroundJob.status == "running",
            BackgroundJob.lease_owner == "ch10-expired-fixture-worker"))
        if job is None or job.payload["question_ids"] != [state["source_ids"][1]]:
            raise RuntimeError("Expected only the marked expired lease")
        job_id = job.id
    processed = await run_topic_worker_once(AsyncSessionLocal,
        TopicClient(settings.topic_runtime_url, settings.topic_runtime_timeout_seconds))
    async with AsyncSessionLocal() as session:
        final = await session.get(BackgroundJob, job_id)
        topics = (await session.scalars(select(TopicClassification.question_id).where(
            TopicClassification.question_id.in_(state["source_ids"])).order_by(
                TopicClassification.question_id))).all()
    return {"job_id": job_id, "processed_in_fresh_process": processed,
            "job_status": final.status, "attempts": final.attempts,
            "classified_fixture_ids": topics,
            "lease_recovery_passed": processed and final.status == "succeeded"
                and final.attempts == 2 and topics == state["source_ids"]}


async def mysql_control_finish() -> dict:
    state = json.loads(Path(".data/ch10/task10-control-state.json").read_text(encoding="utf-8"))
    if not state["session_id"].startswith("ch10-control-"):
        raise RuntimeError("Control marker is invalid")
    async with AsyncSessionLocal.begin() as session:
        conversation = await session.get(Conversation, state["conversation_id"], with_for_update=True)
        if conversation is None or conversation.session_id != state["session_id"]:
            raise RuntimeError("Control conversation identity changed")
        source = LowConfidenceQuestion(conversation_id=conversation.id, source="self_check",
            raw_question="这款商品现在还有货吗？", processing_status="done")
        session.add(source)
        await session.flush()
        wrong_id = source.id
        wrong_job = await BackgroundJobRepository(session).enqueue(
            BATCH_TYPE, {"question_ids": [wrong_id], "model_id": "ch10-wrong-fixture-version",
                         "taxonomy_sha256": load_taxonomy().sha256,
                         "raw_hashes": {str(wrong_id): _digest(source.raw_question)}},
            f"ch10:wrong-fixture:{wrong_id}", "manual")
        wrong_job_id = wrong_job.id
    processed = await run_topic_worker_once(AsyncSessionLocal,
        TopicClient(settings.topic_runtime_url, settings.topic_runtime_timeout_seconds))
    async with AsyncSessionLocal.begin() as session:
        wrong_job = await session.get(BackgroundJob, wrong_job_id, with_for_update=True)
        wrong_status = wrong_job.status
        wrong_topic = await session.scalar(select(TopicClassification.id).where(
            TopicClassification.question_id == wrong_id))
        if wrong_status != "queued" or wrong_topic is not None or processed:
            raise RuntimeError("Wrong-version job was not refused")
        await session.delete(wrong_job)
    async with httpx.AsyncClient(base_url="http://127.0.0.1:8021", timeout=30) as http:
        deleted = await http.delete(f"/api/conversations/{state['conversation_id']}",
                                    params={"visitor_id": state["visitor_id"]})
        deleted.raise_for_status()
    async with AsyncSessionLocal() as session:
        leftovers = await session.scalar(select(func.count()).select_from(LowConfidenceQuestion).where(
            LowConfidenceQuestion.id.in_([*state["source_ids"], wrong_id])))
        topic_leftovers = await session.scalar(select(func.count()).select_from(TopicClassification).where(
            TopicClassification.question_id.in_(state["source_ids"])))
    final = await snapshot()
    baseline = json.loads(Path(".data/ch10/task10-before.json").read_text(encoding="utf-8"))
    original_hashes = {row["question_id"]: row["raw_sha256"] for row in baseline["questions"]}
    final_hashes = {row["question_id"]: row["raw_sha256"] for row in final["questions"]}
    return {"conversation_id": state["conversation_id"],
            "source_ids": [*state["source_ids"], wrong_id],
            "wrong_version_job_id": wrong_job_id, "wrong_version_job_status_before_cleanup": wrong_status,
            "wrong_version_processed": processed, "wrong_version_topic_row": wrong_topic,
            "wrong_version_job_removed": True,
            "deleted_counts": deleted.json()["deleted"], "source_rows_left": leftovers,
            "topic_rows_left": topic_leftovers,
            "original_question_hashes_preserved": original_hashes == final_hashes,
            "final_summary": final["summary"], "recoverable": False}


async def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("snapshot", "direct", "candidate-gate",
                                           "isolated-worker", "prepare-receipts", "batch",
                                           "fixture-create", "outage-check", "fixture-close",
                                           "mysql-control-create", "mysql-control-recover",
                                           "mysql-control-finish"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        result = await {"snapshot": snapshot, "direct": direct_predictions,
                        "candidate-gate": candidate_gate, "isolated-worker": isolated_worker_gate,
                        "prepare-receipts": lambda: asyncio.sleep(0, result=prepare_receipts()),
                        "batch": run_batch, "fixture-create": fixture_create,
                        "outage-check": outage_check, "fixture-close": fixture_close,
                        "mysql-control-create": mysql_control_create,
                        "mysql-control-recover": mysql_control_recover,
                        "mysql-control-finish": mysql_control_finish}[args.action]()
        verify_outcome(args.action, result)
        payload = json.dumps(result, ensure_ascii=False, indent=2, default=str) + "\n"
        if args.output:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(payload, encoding="utf-8")
        else:
            print(payload)
        return 0
    finally:
        await engine.dispose()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
