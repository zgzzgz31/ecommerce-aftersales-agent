"""Ch10 data verification, human review, real-pool export and LLM suggestions."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
from pathlib import Path


async def migrate(*, apply: bool, backup_dir: Path | None) -> dict:
    """Check the fixed MySQL contract, or back up and add its table."""
    from sqlalchemy import inspect, text
    from sqlalchemy.ext.asyncio import create_async_engine
    from app.config import settings

    engine = create_async_engine(settings.database_url, echo=False, pool_pre_ping=True)
    try:
        if engine.dialect.name != "mysql":
            raise RuntimeError("ch10 migration requires MySQL")

        def inspect_schema(sync_connection):
            inspector = inspect(sync_connection)
            if not inspector.has_table("low_confidence_questions"):
                return {"parent_exists": False, "topic_exists": False, "issues": ["parent table missing"]}
            parent_id = next((column for column in inspector.get_columns("low_confidence_questions")
                              if column["name"] == "id"), None)
            issues = []
            if parent_id is None or not (
                parent_id["type"].__class__.__name__.upper() == "BIGINT"
                and getattr(parent_id["type"], "unsigned", False)
            ):
                issues.append("low_confidence_questions.id is not BIGINT UNSIGNED")
            topic_exists = inspector.has_table("topic_classifications")
            if topic_exists:
                columns = {column["name"]: column for column in inspector.get_columns("topic_classifications")}
                if set(columns) != {"id", "question_id", "labels", "classified_at"}:
                    issues.append("topic column set differs from the four-column contract")
                for name in ("id", "question_id"):
                    column = columns.get(name)
                    if column is None or column["type"].__class__.__name__.upper() != "BIGINT" or not getattr(column["type"], "unsigned", False) or column["nullable"]:
                        issues.append(f"topic {name} must be BIGINT UNSIGNED NOT NULL")
                if "id" in columns and not columns["id"].get("autoincrement"):
                    issues.append("topic id must autoincrement")
                for name, expected in (("labels", "JSON"), ("classified_at", "DATETIME")):
                    column = columns.get(name)
                    if column is None or column["type"].__class__.__name__.upper() != expected or column["nullable"]:
                        issues.append(f"topic {name} type/nullability differs")
                if "classified_at" in columns and "CURRENT_TIMESTAMP" not in str(columns["classified_at"].get("default", "")).upper():
                    issues.append("topic classified_at default differs")
                if ["id"] != inspector.get_pk_constraint("topic_classifications")["constrained_columns"]:
                    issues.append("topic primary key differs")
                unique = inspector.get_unique_constraints("topic_classifications")
                if len(unique) != 1 or not any(item["name"] == "uk_question_id" and item["column_names"] == ["question_id"] for item in unique):
                    issues.append("topic unique question_id constraint differs")
                foreign_keys = inspector.get_foreign_keys("topic_classifications")
                if len(foreign_keys) != 1 or not any(item["name"] == "fk_topic_question" and item["constrained_columns"] == ["question_id"]
                           and item["referred_table"] == "low_confidence_questions" and item["referred_columns"] == ["id"]
                           and not item.get("options", {}).get("ondelete") for item in foreign_keys):
                    issues.append("topic foreign key differs")
            return {"parent_exists": True, "topic_exists": topic_exists, "issues": issues}

        async with engine.connect() as connection:
            state = await connection.run_sync(inspect_schema)
            if state["topic_exists"]:
                options = (await connection.execute(text(
                    "SELECT ENGINE, TABLE_COLLATION FROM information_schema.TABLES "
                    "WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='topic_classifications'"
                ))).one()
                if options[0].upper() != "INNODB" or not options[1].lower().startswith("utf8mb4_"):
                    state["issues"].append("topic engine/charset differs")
            if state["issues"]:
                return {"status": "conflict", **state}
            if not apply:
                return {"status": "compatible" if state["topic_exists"] else "pending", **state}
            if state["topic_exists"]:
                return {"status": "already_applied", **state}
            if backup_dir is None:
                raise ValueError("--backup-dir is required with --apply")

            # Preserve the exact live parent schema and rows before MySQL DDL commits implicitly.
            backup = {"tables": {}}
            for table in ("low_confidence_questions",):
                create_sql = (await connection.execute(text(f"SHOW CREATE TABLE {table}"))).one()[1]
                rows = [dict(row) for row in (await connection.execute(text(f"SELECT * FROM {table}"))).mappings()]
                backup["tables"][table] = {"create_sql": create_sql, "rows": rows}
            payload = json.dumps(backup, ensure_ascii=False, default=str, sort_keys=True).encode("utf-8")
            backup_dir.mkdir(parents=True, exist_ok=False)
            (backup_dir / "affected-tables.json").write_bytes(payload)
            digest = hashlib.sha256(payload).hexdigest()
            manifest = {"sha256": digest, "tables": {name: len(data["rows"]) for name, data in backup["tables"].items()}}
            (backup_dir / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

            migration = (Path(__file__).parent / "migrations" / "ch10.sql").read_text(encoding="utf-8")
            for statement in migration.split(";"):
                if statement.strip():
                    await connection.execute(text(statement))
            after = await connection.run_sync(inspect_schema)
            if after["issues"] or not after["topic_exists"]:
                raise RuntimeError("topic table creation did not match the fixed contract")
            options = (await connection.execute(text(
                "SELECT ENGINE, TABLE_COLLATION FROM information_schema.TABLES "
                "WHERE TABLE_SCHEMA=DATABASE() AND TABLE_NAME='topic_classifications'"
            ))).one()
            if options[0].upper() != "INNODB" or not options[1].lower().startswith("utf8mb4_"):
                raise RuntimeError("topic table engine/charset differs from fixed contract")
            count = (await connection.execute(text("SELECT COUNT(*) FROM topic_classifications"))).scalar_one()
            if count != 0:
                raise RuntimeError("new topic table unexpectedly contains rows")
            create_sql = (await connection.execute(text("SHOW CREATE TABLE topic_classifications"))).one()[1]
            return {"status": "applied", "parent_rows_backed_up": manifest["tables"]["low_confidence_questions"],
                    "backup_sha256": digest, "topic_rows": count, "show_create_sha256": hashlib.sha256(create_sql.encode()).hexdigest(),
                    "schema": after}
    finally:
        await engine.dispose()


async def topics_command(action: str, *, force: bool = False, model_id: str = "", job_id: int | None = None) -> dict:
    from app.config import settings
    from app.database import AsyncSessionLocal, engine
    from app.topics.client import TopicClient, TopicServiceError
    from app.topics.operations import queue_batch, queue_reclassification, queue_retry, topic_status

    client = TopicClient(settings.topic_runtime_url, settings.topic_runtime_timeout_seconds)
    try:
        if action == "status":
            return await topic_status(AsyncSessionLocal, client)
        if action == "batch":
            job_id = await queue_batch(AsyncSessionLocal, client, force=force)
        elif action == "retry":
            job_id = await queue_retry(AsyncSessionLocal, client, parent_job_id=job_id)
        else:
            job_id = await queue_reclassification(AsyncSessionLocal, client, model_id=model_id)
        return {"status": "queued", "job_id": job_id}
    except TopicServiceError as error:
        return {"status": "unavailable", "error": str(error)}
    finally:
        await engine.dispose()


def positive_job_id(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("job ID must be positive")
    return number


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("data-verify")
    verify.add_argument("--dataset", type=Path, required=True)
    verify.add_argument("--report", type=Path, default=Path("reports/ch10/dataset-validation.json"))
    record = commands.add_parser("review-record-confirmed")
    record.add_argument("--dataset", type=Path, required=True)
    record.add_argument("--output", type=Path, required=True)
    record.add_argument("--reviewer", required=True)
    record.add_argument("--reviewed-at", required=True)
    record.add_argument("--provenance", required=True)
    record.add_argument("--near", choices=("same_source", "independent", "uncertain"), required=True)
    record.add_argument("--privacy", choices=("false_positive", "redact_training", "quarantine_training"), required=True)
    finish = commands.add_parser("review-finalize")
    finish.add_argument("--dataset", type=Path, required=True)
    finish.add_argument("--decisions", type=Path, required=True)
    finish.add_argument("--output", type=Path, required=True)
    export = commands.add_parser("export-pool")
    export.add_argument("--output", type=Path, required=True)
    export.add_argument("--limit", type=int, default=500)
    prelabel = commands.add_parser("prelabel")
    prelabel.add_argument("--input", type=Path, required=True)
    prelabel.add_argument("--output", type=Path, required=True)
    prelabel.add_argument("--limit", type=int, default=16)
    migration = commands.add_parser("migrate")
    mode = migration.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--apply", action="store_true")
    migration.add_argument("--backup-dir", type=Path)
    topics = commands.add_parser("topics")
    topic_actions = topics.add_subparsers(dest="topic_action", required=True)
    batch = topic_actions.add_parser("batch")
    batch.add_argument("--force", action="store_true")
    topic_actions.add_parser("status")
    reclassify = topic_actions.add_parser("reclassify-all")
    reclassify.add_argument("--model-id", required=True)
    retry = topic_actions.add_parser("retry")
    retry.add_argument("--job-id", type=positive_job_id, required=True)
    args = parser.parse_args()
    if args.command == "topics":
        result = asyncio.run(topics_command(args.topic_action, force=getattr(args, "force", False),
                                           model_id=getattr(args, "model_id", ""),
                                           job_id=getattr(args, "job_id", None)))
        print(json.dumps(result, ensure_ascii=False, default=str))
        return 2 if result.get("status") == "unavailable" else 0
    if args.command == "migrate":
        result = asyncio.run(migrate(apply=args.apply, backup_dir=args.backup_dir))
        print(json.dumps(result, ensure_ascii=False))
        return 2 if result["status"] == "conflict" else 0
    if args.command == "data-verify":
        from app.topics.taxonomy import load_taxonomy
        from topic_training.data import verify_dataset
        result = verify_dataset(args.dataset, load_taxonomy())
        if args.report.exists():
            raise ValueError("Validation report already exists")
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    elif args.command == "review-record-confirmed":
        from topic_training.review import record_confirmed_batch
        result = record_confirmed_batch(args.dataset, args.output, reviewer=args.reviewer,
            reviewed_at=args.reviewed_at, provenance=args.provenance,
            near_decision=args.near, privacy_decision=args.privacy)
    elif args.command == "review-finalize":
        from topic_training.review import finalize_review
        manifest = finalize_review(args.dataset, args.decisions, args.output)
        result = {"status": manifest["status"], "ready_for_training": manifest["ready_for_training"],
                  "counts": {key: value["output_rows"] for key, value in manifest["counts"].items()},
                  "quarantined_training_rows": manifest["quarantined_training_rows"],
                  "review_decisions_sha256": manifest["review_decisions_sha256"]}
    elif args.command == "export-pool":
        from app.database import AsyncSessionLocal, engine
        from topic_training.prelabel import export_real_pool

        async def run_export():
            try:
                return await export_real_pool(AsyncSessionLocal, args.output, limit=args.limit)
            finally:
                await engine.dispose()

        result = asyncio.run(run_export())
    else:
        from app.config import settings
        from app.topics.taxonomy import load_taxonomy
        from langchain_openai import ChatOpenAI
        from topic_training.data import read_jsonl
        from topic_training.prelabel import prelabel_records
        if args.output.exists():
            raise ValueError("Prelabel output already exists")
        if not 1 <= args.limit <= 100:
            raise ValueError("Prelabel limit must be in 1..100")
        records = [row for row in read_jsonl(args.input) if row.get("origin") != "known_script_test"]
        model = ChatOpenAI(model=settings.extraction_model, temperature=settings.extraction_temperature,
                           base_url=settings.openai_api_base, api_key=settings.openai_api_key)
        suggested = asyncio.run(prelabel_records(records[:args.limit], model, load_taxonomy()))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in suggested), encoding="utf-8")
        result = {"input_count": len(records), "processed": len(suggested),
                  "prelabeled": sum(row["status"] == "prelabeled" for row in suggested),
                  "failed": sum(row["status"] == "prelabel_failed" for row in suggested),
                  "partial": len(records) > args.limit}
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
