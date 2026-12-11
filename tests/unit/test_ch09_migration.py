import pytest
from sqlalchemy import inspect, text
from sqlalchemy.ext.asyncio import create_async_engine



def test_mysql_migration_is_additive_and_checks_existing_objects():
    migration = open("scripts/migrations/ch09.sql", encoding="utf-8").read().lower()
    assert "information_schema.columns" in migration
    assert "information_schema.statistics" in migration
    assert "information_schema.table_constraints" in migration
    assert "create table if not exists review_queue" in migration
    assert "create table if not exists eval_runs" in migration
    assert "create table if not exists background_jobs" in migration
    assert "on delete set null" in migration


def test_mysql_migration_adds_publication_fields_to_an_existing_review_queue():
    migration = open("scripts/migrations/ch09.sql", encoding="utf-8").read().lower()

    assert "table_name='review_queue'" in migration
    for column in (
        "approved_category",
        "publish_status",
        "published_chunk_id",
        "publish_error",
    ):
        assert f"column_name='{column}'" in migration
    assert "uk_review_published_chunk" in migration
    assert "fk_review_published_chunk" in migration


@pytest.mark.asyncio
async def test_sqlite_fixture_repairs_old_schema_without_losing_rows(tmp_path):
    from tests import conftest

    ensure_ch09_sqlite_schema = getattr(conftest, "ensure_ch09_sqlite_schema", None)
    assert ensure_ch09_sqlite_schema is not None
    db_path = tmp_path / "legacy.db"
    engine = create_async_engine(f"sqlite+aiosqlite:///{db_path}")
    async with engine.begin() as conn:
        await conn.execute(text("CREATE TABLE conversations (id INTEGER PRIMARY KEY, session_id TEXT NOT NULL)"))
        await conn.execute(text("CREATE TABLE messages (id INTEGER PRIMARY KEY, conversation_id INTEGER NOT NULL, role TEXT NOT NULL, content TEXT NOT NULL)"))
        await conn.execute(text("CREATE TABLE low_confidence_questions (id INTEGER PRIMARY KEY, conversation_id INTEGER, raw_question TEXT NOT NULL, source TEXT NOT NULL, reason TEXT, created_at DATETIME NOT NULL)"))
        await conn.execute(text("INSERT INTO conversations VALUES (7, 'keep-session')"))
        await conn.execute(text("INSERT INTO messages VALUES (9, 7, 'assistant', 'keep-message')"))
        await conn.execute(text("INSERT INTO low_confidence_questions VALUES (11, 7, 'keep-question', 'self_check', NULL, CURRENT_TIMESTAMP)"))

    await ensure_ch09_sqlite_schema(engine)
    async with engine.connect() as conn:
        assert {"source_user_message_id", "retrieved_chunks"} <= {
            column["name"] for column in await conn.run_sync(lambda sync: inspect(sync).get_columns("messages"))
        }
        assert "background_jobs" in await conn.run_sync(lambda sync: inspect(sync).get_table_names())
        lcq_indexes = await conn.run_sync(lambda sync: inspect(sync).get_indexes("low_confidence_questions"))
        assert {"uk_lcq_source_message", "idx_lcq_matched_review", "idx_lcq_processing_available"} <= {
            index["name"] for index in lcq_indexes
        }
        assert await conn.scalar(text("SELECT session_id FROM conversations WHERE id=7")) == "keep-session"
        assert await conn.scalar(text("SELECT content FROM messages WHERE id=9")) == "keep-message"
        assert await conn.scalar(text("SELECT raw_question FROM low_confidence_questions WHERE id=11")) == "keep-question"
    await engine.dispose()
