"""Portable test environment for the repository's offline test suite."""

import os
from pathlib import Path

import pytest_asyncio
from sqlalchemy import inspect, select, text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine


_TEST_DATABASE_URL = os.environ.setdefault(
    "DATABASE_URL",
    f"sqlite+aiosqlite:///{(Path('.data') / 'pytest-suite.db').as_posix()}",
)


async def ensure_ch09_sqlite_schema(engine):
    """Apply additive ch09 columns to existing SQLite test databases."""
    from app.database import Base

    async with engine.begin() as connection:
        await connection.run_sync(Base.metadata.create_all)
        additions = {
            "messages": {
                "source_user_message_id": "INTEGER NULL",
                "retrieved_chunks": "JSON NULL",
            },
            "low_confidence_questions": {
                "retrieved_chunks": "JSON NULL",
                "matched_review_id": "INTEGER NULL",
                "source_message_id": "INTEGER NULL",
                "processing_status": "VARCHAR(10) NOT NULL DEFAULT 'pending'",
                "processing_attempts": "INTEGER NOT NULL DEFAULT 0",
                "next_attempt_at": "DATETIME NULL",
                "processing_lease_until": "DATETIME NULL",
                "processing_error": "TEXT NULL",
            },
        }
        for table_name, columns in additions.items():
            existing = await connection.run_sync(
                lambda sync, table=table_name: {
                    column["name"] for column in inspect(sync).get_columns(table)
                }
            )
            for column_name, column_type in columns.items():
                if column_name not in existing:
                    await connection.execute(
                        text(f'ALTER TABLE "{table_name}" ADD COLUMN "{column_name}" {column_type}')
                    )
        await connection.execute(
            text("CREATE UNIQUE INDEX IF NOT EXISTS uk_lcq_source_message ON low_confidence_questions (source, source_message_id)")
        )
        await connection.execute(
            text("CREATE INDEX IF NOT EXISTS idx_lcq_matched_review ON low_confidence_questions (matched_review_id)")
        )
        await connection.execute(
            text("CREATE INDEX IF NOT EXISTS idx_lcq_processing_available ON low_confidence_questions (processing_status, next_attempt_at, processing_lease_until)")
        )
os.environ.setdefault("OPENAI_API_BASE", "http://127.0.0.1:9999/v1")
os.environ.setdefault("OPENAI_API_KEY", "pytest-key")
os.environ.setdefault("MODEL_NAME", "pytest-model")


@pytest_asyncio.fixture(scope="session", autouse=True)
async def initialized_test_database():
    """Create the ORM schema for tests using the process-wide app engine."""

    from app.database import Base, engine
    from app.models.db_models import Faq

    await ensure_ch09_sqlite_schema(engine)
    async with engine.begin() as connection:
        if connection.dialect.name == "sqlite":
            # create_all() does not alter an existing table. Keep the checked-in
            # SQLite test database usable after additive chapter migrations.
            columns = await connection.run_sync(
                lambda sync_connection: {
                    column["name"]
                    for column in inspect(sync_connection).get_columns("conversations")
                }
            )
            for name, definition in (
                ("summary", "TEXT"),
                ("summary_upto_msg_id", "INTEGER"),
                ("layer1_from_msg_id", "INTEGER"),
            ):
                if name not in columns:
                    await connection.execute(
                        text(f'ALTER TABLE conversations ADD COLUMN "{name}" {definition}')
                    )

    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    async with factory() as session:
        existing = await session.scalar(select(Faq.id).limit(1))
        if existing is None:
            session.add_all(
                [
                    Faq(
                        question=f"测试 FAQ {index}",
                        answer=f"测试答案 {index}",
                        category="退换货" if index == 1 else "测试",
                        keywords="测试,退换货",
                    )
                    for index in range(1, 11)
                ]
            )
            await session.commit()

    yield
    await engine.dispose()


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "external: requires live DeepSeek or Knowledge Runtime services",
    )
