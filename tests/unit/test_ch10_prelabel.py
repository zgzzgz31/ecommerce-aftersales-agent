import asyncio
import json

from app.topics.taxonomy import load_taxonomy
from topic_training.prelabel import prelabel_records
from topic_training.prelabel import export_real_pool


class StubModel:
    def __init__(self, answers):
        self.answers = iter(answers)

    async def ainvoke(self, messages):
        return next(self.answers)


def test_prelabel_keeps_original_labels_and_retries_format_once():
    records = [{"text": "买大了想退", "original_labels": ["退换货"], "raw_hash": "abc"}]
    result = asyncio.run(prelabel_records(records, StubModel(['not-json', '{"labels":["尺码","退换货"]}']), load_taxonomy()))
    assert result[0]["original_labels"] == ["退换货"]
    assert result[0]["suggested_labels"] == ["退换货", "尺码"]
    assert result[0]["status"] == "prelabeled"


def test_prelabel_rejects_unknown_empty_and_duplicate_labels():
    for bad in ('{"labels":["unknown"]}', '{"labels":[]}', '{"labels":["运费","运费"]}'):
        result = asyncio.run(prelabel_records([{"text": "运费谁付", "raw_hash": "abc"}], StubModel([bad, bad]), load_taxonomy()))
        assert result[0]["status"] == "prelabel_failed"
        assert result[0]["suggested_labels"] is None


def test_prelabel_sends_only_redacted_text_and_keeps_origin():
    class InspectModel:
        model_name = "configured-model"

        async def ainvoke(self, messages):
            assert len(messages) == 2
            assert messages[1] == {"role": "user", "content": "联系我[PHONE]"}
            assert "session-secret" not in str(messages)
            return '{"labels":["其他"]}'

    record = {"text": "联系我13800138000", "raw_hash": "raw-digest",
              "origin": "unknown", "session_id": "session-secret", "original_labels": None}
    result = asyncio.run(prelabel_records([record], InspectModel(), load_taxonomy()))
    assert result[0]["status"] == "prelabeled"
    assert result[0]["origin"] == "unknown"
    assert result[0]["model_version"] == "configured-model"
    assert "session_id" not in result[0]


def test_export_real_pool_marks_only_proven_script_sessions(tmp_path):
    from sqlalchemy import select
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine
    from app.database import Base
    from app.models.db_models import Conversation, LowConfidenceQuestion, Message

    async def scenario():
        engine = create_async_engine(f"sqlite+aiosqlite:///{tmp_path / 'pool.db'}")
        factory = async_sessionmaker(engine, expire_on_commit=False)
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        async with factory() as session:
            session.add_all([Conversation(session_id="return-submit-check-1"), Conversation(session_id="customer-maybe")])
            await session.flush()
            conversations = (await session.scalars(select(Conversation).order_by(Conversation.id))).all()
            session.add_all([
                Message(conversation_id=conversations[0].id, role="user", content="ordinary chat one"),
                Message(conversation_id=conversations[1].id, role="user", content="ordinary chat two"),
                LowConfidenceQuestion(conversation_id=conversations[0].id,
                                      raw_question="脚本问题", source="retrieval_low_conf"),
                LowConfidenceQuestion(conversation_id=None,
                                      raw_question="联系我13800138000", source="self_check"),
            ])
            await session.commit()
        output = tmp_path / "pool.jsonl"
        report = await export_real_pool(factory, output)
        await engine.dispose()
        return report, [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

    report, rows = asyncio.run(scenario())
    assert report["exported"] == 2
    assert [row["origin"] for row in rows] == ["known_script_test", "unknown"]
    assert rows[0]["text"] == "脚本问题"
    assert rows[1]["text"] == "联系我[PHONE]"
    assert all("ordinary chat" not in row["text"] for row in rows)
    assert all("session_id" not in row and "conversation_id" not in row for row in rows)
