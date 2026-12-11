"""Knowledge persistence and canonical embedding-text contracts."""
from app.knowledge.text import format_embedding_text
from app.models.db_models import KnowledgeChunk, KnowledgeJobCheckpoint, QaExtractionStaging


def test_format_embedding_text_excludes_metadata():
    """Metadata must not affect the text submitted for vectorization."""
    chunk = KnowledgeChunk(
        category="配送服务",
        questions="邮费是多少\n运费怎么收",
        answer="订单满99元包邮。",
        section_path="after-sales/shipping.md > 运费说明",
        content_type="manual",
        is_key_clause=True,
    )

    text = format_embedding_text(chunk)

    assert text == "分类：配送服务\n问题：邮费是多少\n运费怎么收\n答案：订单满99元包邮。"
    assert "section_path" not in text
    assert "manual" not in text


def test_approved_status_domains_are_exact():
    """Persistence state machines must not gain unapproved values."""
    assert set(KnowledgeChunk.__table__.c.vectorize_status.type.enums) == {"pending", "done"}
    assert set(QaExtractionStaging.__table__.c.status.type.enums) == {
        "extracted", "kept", "discarded"
    }
    assert list(KnowledgeJobCheckpoint.__table__.primary_key.columns.keys()) == [
        "task_name", "source_ref"
    ]
