from pathlib import Path

import pytest

from app.knowledge.chunker import ChunkingError, chunk_document, chunk_text
from app.knowledge.markdown_parser import parse_document


@pytest.fixture
def fixture_dir() -> Path:
    return Path(__file__).parents[1] / "fixtures" / "knowledge"


def test_sentence_overlap_never_starts_or_ends_mid_sentence():
    chunks = chunk_text(
        "第一句说明退货范围。第二句说明申请入口。第三句说明审核时间。第四句说明退款到账。",
        soft_limit=24,
        overlap_target=10,
        hard_limit=100,
    )

    assert len(chunks) >= 2
    assert all(item[-1] in "。！？!?；;" for item in chunks)
    assert chunks[0].endswith("第二句说明申请入口。")
    assert chunks[1].startswith("第二句说明申请入口。")


def test_overlap_does_not_expand_an_otherwise_soft_limit_sentence():
    chunks = chunk_text(
        "甲乙丙丁戊己。庚辛壬癸子丑。",
        soft_limit=10,
        overlap_target=10,
        hard_limit=100,
    )

    assert chunks == ["甲乙丙丁戊己。", "庚辛壬癸子丑。"]


def test_large_table_chunks_repeat_header(fixture_dir):
    doc = parse_document(fixture_dir / "large-table.md", fixture_dir)
    chunks = chunk_document(doc, soft_limit=90, overlap_target=20, hard_limit=300)
    table_chunks = [chunk.answer for chunk in chunks if "| 地区 |" in chunk.answer]

    assert len(table_chunks) > 1
    assert all("| 地区 | 时效 | 快递 | 备注 |" in chunk for chunk in table_chunks)
    assert all("| --- | --- | --- | --- |" in chunk for chunk in table_chunks)


def test_overlong_indivisible_sentence_fails_with_source():
    with pytest.raises(ChunkingError, match="shipping.md > 运费说明"):
        chunk_text("没有句号" * 100, 40, 10, 80, source="shipping.md > 运费说明")
