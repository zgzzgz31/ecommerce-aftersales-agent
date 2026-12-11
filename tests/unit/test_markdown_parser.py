from pathlib import Path

import pytest

from app.knowledge.markdown_parser import parse_document
from app.knowledge.chunker import chunk_document


@pytest.fixture
def fixture_dir() -> Path:
    return Path(__file__).parents[1] / "fixtures" / "knowledge"


def test_front_matter_headings_and_important_block(fixture_dir):
    doc = parse_document(fixture_dir / "structured.md", fixture_dir)

    assert doc.category == "售后服务"
    assert doc.content_type == "policy"
    assert doc.sections[0].heading_path == ["退货政策"]
    critical = [block for section in doc.sections for block in section.blocks if block.important]
    assert len(critical) == 1
    assert "七天内提交" in critical[0].source


def test_parser_uses_repository_relative_section_path(fixture_dir):
    doc = parse_document(fixture_dir / "structured.md", fixture_dir)

    assert doc.source_ref == "structured.md"
    assert doc.sections[0].section_path == "structured.md > 退货政策"


def test_important_annotation_is_metadata_only(fixture_dir):
    """Retaining the annotation in block source contaminates canonical answer text."""
    candidates = chunk_document(
        parse_document(fixture_dir / "structured.md", fixture_dir), 400, 40, 800
    )
    critical = [item for item in candidates if item.is_key_clause]
    assert len(critical) == 1
    assert "[!IMPORTANT]" not in critical[0].answer
    assert "七天内提交" in critical[0].answer
