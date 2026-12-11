"""Structure-aware Markdown parsing for offline knowledge ingestion."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

import yaml
from markdown_it import MarkdownIt


class DocumentFormatError(ValueError):
    """Raised when a Markdown knowledge document has invalid metadata."""


@dataclass(frozen=True)
class MarkdownBlock:
    kind: str
    source: str
    important: bool
    start_line: int


@dataclass
class MarkdownSection:
    title: str
    level: int
    heading_path: list[str]
    section_path: str
    blocks: list[MarkdownBlock] = field(default_factory=list)


@dataclass(frozen=True)
class ParsedDocument:
    source_ref: str
    category: str | None
    content_type: str
    sections: list[MarkdownSection]


CONTENT_TYPES_BY_DIRECTORY = {
    "policies": "policy",
    "product-faq": "faq",
    "after-sales": "manual",
}


def parse_document(path: Path, source_root: Path) -> ParsedDocument:
    """Parse one Markdown document into heading-scoped source blocks."""
    source_path = Path(path)
    root_path = Path(source_root)
    source_ref = source_path.resolve().relative_to(root_path.resolve()).as_posix()
    front_matter, body_lines, body_offset = _split_front_matter(
        source_path.read_text(encoding="utf-8")
    )
    metadata = _load_metadata(front_matter, source_path)
    content_type = metadata.get("content_type") or _derive_content_type(source_ref, source_path)

    tokens = MarkdownIt("commonmark").enable("table").parse("".join(body_lines))
    sections: list[MarkdownSection] = []
    heading_stack: list[str | None] = [None] * 6
    current_section: MarkdownSection | None = None

    for index, token in enumerate(tokens):
        if token.type == "heading_open":
            title = tokens[index + 1].content
            level = int(token.tag[1])
            heading_stack[level - 1] = title
            for stack_index in range(level, len(heading_stack)):
                heading_stack[stack_index] = None
            heading_path = [item for item in heading_stack if item is not None]
            current_section = MarkdownSection(
                title=title,
                level=level,
                heading_path=heading_path,
                section_path=" > ".join([source_ref, *heading_path]),
            )
            sections.append(current_section)
            continue

        if current_section is None or token.level != 0 or token.map is None:
            continue

        kind = _top_level_block_kind(token.type)
        if kind is None:
            continue

        start, end = token.map
        source = "".join(body_lines[start:end])
        important = token.type == "blockquote_open" and source.lstrip().startswith(
            "> [!IMPORTANT]"
        )
        if important:
            source = source.replace("[!IMPORTANT]", "", 1)
        current_section.blocks.append(
            MarkdownBlock(
                kind=kind,
                source=source,
                important=important,
                start_line=body_offset + start + 1,
            )
        )

    return ParsedDocument(
        source_ref=source_ref,
        category=metadata.get("category"),
        content_type=content_type,
        sections=sections,
    )


def _split_front_matter(source: str) -> tuple[str, list[str], int]:
    lines = source.splitlines(keepends=True)
    if not lines or lines[0].strip() != "---":
        return "", lines, 0

    for index in range(1, len(lines)):
        if lines[index].strip() == "---":
            return "".join(lines[1:index]), lines[index + 1 :], index + 1
    raise DocumentFormatError("front matter is missing its closing delimiter")


def _load_metadata(front_matter: str, path: Path) -> dict[str, str]:
    try:
        metadata = yaml.safe_load(front_matter) or {}
    except yaml.YAMLError as error:
        raise DocumentFormatError(f"invalid front matter in {path}") from error

    if not isinstance(metadata, dict):
        raise DocumentFormatError(f"front matter in {path} must be a mapping")

    allowed_keys = {"category", "content_type"}
    if set(metadata) - allowed_keys or any(
        not isinstance(value, str) for value in metadata.values()
    ):
        raise DocumentFormatError(
            f"front matter in {path} may contain only string category/content_type values"
        )
    return metadata


def _derive_content_type(source_ref: str, path: Path) -> str:
    parts = PurePosixPath(source_ref).parts
    if parts and parts[0] in CONTENT_TYPES_BY_DIRECTORY:
        return CONTENT_TYPES_BY_DIRECTORY[parts[0]]
    raise DocumentFormatError(f"missing content_type for {path}")


def _top_level_block_kind(token_type: str) -> str | None:
    kinds = {
        "paragraph_open": "paragraph",
        "blockquote_open": "blockquote",
        "table_open": "table",
        "bullet_list_open": "list",
        "ordered_list_open": "list",
        "fence": "code",
        "code_block": "code",
        "html_block": "html",
    }
    return kinds.get(token_type)
