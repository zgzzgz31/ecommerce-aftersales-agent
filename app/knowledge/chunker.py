"""Sentence- and table-aware chunking for parsed Markdown knowledge."""

from __future__ import annotations

import re

from app.knowledge.markdown_parser import MarkdownSection, ParsedDocument
from app.knowledge.schemas import KnowledgeCandidate


SENTENCE_END = set("。！？!?；;")


class ChunkingError(ValueError):
    """Raised when a source unit cannot fit inside the configured hard limit."""


def split_complete_sentences(text: str) -> list[str]:
    sentences, start = [], 0
    for index, char in enumerate(text):
        if char in SENTENCE_END:
            sentence = text[start : index + 1].strip()
            if sentence:
                sentences.append(sentence)
            start = index + 1
    tail = text[start:].strip()
    if tail:
        sentences.append(tail)
    return sentences


def chunk_text(
    text: str,
    soft_limit: int,
    overlap_target: int,
    hard_limit: int,
    source: str | None = None,
) -> list[str]:
    """Chunk text at complete sentence boundaries, retaining sentence overlap."""
    sentences = [
        sentence
        for paragraph in re.split(r"\r?\n\s*\r?\n", text.strip())
        for sentence in split_complete_sentences(paragraph)
    ]
    if not sentences:
        return []

    source_name = source or "unknown source"
    if any(len(sentence) > hard_limit for sentence in sentences):
        raise ChunkingError(source_name)

    chunks: list[str] = []
    current: list[str] = []
    current_is_overlap = False
    index = 0
    while index < len(sentences):
        sentence = sentences[index]
        candidate = "".join([*current, sentence])
        if not current or len(candidate) <= soft_limit:
            current.append(sentence)
            current_is_overlap = False
            index += 1
            continue

        if current_is_overlap:
            current = []
            current_is_overlap = False
            continue

        chunks.append("".join(current))
        current = _overlap_suffix(current, overlap_target)
        current_is_overlap = True

    if current:
        chunks.append("".join(current))
    return chunks


def chunk_document(
    document: ParsedDocument,
    soft_limit: int,
    overlap_target: int,
    hard_limit: int,
) -> list[KnowledgeCandidate]:
    """Map parsed blocks to ordered knowledge candidates."""
    candidates: list[KnowledgeCandidate] = []
    for section in document.sections:
        category, questions = candidate_fields(document, section)
        for block in section.blocks:
            if block.kind == "table":
                answers = _chunk_table(block.source, soft_limit, hard_limit, section.section_path)
            else:
                answers = chunk_text(
                    block.source,
                    soft_limit,
                    overlap_target,
                    hard_limit,
                    section.section_path,
                )
            candidates.extend(
                KnowledgeCandidate(
                    category=category,
                    questions=questions,
                    answer=answer,
                    section_path=section.section_path,
                    content_type=document.content_type,
                    is_key_clause=block.important,
                )
                for answer in answers
            )
    return candidates


def candidate_fields(document: ParsedDocument, section: MarkdownSection) -> tuple[str, str]:
    parents = section.heading_path[:-1]
    category = document.category or " > ".join(parents) or section.heading_path[0]
    questions = section.title
    return category, questions


def _overlap_suffix(sentences: list[str], overlap_target: int) -> list[str]:
    suffix: list[str] = []
    length = 0
    for sentence in reversed(sentences):
        if suffix and length + len(sentence) > overlap_target:
            break
        if not suffix and len(sentence) > overlap_target:
            return [sentence]
        suffix.insert(0, sentence)
        length += len(sentence)
    return suffix or [sentences[-1]]


def _chunk_table(
    source: str,
    soft_limit: int,
    hard_limit: int,
    section_path: str,
) -> list[str]:
    lines = source.strip().splitlines()
    if len(lines) < 3:
        return chunk_text(source, soft_limit, 0, hard_limit, section_path)

    header, delimiter, *rows = lines
    prefix = f"{header}\n{delimiter}"
    chunks: list[str] = []
    current_rows: list[str] = []
    for row in rows:
        single_row = f"{prefix}\n{row}"
        if len(single_row) > hard_limit:
            raise ChunkingError(section_path)

        candidate_rows = [*current_rows, row]
        candidate = f"{prefix}\n" + "\n".join(candidate_rows)
        if current_rows and len(candidate) > soft_limit:
            chunks.append(f"{prefix}\n" + "\n".join(current_rows))
            current_rows = []
        current_rows.append(row)

    if current_rows:
        chunks.append(f"{prefix}\n" + "\n".join(current_rows))
    return chunks
