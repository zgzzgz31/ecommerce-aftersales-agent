"""Canonical text representation used for knowledge embeddings."""
from typing import Protocol


class EmbeddableKnowledge(Protocol):
    category: str
    questions: str
    answer: str


def normalize_space(value: str) -> str:
    return " ".join(value.split()).strip()


def format_embedding_text(chunk: EmbeddableKnowledge) -> str:
    return f"分类：{chunk.category.strip()}\n问题：{chunk.questions.strip()}\n答案：{chunk.answer.strip()}"
