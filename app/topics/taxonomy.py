"""Authoritative ordered topic labels and framework-independent decoding."""

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path


_DEFAULT_PATH = "configs/ch10/topic-taxonomy.json"
_REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Taxonomy:
    version: str
    labels: tuple[str, ...]
    sha256: str


def load_taxonomy(path: str = _DEFAULT_PATH) -> Taxonomy:
    """Hash original file bytes; preserve its label order without sorting.

    The default path is anchored to the repository. Explicit paths otherwise
    follow normal filesystem semantics, including paths relative to cwd.
    """
    resolved = _REPOSITORY_ROOT / path if str(path) == _DEFAULT_PATH else Path(path)
    raw = resolved.read_bytes()
    data = json.loads(raw)
    if not isinstance(data, dict):
        raise ValueError("Taxonomy must be a JSON object")
    version, entries = data.get("version"), data.get("labels")
    if not isinstance(version, str) or not version.strip():
        raise ValueError("Taxonomy version must be nonblank")
    if not isinstance(entries, list) or len(entries) != 17:
        raise ValueError("Taxonomy must contain exactly 17 labels")
    labels = tuple(entry.get("name") if isinstance(entry, dict) else None for entry in entries)
    if any(not isinstance(label, str) or not label.strip() for label in labels):
        raise ValueError("Taxonomy labels must be nonblank strings")
    if len(set(labels)) != 17 or "其他" not in labels:
        raise ValueError("Taxonomy requires unique labels including 其他")
    return Taxonomy(version=version, labels=labels, sha256=hashlib.sha256(raw).hexdigest())


def validate_labels(labels: list[str], taxonomy: Taxonomy) -> list[str]:
    """Require a nonempty unique subset; return labels in taxonomy order."""
    if not isinstance(labels, list) or not labels:
        raise ValueError("Labels must be a nonempty list")
    if any(not isinstance(label, str) or label not in taxonomy.labels for label in labels):
        raise ValueError("Labels must belong to the taxonomy")
    if len(labels) != len(set(labels)):
        raise ValueError("Duplicate labels are not allowed")
    assigned = set(labels)
    return [label for label in taxonomy.labels if label in assigned]


def encode_labels(labels: list[str], taxonomy: Taxonomy) -> list[float]:
    assigned = set(validate_labels(labels, taxonomy))
    return [float(label in assigned) for label in taxonomy.labels]


def decode_logits(logits: list[list[float]], threshold: float,
                  taxonomy: Taxonomy) -> tuple[list[list[str]], int]:
    """Apply stable independent sigmoid, selecting probabilities >= threshold.

    Empty batches are valid. An empty selection falls back to 其他, counted
    separately from a model that selected 其他 directly. No softmax is used.
    """
    if (isinstance(threshold, bool) or not isinstance(threshold, (int, float))
            or not math.isfinite(threshold) or not 0 <= threshold <= 1):
        raise ValueError("Threshold must be finite and in [0, 1]")
    if not isinstance(logits, list):
        raise ValueError("Logits must be a list of rows")
    decoded, fallback_count = [], 0
    for row in logits:
        if not isinstance(row, list) or len(row) != len(taxonomy.labels):
            raise ValueError("Each logits row must match the taxonomy width")
        selected = []
        for label, value in zip(taxonomy.labels, row):
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value)):
                raise ValueError("Logits must be finite numbers")
            if value >= 0:
                probability = 1 / (1 + math.exp(-value))
            else:
                exp_value = math.exp(value)
                probability = exp_value / (1 + exp_value)
            if probability >= threshold:
                selected.append(label)
        if not selected:
            selected = ["其他"]
            fallback_count += 1
        decoded.append(selected)
    return decoded, fallback_count
