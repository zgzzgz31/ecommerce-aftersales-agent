"""Result metadata shared by the tool execution and workflow layers."""

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ToolExecutionResult:
    content: str
    status: str
    retry_count: int
    duration_ms: int
    error_code: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "content": self.content,
            "status": self.status,
            "retry_count": self.retry_count,
            "duration_ms": self.duration_ms,
            "error_code": self.error_code,
        }
