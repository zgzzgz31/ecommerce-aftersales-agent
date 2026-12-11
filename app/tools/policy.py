"""Local access policy for built-in tools."""
from typing import Literal

_LOCAL_ACCESS: dict[str, Literal["read", "write"]] = {
    "query_order": "read", "query_product": "read", "query_faq": "read", "create_ticket": "write",
    "submit_return_application": "write",
}

def local_access_for(tool_name: str) -> Literal["read", "write"] | None:
    return _LOCAL_ACCESS.get(tool_name)
