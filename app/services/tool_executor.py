"""Schema-validated, policy-aware tool execution with best-effort auditing."""

from __future__ import annotations

import asyncio
import json
import logging
import socket
import threading
import time
from typing import Any

from jsonschema import Draft202012Validator, ValidationError
from langchain_core.messages import ToolMessage
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.repositories.message_repo import MessageRepository
from app.repositories.tool_audit_repo import ToolAuditRepository
from app.tools.policy import local_access_for
from app.tools.registry import ToolRegistry
from app.tools.results import ToolExecutionResult
from app.tools.spec import ToolSpec
from app.services.return_application_service import overlay_return_progress

logger = logging.getLogger(__name__)

AUDIT_SUCCESS = "成功"
AUDIT_FAILURE = "失败"
AUDIT_TIMEOUT = "超时"
AUDIT_VALIDATION = "校验拦下"
AUDIT_PERMISSION = "权限拒绝"
WRITE_CONFIRMATION_MESSAGE = "权限拒绝：该操作需要明确确认后才能执行，请确认后重试。"
EMPTY_RESULT_MESSAGE = "没有查询到相关信息。"

_FIELD_LABELS: dict[str, dict[str, str]] = {
    "query_order": {
        "order_id": "订单号", "status": "订单状态", "product": "商品",
        "amount": "金额", "order_time": "下单时间",
        "application_no": "退货申请编号", "return_status": "退货申请状态",
    },
    "query_product": {
        "product_id": "商品ID", "name": "商品名称", "category": "分类",
        "price": "价格", "stock": "库存", "description": "商品描述",
    },
    "query_faq": {"question": "问题", "answer": "答复", "category": "分类", "score": "相关度"},
    "query_logistics": {
        "tracking_no": "物流单号", "tracking_number": "物流单号", "courier": "承运方",
        "carrier": "承运方", "current_location": "当前位置", "status": "物流状态",
        "status_text": "状态说明", "estimated_delivery": "预计送达", "order_id": "订单号",
        "history": "物流轨迹",
    },
    "query_warranty": {"product": "商品", "warranty_status": "保修状态", "expires_at": "保修截止"},
    "create_ticket": {"ticket_no": "工单号", "ticket_type": "工单类型", "status": "处理状态"},
    "submit_return_application": {"application_no":"退货申请编号","order_id":"订单号","return_status":"申请状态"},
}
_FIELD_LABELS["query_warranty"].update({
    "order_id": "Order ID", "warranty_period": "Warranty period",
    "status_text": "Status", "coverage": "Coverage",
})
_FIELD_LABELS["query_return_progress"] = {
    "order_id": "Order ID", "return_status": "Return status",
    "status_text": "Status", "refund_method": "Refund method",
    "application_no": "退货申请编号",
}
_FIELD_ALLOWLIST: dict[str, set[str]] = {
    name: set(labels) for name, labels in _FIELD_LABELS.items()
}
_FIELD_ALLOWLIST["query_faq"] = {
    "status", "canonical_query", "reason", "question", "answer", "category", "score", "evidence",
}
_FIELD_LABELS["query_faq"].update({"status": "状态", "canonical_query": "检索问题", "reason": "原因", "evidence": "依据"})
_SAFE_GENERIC_FIELDS = {"id", "name", "status", "message", "result", "description", "title", "code"}
_NESTED_ALLOWLIST: dict[tuple[str, str], set[str]] = {
    ("query_faq", "evidence"): {
        "citation", "chunk_id", "score", "section_path", "content_type", "question", "answer",
    },
}
_VALUE_LABELS: dict[str, dict[str, str]] = {
    "status": {
        "pending": "待处理", "processing": "处理中", "resolved": "已解决", "closed": "已关闭",
        "shipped": "已发货", "in_transit": "运输中", "delivered": "已送达",
        "待发货": "待发货", "运输中": "运输中", "已签收": "已签收",
    },
    "ticket_type": {"refund": "退款", "complaint": "投诉", "technical": "技术支持", "other": "其他"},
    "warranty_status": {"active": "保修中", "expired": "已过保", "none": "无保修"},
}


class ToolExecutor:
    MAX_RETRIES = 1
    TIMEOUT_SECONDS = 5
    RETRY_DELAY_SECONDS = 0.5
    TOOLS_NEED_DB = {"query_faq", "create_ticket", "submit_return_application"}
    TOOLS_NEED_CONVERSATION_ID = {"create_ticket", "submit_return_application"}
    _pending_confirmations: set[tuple[int, str]] = set()
    _pending_lock = threading.Lock()

    def __init__(self, db: AsyncSession, tool_registry: ToolRegistry):
        self.db = db
        self.registry = tool_registry
        self.message_repo = MessageRepository(db)
        self.audit_repo = ToolAuditRepository(db)
    def register_pending_confirmation(self, conversation_id: int, tool_call_id: str) -> None:
        """Register a one-shot server-side confirmation slot for a tool call."""
        if tool_call_id:
            with self._pending_lock:
                self._pending_confirmations.add((conversation_id, str(tool_call_id)))

    async def execute_tool_call(
        self,
        tool_call: dict[str, Any],
        conversation_id: int,
        *,
        confirmation: dict[str, Any] | None = None,
    ) -> ToolMessage:
        tool_name = str(tool_call.get("name", ""))
        tool_call_id = str(tool_call.get("id", ""))
        raw_args = tool_call.get("args", {})
        args = raw_args
        started = time.monotonic()
        attempts = 0
        spec = self.registry.get_spec(tool_name)
        status = AUDIT_FAILURE
        error_code: str | None = None
        error_message: str | None = None
        content = ""

        try:
            if spec is None:
                content = f"工具 '{tool_name}' 不存在。"
                error_code = "unknown_tool"
            else:
                access = self._effective_access(spec)
                if access not in {"read", "write"}:
                    status, error_code = AUDIT_PERMISSION, "policy_denied"
                    error_message = "Tool access is not permitted by local policy."
                    content = "该工具未获本地访问策略授权，无法执行。"
                elif access == "write" and not self._confirmation_matches(
                    conversation_id, tool_call_id, confirmation
                ):
                    status, error_code = AUDIT_PERMISSION, "confirmation_required"
                    error_message = "An explicit confirmation matching this tool call is required."
                    content = WRITE_CONFIRMATION_MESSAGE
                else:
                    try:
                        if not isinstance(args, dict):
                            raise ValidationError("tool arguments must be an object")
                        Draft202012Validator.check_schema(spec.parameters_schema or {"type": "object"})
                        Draft202012Validator(spec.parameters_schema or {"type": "object"}).validate(args)
                    except ValidationError as exc:
                        status, error_code = AUDIT_VALIDATION, "invalid_arguments"
                        error_message = exc.message
                        content = f"工具参数校验失败：{exc.message}"
                    except Exception as exc:
                        status, error_code = AUDIT_VALIDATION, "invalid_schema"
                        error_message = str(exc)
                        content = f"工具参数校验失败：工具 schema 无效（{exc}）"

                    if not error_code:
                        try:
                            raw_result, attempts = await self._invoke(spec, args, conversation_id, access)
                            raw_result = await overlay_return_progress(self.db, conversation_id, tool_name, args, raw_result)
                            if raw_result is None or raw_result == "" or raw_result == [] or raw_result == {}:
                                content = EMPTY_RESULT_MESSAGE
                            else:
                                content = self._format_result(tool_name, raw_result)
                            status = AUDIT_SUCCESS
                        except (asyncio.TimeoutError, TimeoutError) as exc:
                            status, error_code = AUDIT_TIMEOUT, "timeout"
                            error_message = str(exc) or "Tool execution timed out."
                            content = "工具执行超时，请稍后重试。"
                        except Exception as exc:
                            status, error_code = AUDIT_FAILURE, "execution_failed"
                            error_message = str(exc)
                            content = f"工具执行失败：{exc}"
        except Exception as exc:
            status, error_code = AUDIT_FAILURE, "executor_failed"
            error_message = str(exc)
            content = f"工具执行失败：{exc}"
            logger.exception("Tool executor failed for %s", tool_name)
        finally:
            execution = ToolExecutionResult(
                content=content,
                status=status,
                retry_count=attempts,
                duration_ms=max(0, int((time.monotonic() - started) * 1000)),
                error_code=error_code,
            )
            await self._audit(
                conversation_id=conversation_id,
                tool_call_id=tool_call_id,
                tool_name=tool_name,
                spec=spec,
                args=args,
                result=execution,
                error_message=error_message,
            )
            await self._record_tool_result(
                conversation_id, tool_call_id, tool_name, args, execution.content
            )

        return ToolMessage(
            content=content,
            tool_call_id=tool_call_id,
            additional_kwargs={"tool_execution": execution.as_dict()},
        )

    @staticmethod
    def _effective_access(spec: ToolSpec) -> str | None:
        local_access = local_access_for(spec.name)
        if local_access is not None:
            return local_access
        # Dynamic tools may be read-only by default, but an unlisted write
        # tool is never allowed to elevate itself through metadata alone.
        return "read" if spec.access == "read" else None

    def _confirmation_matches(
        self,
        conversation_id: int,
        tool_call_id: str,
        confirmation: dict[str, Any] | None,
    ) -> bool:
        key = (conversation_id, tool_call_id)
        if not confirmation or not tool_call_id or confirmation.get("tool_call_id") != tool_call_id:
            return False
        with self._pending_lock:
            if key not in self._pending_confirmations:
                return False
            # A confirmation slot is consumed for both confirm and cancel, so
            # it cannot be replayed or used after a cancellation.
            self._pending_confirmations.remove(key)
            return confirmation.get("decision") == "confirm"

    async def _invoke(
        self, spec: ToolSpec, args: dict[str, Any], conversation_id: int, access: str
    ) -> tuple[Any, int]:
        if spec.name=='query_return_progress' and hasattr(self.db,'execute'):
            local=await overlay_return_progress(self.db,conversation_id,spec.name,args,None)
            if isinstance(local,dict) and local.get('application_no'):
                return local,0
        execution_args = dict(args)
        if spec.name in self.TOOLS_NEED_DB:
            execution_args["db"] = self.db
        if spec.name in self.TOOLS_NEED_CONVERSATION_ID:
            execution_args["conversation_id"] = conversation_id
        timeout = (
            settings.knowledge_runtime_timeout_seconds
            if spec.name == "query_faq"
            else self.TIMEOUT_SECONDS
        )
        retry_count = 0
        while True:
            try:
                result = await asyncio.wait_for(spec.tool.ainvoke(execution_args), timeout=timeout)
                return result, retry_count
            except (asyncio.TimeoutError, TimeoutError, ConnectionError, OSError, socket.error):
                if access != "read" or retry_count >= self.MAX_RETRIES:
                    raise
                retry_count += 1
                if self.RETRY_DELAY_SECONDS:
                    await asyncio.sleep(self.RETRY_DELAY_SECONDS)

    async def _execute_with_retry(
        self, tool: Any, args: Any, conversation_id: int
    ) -> Any:
        """Compatibility helper retained for direct service callers and old tests."""
        spec = self.registry.get_spec(getattr(tool, "name", ""))
        if spec is None:
            spec = ToolSpec(
                getattr(tool, "name", "unknown"), "", {}, "builtin", None,
                local_access_for(getattr(tool, "name", "")) or "read", tool,
            )
        try:
            result, _ = await self._invoke(spec, args, conversation_id, self._effective_access(spec) or "read")
            return result
        except (asyncio.TimeoutError, TimeoutError) as exc:
            timeout = settings.knowledge_runtime_timeout_seconds if spec.name == "query_faq" else self.TIMEOUT_SECONDS
            raise Exception(f"工具执行超时 ({timeout}秒)") from exc

    @staticmethod
    def _format_result(tool_name: str, result: Any) -> str:
        if isinstance(result, str):
            try:
                result = json.loads(result)
            except (TypeError, json.JSONDecodeError):
                return result
        if isinstance(result, list) and result and all(
            isinstance(item, dict) and item.get("type") == "text"
            for item in result
        ):
            text = "\n".join(str(item.get("text", "")) for item in result).strip()
            try:
                decoded = json.loads(text)
            except (TypeError, json.JSONDecodeError):
                return text or EMPTY_RESULT_MESSAGE
            return ToolExecutor._format_result(tool_name, decoded)
        if isinstance(result, dict):
            return ToolExecutor._format_mapping(tool_name, result)
        if isinstance(result, list):
            safe_items = [ToolExecutor._safe_mapping(tool_name, item) if isinstance(item, dict) else item for item in result]
            return json.dumps(safe_items, ensure_ascii=False)
        return str(result)

    @staticmethod
    def _format_mapping(tool_name: str, result: dict[str, Any]) -> str:
        labels = _FIELD_LABELS.get(tool_name, {})
        allowed = _FIELD_ALLOWLIST.get(tool_name, _SAFE_GENERIC_FIELDS)
        fields = [(key, value) for key, value in result.items() if key in allowed]
        if not fields:
            return "工具已返回结果，但没有可展示的公开字段。"
        return "\n".join(
            f"{labels.get(key, key)}：{ToolExecutor._json_value(value, key, tool_name)}"
            for key, value in fields
        )

    @staticmethod
    def _safe_mapping(tool_name: str, result: dict[str, Any]) -> dict[str, Any]:
        allowed = _FIELD_ALLOWLIST.get(tool_name, _SAFE_GENERIC_FIELDS)
        return {
            key: ToolExecutor._safe_value(value, key, tool_name)
            for key, value in result.items()
            if key in allowed
        }

    @staticmethod
    def _safe_value(value: Any, field_name: str, tool_name: str) -> Any:
        if isinstance(value, dict):
            allowed = _NESTED_ALLOWLIST.get((tool_name, field_name), _SAFE_GENERIC_FIELDS)
            return {
                key: ToolExecutor._safe_value(item, key, tool_name)
                for key, item in value.items() if key in allowed
            }
        if isinstance(value, list):
            return [ToolExecutor._safe_value(item, field_name, tool_name) for item in value]
        if isinstance(value, str) and field_name in _VALUE_LABELS:
            return _VALUE_LABELS[field_name].get(value, value)
        return value

    @staticmethod
    def _json_value(value: Any, field_name: str | None = None, tool_name: str | None = None) -> str:
        if field_name in _VALUE_LABELS and isinstance(value, str):
            return _VALUE_LABELS[field_name].get(value, value)
        if isinstance(value, dict):
            allowed = _NESTED_ALLOWLIST.get((tool_name or "", field_name or ""), _SAFE_GENERIC_FIELDS)
            value = {key: item for key, item in value.items() if key in allowed}
        elif isinstance(value, list):
            value = [
                ToolExecutor._json_value(item, field_name, tool_name) if isinstance(item, (dict, list)) else item
                for item in value
            ]
        return json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else str(value)

    async def _audit(
        self,
        *,
        conversation_id: int,
        tool_call_id: str,
        tool_name: str,
        spec: ToolSpec | None,
        args: Any,
        result: ToolExecutionResult,
        error_message: str | None,
    ) -> None:
        try:
            await self.audit_repo.record(
                conversation_id=conversation_id,
                tool_call_id=tool_call_id,
                tool_name=tool_name or "unknown",
                tool_source=spec.source if spec and spec.source in {"builtin", "mcp"} else "builtin",
                mcp_server=spec.mcp_server if spec else None,
                arguments=args,
                result_summary=result.content[:2000],
                status=result.status,
                error_message=error_message,
                retry_count=result.retry_count,
                duration_ms=result.duration_ms,
            )
        except Exception:
            logger.exception("Best-effort tool audit failed for %s", tool_call_id)

    async def _record_tool_result(
        self, conversation_id: int, tool_call_id: str, tool_name: str,
        tool_args: Any, result: str,
    ) -> None:
        try:
            await self.message_repo.add_message(
                conversation_id=conversation_id,
                role="tool",
                content=result,
                tool_call_id=tool_call_id,
                tool_name=tool_name or "unknown",
                tool_args=tool_args,
            )
        except Exception:
            logger.exception("Failed to persist tool result message for %s", tool_call_id)
