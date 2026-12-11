"""API 路由"""
import logging
import json
from uuid import uuid4
from typing import Dict, Any
from fastapi import APIRouter, HTTPException, Request, Depends, Query
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sse_starlette.sse import EventSourceResponse
from app.models import (
    ChatRequest,
    ConversationListItem,
    ConversationListResponse,
    ConversationMessage,
    ConversationMessagesResponse,
    OrderOption,
    OrderOptionsResponse,
    OrderSelectionRequest,
    OrderSelectionResponse,
    CreateTicketActionRequest,
    CreateTicketActionResponse,
    TicketResumeRequest,
    ExtractionRequest,
    AfterSalesInfo,
    KnowledgeChunkDetail,
    FeedbackRequest,
    FeedbackResponse,
)
from app.models.db_models import Conversation, Message
from app.tools.implementations.create_ticket import create_ticket, extract_ticket_no
from app.services.tool_executor import ToolExecutor
from app.tools.registry import tool_registry
from app.tools.setup import setup_tools
from app.services import ChatService, ExtractionService
from app.database import get_db
from app.repositories.knowledge_repo import KnowledgeRepository
from app.repositories.conversation_repo import ConversationRepository
from app.repositories.message_repo import MessageRepository
from app.repositories.low_confidence_repo import LowConfidenceRepository
from app.workflow.demo_orders import list_demo_orders
from app.services.conversation_deletion import delete_owned_conversation

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# 创建路由
router = APIRouter(prefix="/api")
from app.api.return_routes import router as return_router
router.include_router(return_router)

# 初始化工具注册（模块加载时执行一次）
setup_tools()

# 初始化服务
chat_service = ChatService()
extraction_service = ExtractionService()


@router.post("/feedback", response_model=FeedbackResponse)
async def submit_feedback(
    request: FeedbackRequest,
    db: AsyncSession = Depends(get_db),
) -> FeedbackResponse:
    assistant = await db.get(Message, request.message_id)
    if assistant is None:
        raise HTTPException(status_code=404, detail="Message not found")
    if assistant.role != "assistant" or assistant.source_user_message_id is None:
        raise HTTPException(status_code=400, detail="Message is not linked to a user question")
    conversation = await db.get(Conversation, assistant.conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    if conversation.user_id != request.visitor_id.strip():
        raise HTTPException(status_code=403, detail="conversation belongs to another visitor")
    user_message = await db.get(Message, assistant.source_user_message_id)
    if (
        user_message is None
        or user_message.role != "user"
        or user_message.conversation_id != assistant.conversation_id
    ):
        raise HTTPException(status_code=400, detail="Invalid user question link")

    await LowConfidenceRepository(db).add(
        conversation_id=assistant.conversation_id,
        raw_question=user_message.content,
        source="user_feedback",
        reason="user_feedback",
        retrieved_chunks=assistant.retrieved_chunks,
        source_message_id=assistant.id,
    )
    await db.commit()
    return FeedbackResponse(status="accepted")


_SSE_EVENT_TYPES = {
    "return_form",
    "chunk",
    "tool_call",
    "tool_result",
    "citations",
    "workflow_stage",
    "ticket_preview",
    "ticket_fields",
    "action_options",
    "order_options",
    "agent_limit",
    "error",
    "done",
}


def _public_sse_event(event: dict[str, Any]) -> dict[str, Any] | None:
    """Keep the stream contract stable and omit checkpoint/internal fields."""

    event_type = event.get("type")
    if event_type not in _SSE_EVENT_TYPES:
        return None
    if event_type == "ticket_preview":
        return {
            "type": "ticket_preview",
            "conversation_id": event.get("conversation_id"),
            "tool_call_id": event.get("tool_call_id"),
            "ticket_type": event.get("ticket_type"),
            "description": event.get("description"),
        }
    if event_type == "ticket_fields":
        return {
            "type": "ticket_fields",
            "missing": event.get("missing", []),
            "options": event.get("options", []),
        }
    if event_type == 'return_form':
        return {'type':'return_form', **{key:event.get(key) for key in
                ('order_id','product','amount','conditions')}}
    if event_type == "chunk":
        return {"type": "chunk", "content": event.get("content", "")}
    if event_type == "tool_call":
        return {"type": "tool_call", "tool": event.get("tool"), "args": event.get("args", {})}
    if event_type == "tool_result":
        return {"type": "tool_result", "tool": event.get("tool"), "result": event.get("result")}
    if event_type == "citations":
        return {"type": "citations", "items": event.get("items", [])}
    if event_type == "workflow_stage":
        return {"type": "workflow_stage", **{key: value for key, value in event.items() if key != "type"}}
    if event_type == "action_options":
        return {"type": "action_options", "items": event.get("items", [])}
    if event_type == "order_options":
        return {"type": "order_options", "items": event.get("items", [])}
    if event_type == "agent_limit":
        return {"type": "agent_limit", "reason": event.get("reason")}
    if event_type == "error":
        return {
            "type": "error",
            "error": event.get("error", "InternalError"),
            "message": event.get("message", "Internal server error"),
        }
    payload = {"type": "done"}
    if event.get("assistant_message_id") is not None:
        payload["assistant_message_id"] = event["assistant_message_id"]
    return payload


def _sse_message(payload: dict[str, Any], *, error: bool = False) -> dict[str, str]:
    return {
        "event": "error" if error else "message",
        "data": json.dumps(payload, ensure_ascii=False),
    }


@router.post("/chat/test")
async def test_chat(request: ChatRequest):
    """测试端点 - 非流式模式"""
    from langchain_openai import ChatOpenAI
    from langchain_core.messages import HumanMessage
    from app.config import settings
    import json

    async def event_generator():
        try:
            # 非流式模式
            model = ChatOpenAI(
                model=settings.model_name,
                temperature=settings.temperature,
                base_url=settings.openai_api_base,
                api_key=settings.openai_api_key,
                streaming=False
            )

            response = await model.ainvoke([HumanMessage(content=request.message)])

            # 模拟流式发送
            content = response.content
            for char in content:
                yield {
                    "event": "message",
                    "data": json.dumps({"type": "chunk", "content": char})
                }

            yield {
                "event": "message",
                "data": json.dumps({"type": "done"})
            }
        except Exception as e:
            logger.error(f"Test stream error: {e}", exc_info=True)
            yield {
                "event": "error",
                "data": json.dumps({"error": str(e)})
            }

    return EventSourceResponse(event_generator())


@router.post(
    "/chat/actions/create-ticket",
    response_model=CreateTicketActionResponse,
)
async def create_ticket_action(
    request: CreateTicketActionRequest,
    db: AsyncSession = Depends(get_db),
) -> CreateTicketActionResponse:
    """Create one ticket only after an explicit frontend action."""

    session_id = request.session_id.strip()
    description = request.description.strip()
    if not session_id or not description:
        raise HTTPException(status_code=400, detail="session_id 和 description 不能为空")

    result = await db.execute(
        select(Conversation).where(Conversation.session_id == session_id)
    )
    conversation = result.scalar_one_or_none()
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found")

    tool_call_id = f"complaint-button-{uuid4().hex}"
    # Test and runtime refreshes may clear the process-wide registry; ensure
    # the builtin snapshot is present before executing the explicit action.
    if tool_registry.get_spec("create_ticket") is None:
        setup_tools()
    executor = ToolExecutor(db, tool_registry)
    executor.register_pending_confirmation(conversation.id, tool_call_id)
    tool_result = await executor.execute_tool_call(
        {
            "name": "create_ticket",
            "args": {"description": description, "ticket_type": request.ticket_type},
            "id": tool_call_id,
        },
        conversation.id,
        confirmation={
            "decision": "confirm",
            "tool_call_id": tool_call_id,
            "source": "complaint_button",
        },
    )
    if (tool_result.additional_kwargs or {}).get("tool_execution", {}).get("status") != "成功":
        raise HTTPException(status_code=422, detail="工单创建未完成")
    return CreateTicketActionResponse(
        status="created",
        ticket_no=extract_ticket_no(str(tool_result)),
    )


@router.get("/chat/orders", response_model=OrderOptionsResponse)
async def list_chat_orders(
    session_id: str,
    db: AsyncSession = Depends(get_db),
) -> OrderOptionsResponse:
    result = await db.execute(
        select(Conversation).where(Conversation.session_id == session_id)
    )
    if result.scalar_one_or_none() is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    items = [OrderOption.model_validate(order) for order in list_demo_orders()]
    return OrderOptionsResponse(items=items)


@router.post(
    "/chat/order-selection",
    response_model=OrderSelectionResponse,
)
async def select_chat_order(
    request: OrderSelectionRequest,
    db: AsyncSession = Depends(get_db),
) -> OrderSelectionResponse:
    result = await db.execute(
        select(Conversation).where(Conversation.session_id == request.session_id)
    )
    if result.scalar_one_or_none() is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    allowed_ids = {order["order_id"] for order in list_demo_orders()}
    if request.order_id not in allowed_ids:
        raise HTTPException(status_code=422, detail="Invalid order_id")
    if not await chat_service.has_pending_order_selection(request.session_id, db):
        raise HTTPException(status_code=422, detail="No pending order selection")
    return OrderSelectionResponse(status="accepted", order_id=request.order_id)


@router.api_route("/chat/stream", methods=["GET", "POST"])
async def stream_chat(
    request: Request,
    session_id: str = None,
    message: str = None,
    order_id: str = None,
    visitor_id: str = None,
    db: AsyncSession = Depends(get_db)
):
    """
    流式对话接口（支持 GET 和 POST）

    GET: 通过 URL 参数传递 session_id 和 message
    POST: 通过 JSON body 传递

    SSE 格式：data: {"type": "chunk", "content": "..."}
                  {"type": "tool_call", "tool": "...", "args": {...}}
                  {"type": "tool_result", "tool": "...", "result": "..."}
                  {"type": "done"}
    """
    # 处理 POST 请求
    if request.method == "POST":
        try:
            body = await request.json()
            session_id = body.get("session_id")
            message = body.get("message")
            order_id = body.get("order_id")
            visitor_id = body.get("visitor_id")
        except Exception:
            raise HTTPException(status_code=400, detail="Invalid JSON body")

    # 验证参数
    if not session_id or (not message and not order_id):
        raise HTTPException(status_code=400, detail="session_id 和 message/order_id 不能为空")

    if message is not None and not message.strip() and not order_id:
        raise HTTPException(status_code=400, detail="消息不能为空")

    if visitor_id is not None:
        visitor_id = visitor_id.strip() if isinstance(visitor_id, str) else ""
        if not visitor_id:
            raise HTTPException(status_code=422, detail="visitor_id must not be blank")
        conversation = await ConversationRepository(db).get_or_create(session_id)
        if conversation.user_id is not None and conversation.user_id != visitor_id:
            raise HTTPException(status_code=403, detail="conversation belongs to another visitor")
        if conversation.user_id is None:
            await ConversationRepository(db).bind_visitor(conversation.id, visitor_id)

    async def event_generator():
        try:
            if request.method == "POST":
                yield {
                    "event": "message",
                    "data": json.dumps(
                        {"type": "status", "message": "正在处理，请稍候"},
                        ensure_ascii=False,
                    ),
                }
            # 调用 ChatService.stream_chat（传入 db）
            if order_id:
                stream = chat_service.stream_chat(
                    session_id, message or "", db, order_id=order_id
                )
            else:
                stream = chat_service.stream_chat(session_id, message, db)
            async for event in stream:
                payload = _public_sse_event(event)
                if payload is not None:
                    yield _sse_message(payload, error=event.get("type") == "error")
                continue
                # event 是字典：{"type": "...", ...}

                if event["type"] == "tool_call":
                    # 推送工具调用状态帧
                    yield {
                        "event": "message",
                        "data": json.dumps({
                            "type": "tool_call",
                            "tool": event["tool"],
                            "args": event["args"]
                        })
                    }

                elif event["type"] == "tool_result":
                    # 推送工具结果帧
                    yield {
                        "event": "message",
                        "data": json.dumps({
                            "type": "tool_result",
                            "tool": event["tool"],
                            "result": event["result"]
                        })
                    }

                elif event["type"] == "chunk":
                    # 推送文本块
                    yield {
                        "event": "message",
                        "data": json.dumps({
                            "type": "chunk",
                            "content": event["content"]
                        })
                    }

                elif event["type"] == "ticket_preview":
                    # Only expose the confirmation card fields; checkpoint
                    # arguments and audit metadata stay server-side.
                    payload = _public_sse_event(event)
                    if payload is not None:
                        yield _sse_message(payload)

                elif event["type"] == "citations":
                    yield {
                        "event": "message",
                        "data": json.dumps({
                            "type": "citations",
                            "items": event["items"]
                        }, ensure_ascii=False)
                    }

                elif event["type"] == "workflow_stage":
                    yield {
                        "event": "message",
                        "data": json.dumps({
                            "type": "workflow_stage",
                            **{key: value for key, value in event.items() if key != "type"},
                        }, ensure_ascii=False)
                    }

                elif event["type"] == "action_options":
                    yield {
                        "event": "message",
                        "data": json.dumps({
                            "type": "action_options",
                            "items": event.get("items", []),
                        }, ensure_ascii=False)
                    }

                elif event["type"] == "order_options":
                    yield {
                        "event": "message",
                        "data": json.dumps({
                            "type": "order_options",
                            "items": event.get("items", []),
                        }, ensure_ascii=False)
                    }

                elif event["type"] == "agent_limit":
                    yield {
                        "event": "message",
                        "data": json.dumps({
                            "type": "agent_limit",
                            "reason": event.get("reason"),
                        }, ensure_ascii=False)
                    }

                elif event["type"] == "error":
                    yield {
                        "event": "error",
                        "data": json.dumps({
                            "error": event.get("error", "InternalError"),
                            "message": event.get("message", "抱歉，服务暂时繁忙，请稍后重试"),
                        }, ensure_ascii=False)
                    }

                elif event["type"] == "done":
                    # 推送完成信号
                    yield {
                        "event": "message",
                        "data": json.dumps({"type": "done"})
                    }

        except Exception as e:
            logger.error(f"Stream error: {e}", exc_info=True)
            yield _sse_message(
                {"type": "error", "error": "InternalError", "message": "Internal server error"},
                error=True,
            )
            return
            yield {
                "event": "error",
                "data": json.dumps({
                    "error": "InternalError",
                    "message": "抱歉，服务暂时繁忙，请稍后重试"
                })
            }

    return EventSourceResponse(
        event_generator(),
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/chat/ticket-resume")
async def resume_ticket(
    request: TicketResumeRequest,
    db: AsyncSession = Depends(get_db),
):
    """Resume a pending ticket confirmation and stream the result as SSE."""

    result = await db.execute(
        select(Conversation).where(Conversation.session_id == request.session_id)
    )
    if result.scalar_one_or_none() is None:
        raise HTTPException(status_code=422, detail="Conversation not found")

    initialization_error = None
    try:
        stream = chat_service.resume_ticket(
            request.session_id,
            request.decision,
            request.tool_call_id,
            db,
        )
        first = await stream.__anext__()
    except StopAsyncIteration:
        first = None
    except Exception:
        logger.error("Ticket resume initialization failed", exc_info=True)
        stream = None
        first = None
        initialization_error = {
            "type": "error",
            "error": "InternalError",
            "message": "Internal server error",
        }
    if first and first.get("type") == "error" and first.get("error") in {
        "InvalidDecision",
        "InvalidToolCall",
    }:
        raise HTTPException(
            status_code=422,
            detail=first.get("message", "Invalid ticket resume request"),
        )

    async def event_generator():
        event = first
        try:
            if initialization_error is not None:
                yield _sse_message(initialization_error, error=True)
                return
            while event is not None:
                payload = _public_sse_event(event)
                if payload is not None:
                    yield _sse_message(payload, error=event.get("type") == "error")
                try:
                    event = await stream.__anext__()
                except StopAsyncIteration:
                    event = None
        except Exception:
            logger.error("Ticket resume stream error", exc_info=True)
            yield _sse_message(
                {"type": "error", "error": "InternalError", "message": "Internal server error"},
                error=True,
            )

    return EventSourceResponse(
        event_generator(),
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
        },
    )


@router.get("/conversations", response_model=ConversationListResponse)
async def list_conversations(
    visitor_id: str = Query(..., min_length=1),
    db: AsyncSession = Depends(get_db),
) -> ConversationListResponse:
    """List conversations owned by one browser visitor, newest first."""
    visitor_id = visitor_id.strip()
    if not visitor_id:
        raise HTTPException(status_code=422, detail="visitor_id must not be blank")
    conversations = await ConversationRepository(db).list_for_visitor(visitor_id)
    items = []
    for conversation in conversations:
        first_user = await db.scalar(
            select(Message.content)
            .where(Message.conversation_id == conversation.id, Message.role == "user")
            .order_by(Message.id.asc())
            .limit(1)
        )
        items.append(
            ConversationListItem(
                conversation_id=conversation.id,
                session_id=conversation.session_id,
                preview=(first_user or "")[:120],
                updated_at=conversation.updated_at,
                has_summary=bool((conversation.summary or "").strip()),
            )
        )
    return ConversationListResponse(items=items)


@router.delete('/conversations/{conversation_id}')
async def delete_conversation(
    conversation_id: int,
    visitor_id: str = Query(..., min_length=1, max_length=100),
    db: AsyncSession = Depends(get_db),
) -> dict:
    return await delete_owned_conversation(db, conversation_id, visitor_id,
                                           chat_service.delete_conversation_state)


@router.get("/conversations/{conversation_id}/messages", response_model=ConversationMessagesResponse)
async def get_conversation_messages(
    conversation_id: int,
    visitor_id: str = Query(..., min_length=1),
    db: AsyncSession = Depends(get_db),
) -> ConversationMessagesResponse:
    """Reload persisted user and assistant messages for an owned conversation."""
    visitor_id = visitor_id.strip()
    if not visitor_id:
        raise HTTPException(status_code=422, detail="visitor_id must not be blank")
    conversation = await ConversationRepository(db).get_by_id(conversation_id)
    if conversation is None:
        raise HTTPException(status_code=404, detail="Conversation not found")
    if conversation.user_id != visitor_id:
        raise HTTPException(status_code=403, detail="conversation belongs to another visitor")
    rows = await MessageRepository(db).get_all_messages_by_conversation(conversation.id)
    messages = [
        ConversationMessage(
            id=row.id,
            role=row.role,
            content=row.content,
            created_at=row.created_at,
            feedback_eligible=(row.role == "assistant" and row.source_user_message_id is not None),
        )
        for row in rows
        if row.role in {"user", "assistant"}
    ]
    return ConversationMessagesResponse(
        conversation_id=conversation.id,
        session_id=conversation.session_id,
        messages=messages,
    )


@router.post("/chat/extract", response_model=AfterSalesInfo)
async def extract_info(request: ExtractionRequest) -> AfterSalesInfo:
    """
    结构化信息提取接口
    """
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="文本不能为空")

    try:
        result = await extraction_service.extract(request.text)
        return result
    except Exception as e:
        logger.error(f"Extraction error: {e}", exc_info=True)
        raise HTTPException(
            status_code=422,
            detail="无法解析该描述，请提供更多信息"
        )


@router.get(
    "/knowledge/chunks/{chunk_id}",
    response_model=KnowledgeChunkDetail,
)
async def get_knowledge_chunk(
    chunk_id: int,
    db: AsyncSession = Depends(get_db),
) -> KnowledgeChunkDetail:
    context = await KnowledgeRepository(db).get_context(chunk_id)
    if context is None:
        raise HTTPException(status_code=404, detail="Knowledge chunk not found")
    return KnowledgeChunkDetail.model_validate(context.model_dump())


@router.get("/chat/history/{session_id}")
async def get_history(
    session_id: str,
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    """
    查询会话历史（调试用）
    """
    conversation = await db.scalar(
        select(Conversation).where(Conversation.session_id == session_id)
    )
    if conversation is None:
        messages = []
    else:
        rows = await MessageRepository(db).get_all_messages_by_conversation(conversation.id)
        messages = [
            {"role": row.role, "content": row.content}
            for row in rows
            if row.role in {"user", "assistant"}
        ]

    return {
        "session_id": session_id,
        "messages": messages,
        "total_messages": len(messages)
    }
