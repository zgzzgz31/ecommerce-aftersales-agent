"""Pydantic 数据模型"""
from datetime import datetime
from typing import Optional, Literal
from pydantic import BaseModel, ConfigDict, Field, StrictFloat, field_validator


def _require_nonblank(value: str) -> str:
    if not value.strip():
        raise ValueError("must not be blank")
    return value


class OrderSelectionRequest(BaseModel):
    """Request to resume a pending business message for a selected order."""

    model_config = ConfigDict(extra="forbid")

    session_id: str
    order_id: str

    _validate_session_id = field_validator("session_id")(_require_nonblank)
    _validate_order_id = field_validator("order_id")(_require_nonblank)


class OrderSelectionResponse(BaseModel):
    """Accepted order-selection response."""

    model_config = ConfigDict(extra="forbid")

    status: Literal["accepted"]
    order_id: str

    _validate_order_id = field_validator("order_id")(_require_nonblank)


class OrderOption(BaseModel):
    """Public order-card fields."""

    model_config = ConfigDict(extra="forbid")

    order_id: str
    product: str
    status: str
    amount: StrictFloat = Field(..., ge=0)

    _validate_order_id = field_validator("order_id")(_require_nonblank)


class OrderOptionsResponse(BaseModel):
    """Public order cards available for a session."""

    model_config = ConfigDict(extra="forbid")

    items: list[OrderOption]


class ChatRequest(BaseModel):
    """聊天请求"""
    session_id: str = Field(..., description="会话 ID")
    message: str = Field(..., min_length=1, description="用户消息")

    visitor_id: Optional[str] = Field(None, min_length=1, description="browser visitor id")


class ConversationListItem(BaseModel):
    """A conversation visible to one browser visitor."""

    model_config = ConfigDict(extra="forbid")

    conversation_id: int
    session_id: str
    preview: str
    updated_at: datetime
    has_summary: bool


class ConversationListResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    items: list[ConversationListItem]


class ConversationMessage(BaseModel):
    """A persisted user or assistant message for conversation reload."""

    model_config = ConfigDict(extra="forbid")

    id: int
    role: Literal["user", "assistant"]
    content: str
    created_at: datetime
    feedback_eligible: bool = False


class ConversationMessagesResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    conversation_id: int
    session_id: str
    messages: list[ConversationMessage]


class FeedbackRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message_id: int = Field(gt=0)
    rating: Literal["down"]
    visitor_id: str = Field(min_length=1, max_length=100)


class FeedbackResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["accepted"]


class CreateTicketActionRequest(BaseModel):
    """Explicit, user-confirmed ticket creation action."""

    session_id: str = Field(..., min_length=1, description="会话 ID")
    description: str = Field(..., min_length=1, description="工单描述")
    ticket_type: Literal["complaint", "refund", "technical", "other"] = Field(
        ..., description="工单类型"
    )


class CreateTicketActionResponse(BaseModel):
    """Public result for an explicit ticket action."""

    status: Literal["created"]
    ticket_no: str


class TicketResumeRequest(BaseModel):
    """Resume a pending ticket confirmation interrupt."""

    model_config = ConfigDict(extra="forbid")

    session_id: str
    tool_call_id: str
    decision: Literal["confirm", "cancel"]

    _validate_session_id = field_validator("session_id")(_require_nonblank)
    _validate_tool_call_id = field_validator("tool_call_id")(_require_nonblank)


class ChatStreamChunk(BaseModel):
    """流式响应片段"""
    content: str = Field(..., description="内容片段")
    done: bool = Field(..., description="是否结束")


class ExtractionRequest(BaseModel):
    """结构化提取请求"""
    text: str = Field(..., min_length=1, description="待提取文本")


class AfterSalesInfo(BaseModel):
    """售后信息提取结果"""

    order_number: Optional[str] = Field(
        None,
        description="订单号"
    )

    product_info: Optional[str] = Field(
        None,
        description="商品信息"
    )

    issue_type: Literal[
        "退款申请",
        "换货申请",
        "维修申请",
        "物流查询",
        "产品咨询",
        "质量投诉",
        "服务投诉",
        "其他"
    ] = Field(
        ...,
        description="诉求类型"
    )

    issue_description: str = Field(
        ...,
        min_length=1,
        description="问题描述"
    )

    expected_solution: Optional[str] = Field(
        None,
        description="期望解决方案"
    )

    urgency_level: Literal["高", "中", "低"] = Field(
        ...,
        description="紧急程度"
    )

    sentiment: Literal["负面", "中性", "正面"] = Field(
        ...,
        description="情绪"
    )

    contact_info: Optional[str] = Field(
        None,
        description="联系方式"
    )


class ChunkExcerpt(BaseModel):
    """Public authoritative knowledge excerpt."""

    id: int
    section_path: str | None
    content_type: str | None
    question: str
    answer: str


class KnowledgeChunkDetail(BaseModel):
    """A cited chunk together with its immediate document neighbors."""

    current: ChunkExcerpt
    previous: ChunkExcerpt | None
    next: ChunkExcerpt | None
