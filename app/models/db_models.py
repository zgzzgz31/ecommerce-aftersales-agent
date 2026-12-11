"""数据库 ORM 模型定义"""
from datetime import datetime
from typing import Optional
from sqlalchemy import (
    BigInteger,
    Boolean,
    DateTime,
    Integer,
    String,
    Text,
    Enum,
    TIMESTAMP,
    ForeignKey,
    JSON,
    Index,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.mysql import BIGINT as MYSQL_BIGINT
from sqlalchemy.dialects.mysql import INTEGER as MYSQL_INTEGER
from sqlalchemy.dialects.mysql import SMALLINT as MYSQL_SMALLINT
from sqlalchemy.orm import Mapped, mapped_column, relationship
from app.database import Base


KnowledgeId = (
    BigInteger()
    .with_variant(Integer, "sqlite")
    .with_variant(MYSQL_BIGINT(unsigned=True), "mysql")
)

UnsignedInteger = Integer().with_variant(MYSQL_INTEGER(unsigned=True), "mysql")


class Conversation(Base):
    """会话表模型"""
    __tablename__ = "conversations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String(100), unique=True, nullable=False)
    user_id: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    status: Mapped[str] = mapped_column(
        Enum('active', 'closed', 'transferred', name='conversation_status'),
        default='active',
        nullable=False
    )
    summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    summary_upto_msg_id: Mapped[Optional[int]] = mapped_column(KnowledgeId, nullable=True)
    layer1_from_msg_id: Mapped[Optional[int]] = mapped_column(KnowledgeId, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMP,
        default=datetime.utcnow,
        nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        TIMESTAMP,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
        nullable=False
    )

    # 关系
    messages: Mapped[list["Message"]] = relationship(
        "Message",
        back_populates="conversation",
        cascade="all, delete-orphan"
    )
    summaries: Mapped[list["ConversationSummary"]] = relationship(
        "ConversationSummary",
        back_populates="conversation",
        cascade="all, delete-orphan",
        order_by="ConversationSummary.seq",
    )
    tickets: Mapped[list["Ticket"]] = relationship(
        "Ticket",
        back_populates="conversation"
    )

    # 索引
    __table_args__ = (
        Index('idx_conversation_session_id', 'session_id'),
        Index('idx_conversation_status', 'status'),
        Index('idx_conversation_user_updated', 'user_id', 'updated_at'),
    )

    def __repr__(self) -> str:
        return f"<Conversation(id={self.id}, session_id={self.session_id}, status={self.status})>"


class Message(Base):
    """消息表模型"""
    __tablename__ = "messages"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    conversation_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey('conversations.id', ondelete='CASCADE'),
        nullable=False
    )
    role: Mapped[str] = mapped_column(
        Enum('user', 'assistant', 'tool', name='message_role'),
        nullable=False
    )
    content: Mapped[str] = mapped_column(Text, nullable=False)
    tool_call_id: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    tool_name: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    tool_args: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    source_user_message_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    retrieved_chunks: Mapped[Optional[list[dict]]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMP,
        default=datetime.utcnow,
        nullable=False
    )

    # 关系
    conversation: Mapped["Conversation"] = relationship(
        "Conversation",
        back_populates="messages"
    )

    # 索引
    __table_args__ = (
        Index('idx_message_conversation_id', 'conversation_id'),
        Index('idx_message_tool_call_id', 'tool_call_id'),
    )

    def __repr__(self) -> str:
        return f"<Message(id={self.id}, conversation_id={self.conversation_id}, role={self.role})>"


class ConversationSummary(Base):
    """Append-only summary segments for a conversation."""

    __tablename__ = "conversation_summaries"

    id: Mapped[int] = mapped_column(KnowledgeId, primary_key=True, autoincrement=True)
    conversation_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("conversations.id", ondelete="CASCADE"), nullable=False
    )
    seq: Mapped[int] = mapped_column(Integer, nullable=False)
    from_msg_id: Mapped[int] = mapped_column(KnowledgeId, nullable=False)
    upto_msg_id: Mapped[int] = mapped_column(KnowledgeId, nullable=False)
    content: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(TIMESTAMP, default=datetime.utcnow, nullable=False)

    conversation: Mapped["Conversation"] = relationship(
        "Conversation", back_populates="summaries"
    )

    __table_args__ = (
        UniqueConstraint("conversation_id", "seq", name="uk_conv_seq"),
        Index("idx_conv_upto", "conversation_id", "upto_msg_id"),
    )


class Faq(Base):
    """FAQ 表模型"""
    __tablename__ = "faq"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    question: Mapped[str] = mapped_column(String(500), nullable=False)
    answer: Mapped[str] = mapped_column(Text, nullable=False)
    category: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    keywords: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMP,
        default=datetime.utcnow,
        nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        TIMESTAMP,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
        nullable=False
    )

    # 索引
    __table_args__ = (
        Index('idx_faq_keywords', 'keywords'),
        Index('idx_faq_category', 'category'),
    )

    def __repr__(self) -> str:
        return f"<Faq(id={self.id}, question={self.question[:30]}...)>"


class Ticket(Base):
    """工单表模型"""
    __tablename__ = "tickets"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    ticket_no: Mapped[str] = mapped_column(String(50), unique=True, nullable=False)
    conversation_id: Mapped[Optional[int]] = mapped_column(
        Integer,
        ForeignKey('conversations.id', ondelete='SET NULL'),
        nullable=True
    )
    description: Mapped[str] = mapped_column(Text, nullable=False)
    ticket_type: Mapped[str] = mapped_column(
        Enum('refund', 'complaint', 'technical', 'other', name='ticket_type'),
        nullable=False
    )
    status: Mapped[str] = mapped_column(
        Enum('pending', 'processing', 'resolved', 'closed', name='ticket_status'),
        default='pending',
        nullable=False
    )
    created_at: Mapped[datetime] = mapped_column(
        TIMESTAMP,
        default=datetime.utcnow,
        nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        TIMESTAMP,
        default=datetime.utcnow,
        onupdate=datetime.utcnow,
        nullable=False
    )

    # 关系
    conversation: Mapped[Optional["Conversation"]] = relationship(
        "Conversation",
        back_populates="tickets"
    )

    # 索引
    __table_args__ = (
        Index('idx_ticket_ticket_no', 'ticket_no'),
        Index('idx_ticket_status', 'status'),
    )

    def __repr__(self) -> str:
        return f"<Ticket(id={self.id}, ticket_no={self.ticket_no}, status={self.status})>"


class ReturnApplication(Base):
    """Confirmed local return applications; submitted never means completed."""
    __tablename__ = 'return_applications'
    id: Mapped[int] = mapped_column(KnowledgeId, primary_key=True, autoincrement=True)
    application_no: Mapped[str] = mapped_column(String(40), unique=True, nullable=False)
    conversation_id: Mapped[int] = mapped_column(Integer, ForeignKey('conversations.id', ondelete='CASCADE'), nullable=False)
    visitor_id: Mapped[str] = mapped_column(String(100), nullable=False)
    source_message_id: Mapped[int] = mapped_column(Integer, nullable=False)
    order_id: Mapped[str] = mapped_column(String(64), nullable=False)
    product: Mapped[str] = mapped_column(String(255), nullable=False)
    amount: Mapped[str] = mapped_column(String(32), nullable=False)
    reason: Mapped[str] = mapped_column(String(32), nullable=False)
    conditions: Mapped[dict] = mapped_column(JSON, nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default='submitted')
    receipt_message_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)
    __table_args__ = (UniqueConstraint('visitor_id','order_id',name='uk_return_visitor_order'),
                     Index('idx_return_conversation','conversation_id'))


class KnowledgeChunk(Base):
    __tablename__ = "knowledge_chunks"

    id: Mapped[int] = mapped_column(KnowledgeId, primary_key=True, autoincrement=True)
    category: Mapped[str] = mapped_column(String(255), nullable=False)
    questions: Mapped[str] = mapped_column(Text, nullable=False)
    answer: Mapped[str] = mapped_column(Text, nullable=False)
    section_path: Mapped[Optional[str]] = mapped_column(String(512))
    content_type: Mapped[Optional[str]] = mapped_column(String(32))
    is_key_clause: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    prev_chunk_id: Mapped[Optional[int]] = mapped_column(
        KnowledgeId, ForeignKey("knowledge_chunks.id", ondelete="SET NULL")
    )
    next_chunk_id: Mapped[Optional[int]] = mapped_column(
        KnowledgeId, ForeignKey("knowledge_chunks.id", ondelete="SET NULL")
    )
    vector_id: Mapped[Optional[str]] = mapped_column(String(64))
    vectorize_status: Mapped[str] = mapped_column(
        Enum("pending", "done", name="vectorize_status"), nullable=False, default="pending"
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False
    )


class QaExtractionStaging(Base):
    __tablename__ = "qa_extraction_staging"

    id: Mapped[int] = mapped_column(KnowledgeId, primary_key=True, autoincrement=True)
    batch_no: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    source_ref: Mapped[Optional[str]] = mapped_column(String(255))
    category: Mapped[str] = mapped_column(String(255), nullable=False)
    question: Mapped[str] = mapped_column(Text, nullable=False)
    answer: Mapped[str] = mapped_column(Text, nullable=False)
    status: Mapped[str] = mapped_column(
        Enum("extracted", "kept", "discarded", name="qa_staging_status"),
        nullable=False,
        default="extracted",
    )
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)


class KnowledgeJobCheckpoint(Base):
    __tablename__ = "knowledge_job_checkpoints"

    task_name: Mapped[str] = mapped_column(String(64), primary_key=True)
    source_ref: Mapped[str] = mapped_column(String(255), primary_key=True)
    cursor_value: Mapped[Optional[int]] = mapped_column(KnowledgeId)
    source_version: Mapped[Optional[str]] = mapped_column(String(64))
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False
    )


class LowConfidenceQuestion(Base):
    __tablename__ = "low_confidence_questions"

    id: Mapped[int] = mapped_column(KnowledgeId, primary_key=True, autoincrement=True)
    conversation_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("conversations.id"), nullable=True
    )
    raw_question: Mapped[str] = mapped_column(Text, nullable=False)
    source: Mapped[str] = mapped_column(
        Enum(
            "retrieval_low_conf",
            "self_check",
            "user_feedback",
            name="low_confidence_source",
            validate_strings=True,
        ),
        nullable=False,
    )
    reason: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, nullable=False
    )
    retrieved_chunks: Mapped[Optional[list[dict]]] = mapped_column(JSON, nullable=True)
    matched_review_id: Mapped[Optional[int]] = mapped_column(
        KnowledgeId, ForeignKey("review_queue.id", ondelete="SET NULL"), nullable=True
    )
    source_message_id: Mapped[Optional[int]] = mapped_column(KnowledgeId, nullable=True)
    processing_status: Mapped[str] = mapped_column(
        Enum("pending", "processing", "failed", "done", name="lcq_processing_status"),
        nullable=False, default="pending", server_default=text("'pending'"),
    )
    processing_attempts: Mapped[int] = mapped_column(
        Integer().with_variant(MYSQL_SMALLINT(unsigned=True), "mysql"), nullable=False, default=0,
        server_default=text("0"),
    )
    next_attempt_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    processing_lease_until: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    processing_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    __table_args__ = (
        Index("idx_lcq_source", "source"),
        Index("idx_lcq_created_at", "created_at"),
        Index("idx_lcq_matched_review", "matched_review_id"),
        Index("idx_lcq_processing_available", "processing_status", "next_attempt_at", "processing_lease_until"),
        UniqueConstraint("source", "source_message_id", name="uk_lcq_source_message"),
    )


class TopicClassification(Base):
    __tablename__ = "topic_classifications"

    id: Mapped[int] = mapped_column(KnowledgeId, primary_key=True, autoincrement=True)
    question_id: Mapped[int] = mapped_column(
        KnowledgeId, ForeignKey("low_confidence_questions.id", name="fk_topic_question"),
        nullable=False,
    )
    labels: Mapped[list[str]] = mapped_column(JSON, nullable=False)
    classified_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, server_default=text("CURRENT_TIMESTAMP"), nullable=False
    )

    __table_args__ = (UniqueConstraint("question_id", name="uk_question_id"),)


class ReviewQueue(Base):
    __tablename__ = "review_queue"

    id: Mapped[int] = mapped_column(KnowledgeId, primary_key=True, autoincrement=True)
    normalized_question: Mapped[str] = mapped_column(String(512), nullable=False)
    ai_suggested_answer: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    occurrence_count: Mapped[int] = mapped_column(
        Integer().with_variant(MYSQL_INTEGER(unsigned=True), "mysql"), nullable=False, default=1,
        server_default=text("1"),
    )
    review_status: Mapped[str] = mapped_column(
        Enum("待审", "通过", "驳回", name="review_status"), nullable=False, default="待审",
        server_default=text("'待审'"),
    )
    approved_answer: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, server_default=text("CURRENT_TIMESTAMP"), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow,
        server_default=text("CURRENT_TIMESTAMP"), nullable=False,
    )
    approved_category: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    publish_status: Mapped[str] = mapped_column(
        Enum("not_requested", "pending", "failed", "done", name="review_publish_status"),
        nullable=False, default="not_requested", server_default=text("'not_requested'"),
    )
    published_chunk_id: Mapped[Optional[int]] = mapped_column(
        KnowledgeId, ForeignKey("knowledge_chunks.id", ondelete="SET NULL"), nullable=True, unique=True
    )
    publish_error: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    __table_args__ = (Index("idx_review_status", "review_status"),)


class EvalRun(Base):
    __tablename__ = "eval_runs"

    id: Mapped[int] = mapped_column(KnowledgeId, primary_key=True, autoincrement=True)
    triggered_by: Mapped[str] = mapped_column(
        Enum("定时", "手动", name="eval_triggered_by"), nullable=False, default="定时",
        server_default=text("'定时'"),
    )
    dataset_size: Mapped[int] = mapped_column(
        Integer().with_variant(MYSQL_INTEGER(unsigned=True), "mysql"), nullable=False
    )
    metrics: Mapped[dict] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, server_default=text("CURRENT_TIMESTAMP"), nullable=False
    )

    __table_args__ = (Index("idx_eval_created_at", "created_at"),)


class BackgroundJob(Base):
    __tablename__ = "background_jobs"

    id: Mapped[int] = mapped_column(KnowledgeId, primary_key=True, autoincrement=True)
    job_type: Mapped[str] = mapped_column(String(64), nullable=False)
    payload: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    trigger_source: Mapped[str] = mapped_column(String(24), nullable=False)
    status: Mapped[str] = mapped_column(
        Enum("queued", "running", "succeeded", "failed", name="background_job_status"),
        nullable=False, default="queued", server_default=text("'queued'"),
    )
    attempts: Mapped[int] = mapped_column(
        Integer().with_variant(MYSQL_INTEGER(unsigned=True), "mysql"), nullable=False, default=0,
        server_default=text("0"),
    )
    available_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    lease_owner: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    lease_until: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    idempotency_key: Mapped[Optional[str]] = mapped_column(String(255), nullable=True, unique=True)
    error_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, server_default=text("CURRENT_TIMESTAMP"), nullable=False
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, onupdate=datetime.utcnow,
        server_default=text("CURRENT_TIMESTAMP"), nullable=False,
    )
    started_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)

    __table_args__ = (
        Index("idx_job_claim", "status", "available_at", "lease_until"),
        Index("idx_job_created_at", "created_at"),
    )


class FaithCase(Base):
    __tablename__ = "faith_cases"

    id: Mapped[int] = mapped_column(KnowledgeId, primary_key=True, autoincrement=True)
    eval_id: Mapped[str] = mapped_column(String(16), nullable=False)
    bucket: Mapped[str] = mapped_column(String(24), nullable=False)
    query: Mapped[str] = mapped_column(String(512), nullable=False)
    strategy: Mapped[str] = mapped_column(
        String(24), nullable=False, default="hybrid_rerank"
    )
    answer: Mapped[str] = mapped_column(Text, nullable=False)
    reason: Mapped[str] = mapped_column(Text, nullable=False)
    citations: Mapped[Optional[list[dict]]] = mapped_column(JSON, nullable=True)
    judge_model: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    status: Mapped[str] = mapped_column(
        Enum(
            "未解决",
            "已解决",
            "无需解决",
            name="faith_case_status",
            validate_strings=True,
        ),
        nullable=False,
        default="未解决",
    )
    seen_count: Mapped[int] = mapped_column(
        UnsignedInteger, nullable=False, default=1
    )
    first_seen_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, nullable=False
    )
    last_seen_at: Mapped[datetime] = mapped_column(
        DateTime, default=datetime.utcnow, nullable=False
    )
    resolution: Mapped[Optional[str]] = mapped_column(String(300), nullable=True)
    resolved_at: Mapped[Optional[datetime]] = mapped_column(DateTime, nullable=True)

    __table_args__ = (
        UniqueConstraint("eval_id", name="uk_eval_id"),
        Index("idx_status", "status"),
        Index("idx_last_seen_at", "last_seen_at"),
    )


class ToolAuditLog(Base):
    """Best-effort execution ledger for built-in and MCP tools."""

    __tablename__ = "tool_audit_logs"

    id: Mapped[int] = mapped_column(KnowledgeId, primary_key=True, autoincrement=True)
    conversation_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    tool_call_id: Mapped[str] = mapped_column(String(100), nullable=False)
    tool_name: Mapped[str] = mapped_column(String(100), nullable=False)
    tool_source: Mapped[str] = mapped_column(
        Enum("builtin", "mcp", name="tool_source"), nullable=False
    )
    mcp_server: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    arguments: Mapped[Optional[dict]] = mapped_column(JSON, nullable=True)
    result_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    status: Mapped[str] = mapped_column(
        Enum(
            "成功", "失败", "超时", "校验拦下", "权限拒绝",
            name="tool_audit_status",
            validate_strings=True,
        ), nullable=False,
    )
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    retry_count: Mapped[int] = mapped_column(UnsignedInteger, nullable=False, default=0)
    duration_ms: Mapped[int] = mapped_column(UnsignedInteger, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, nullable=False)

    __table_args__ = (
        Index("idx_tool_audit_conversation_id", "conversation_id"),
        Index("idx_tool_audit_tool_call_id", "tool_call_id"),
        Index("idx_tool_audit_created_at", "created_at"),
    )
