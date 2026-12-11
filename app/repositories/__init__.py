"""Repository 数据访问层

提供数据库操作的抽象层，封装 ORM 查询逻辑。
每个 Repository 对应一个数据库表。
"""
from app.repositories.conversation_repo import ConversationRepository
from app.repositories.message_repo import MessageRepository
from app.repositories.faq_repo import FaqRepository
from app.repositories.ticket_repo import TicketRepository
from app.repositories.knowledge_job_repo import KnowledgeJobRepository
from app.repositories.knowledge_repo import KnowledgeRepository
from app.repositories.dialogue_mining_repo import DialogueMiningRepository
from app.repositories.conversation_summary_repo import ConversationSummaryRepository

__all__ = [
    "ConversationRepository",
    "MessageRepository",
    "FaqRepository",
    "TicketRepository",
    "KnowledgeJobRepository",
    "KnowledgeRepository",
    "DialogueMiningRepository",
    "ConversationSummaryRepository",
]
