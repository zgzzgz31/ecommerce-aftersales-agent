"""FAQ查询工具"""
from typing import Annotated
from langchain_core.tools import tool, InjectedToolArg
from sqlalchemy.ext.asyncio import AsyncSession
from app.config import settings
from app.knowledge.query_understanding import QueryUnderstandingService
from app.knowledge.retrieval import RetrievalService
from app.knowledge.runtime_client import KnowledgeRuntimeClient


@tool
async def query_faq(
    keywords: str,
    db: Annotated[AsyncSession, InjectedToolArg]
) -> str:
    """
    检索知识库中的政策、手册、常见问题和型号规格。
    用户询问具体型号的功率、接口、重量、颜色时也必须使用本工具。

    Args:
        keywords: 用户问题或搜索关键词，例如：退货、物流、MEW-X100 功率

    Returns:
        带引用的知识检索结果
    """
    async with KnowledgeRuntimeClient(
        settings.knowledge_runtime_url,
        settings.knowledge_runtime_timeout_seconds,
    ) as runtime:
        result = await RetrievalService(
            session=db,
            runtime=runtime,
            understanding=QueryUnderstandingService(),
            dense_top_k=settings.knowledge_dense_top_k,
            bm25_top_k=settings.knowledge_bm25_top_k,
            top_k=settings.knowledge_rerank_top_k,
            min_score=settings.knowledge_rerank_min_score,
        ).query(keywords)
        return result.model_dump_json()
