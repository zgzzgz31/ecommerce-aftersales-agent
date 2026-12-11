"""FAQ 数据访问层"""
from sqlalchemy import select, or_
from sqlalchemy.ext.asyncio import AsyncSession
from app.models.db_models import Faq


class FaqRepository:
    """FAQ Repository

    负责 FAQ 表的数据访问操作
    """

    def __init__(self, session: AsyncSession):
        """初始化 Repository

        Args:
            session: SQLAlchemy 异步会话对象
        """
        self.session = session

    async def search(self, keywords: str, limit: int = 3) -> list[Faq]:
        """搜索 FAQ

        使用 LIKE 模糊匹配 keywords 字段和 question 字段

        Args:
            keywords: 搜索关键词
            limit: 返回结果数量限制，默认 3 条

        Returns:
            list[Faq]: FAQ 对象列表
        """
        search_pattern = f"%{keywords}%"
        stmt = (
            select(Faq)
            .where(
                or_(
                    Faq.keywords.like(search_pattern),
                    Faq.question.like(search_pattern)
                )
            )
            .limit(limit)
        )
        result = await self.session.execute(stmt)
        return list(result.scalars().all())
