"""结构化信息提取服务"""
from langchain_openai import ChatOpenAI
from app.config import settings
from app.models import AfterSalesInfo
from app.prompts import get_extraction_prompt


class ExtractionService:
    """结构化信息提取服务"""

    def __init__(self):
        self.model = ChatOpenAI(
            model=settings.extraction_model,
            temperature=settings.extraction_temperature,
            base_url=settings.openai_api_base,
            api_key=settings.openai_api_key
        )
        self.prompt = get_extraction_prompt()

        # 构建提取链
        self.chain = (
            self.prompt
            | self.model.with_structured_output(
                AfterSalesInfo,
                method="json_mode"
            )
        )

    async def extract(self, text: str) -> AfterSalesInfo:
        """
        从用户文本中提取结构化售后信息

        Args:
            text: 用户售后描述

        Returns:
            AfterSalesInfo: 提取的结构化信息
        """
        result = await self.chain.ainvoke({"text": text})
        return result
