"""历史消息管理"""
from typing import Dict
from langchain_community.chat_message_histories import ChatMessageHistory


class MessageHistoryManager:
    """管理多个会话的历史消息"""

    def __init__(self):
        self.store: Dict[str, ChatMessageHistory] = {}

    def get_session_history(self, session_id: str) -> ChatMessageHistory:
        """
        获取指定会话的历史消息

        供 RunnableWithMessageHistory 调用
        """
        if session_id not in self.store:
            self.store[session_id] = ChatMessageHistory()
        return self.store[session_id]
