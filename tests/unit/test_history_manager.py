"""测试历史消息管理器"""
import pytest
from app.services.history_manager import MessageHistoryManager
from langchain_core.messages import HumanMessage, AIMessage


def test_get_new_session():
    """测试获取新会话历史"""
    manager = MessageHistoryManager()
    history = manager.get_session_history("test_001")
    assert len(history.messages) == 0


def test_session_persistence():
    """测试会话持久化"""
    manager = MessageHistoryManager()
    history1 = manager.get_session_history("test_002")
    history1.add_message(HumanMessage(content="你好"))

    # 再次获取同一会话，应该能看到之前的消息
    history2 = manager.get_session_history("test_002")
    assert len(history2.messages) == 1
    assert history2.messages[0].content == "你好"


def test_different_sessions():
    """测试不同会话隔离"""
    manager = MessageHistoryManager()
    history1 = manager.get_session_history("test_003")
    history1.add_message(HumanMessage(content="消息A"))

    history2 = manager.get_session_history("test_004")
    assert len(history2.messages) == 0
