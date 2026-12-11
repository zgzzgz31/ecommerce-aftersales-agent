"""
测试 ChatService 系统 Prompt 是否正确发送
"""
import pytest
from app.services.chat_service import ChatService
from langchain_core.messages import SystemMessage, HumanMessage


class TestChatServiceSystemPrompt:
    """测试系统 Prompt 功能"""

    def test_system_prompt_in_chat_prompt(self):
        """测试 ChatPromptTemplate 是否包含系统 Prompt"""
        from app.prompts.chat_prompt import get_chat_prompt

        # 获取 Prompt 模板
        prompt = get_chat_prompt()

        # 验证模板消息结构
        messages = prompt.messages
        assert len(messages) == 3, "Prompt 应该包含 system, history, human 三部分"

        # 验证第一条是系统消息
        first_message = messages[0]
        assert hasattr(first_message, 'prompt'), "第一条应该是系统消息模板"

        # 获取系统消息内容
        system_content = first_message.prompt.template

        # 验证关键内容
        assert "客服助手" in system_content, "系统 Prompt 应该包含角色定义"
        assert "工具" in system_content or "处理流程" in system_content, "系统 Prompt 应该包含工作说明"

        print("[OK] ChatPromptTemplate system prompt verified")
        print(f"  - Messages count: {len(messages)}")
        print(f"  - System content length: {len(system_content)} chars")


    def test_system_message_construction(self):
        """测试 SystemMessage 是否正确构造"""
        from app.prompts.chat_prompt import get_chat_prompt

        # 获取 Prompt 模板
        prompt = get_chat_prompt()

        # 提取系统消息内容
        system_template = prompt.messages[0].prompt.template

        # 手动构造 SystemMessage
        system_msg = SystemMessage(content=system_template)

        # 验证
        assert isinstance(system_msg, SystemMessage), "应该是 SystemMessage 类型"
        assert len(system_msg.content) > 0, "内容不应为空"
        assert "客服助手" in system_msg.content, "应该包含角色定义"

        print("[OK] SystemMessage construction verified")
        print(f"  - Type: {type(system_msg).__name__}")
        print(f"  - Content preview: {system_msg.content[:60]}...")

    def test_single_system_message_source_contains_generation_guards(self):
        from app.prompts.chat_prompt import get_chat_prompt, get_system_message

        system_content = get_system_message()
        assert get_chat_prompt().messages[0].prompt.template == system_content
        assert "不得承诺具体到账日期" in system_content
        assert "不得保证退款审批通过" in system_content
        assert "不得编造赔偿、优惠券或额外权益" in system_content
        assert "不得编造订单状态、库存、价格或物流节点" in system_content
        assert "[n]" in system_content
        assert "政策事实只能来自对应的知识证据" in system_content
        assert "证据不足时必须拒答或建议转人工" in system_content

