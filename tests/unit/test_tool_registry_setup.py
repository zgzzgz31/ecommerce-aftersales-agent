"""
工具注册设置的单元测试

测试 setup_tools() 函数确保所有工具都正确注册。
"""
import pytest
from app.tools.registry import tool_registry
from app.tools.setup import setup_tools
from app.tools.implementations.query_logistics import query_logistics


class TestToolRegistrySetup:
    """setup_tools() 函数的单元测试"""

    def setup_method(self):
        """每个测试方法前清空注册中心"""
        tool_registry.clear()

    def teardown_method(self):
        """每个测试方法后清空注册中心"""
        tool_registry.clear()

    def test_setup_tools_registers_all_five_tools(self):
        """测试 setup_tools() 注册所有5个工具"""
        setup_tools()

        # 验证5个工具都已注册
        tools = tool_registry.get_all_tools()
        assert len(tools) == 5

    def test_setup_tools_tool_names(self):
        """测试所有工具名称都正确注册"""
        setup_tools()

        # 获取所有工具名称
        tool_names = [tool.name for tool in tool_registry.get_all_tools()]

        # 验证所有工具都已注册
        assert "query_order" in tool_names
        assert "query_product" in tool_names
        assert "query_faq" in tool_names
        assert "create_ticket" in tool_names

    def test_setup_tools_get_tool_by_name(self):
        """测试可以通过名称获取注册的工具"""
        setup_tools()

        # 验证可以通过名称获取每个工具
        assert tool_registry.get_tool_by_name("query_order") is not None
        assert tool_registry.get_tool_by_name("query_product") is not None
        assert tool_registry.get_tool_by_name("query_faq") is not None
        assert tool_registry.get_tool_by_name("create_ticket") is not None

    def test_setup_tools_idempotent(self):
        """测试 setup_tools() 是幂等的（多次调用结果相同）"""
        setup_tools()
        first_call_count = len(tool_registry.get_all_tools())

        # 再次调用 setup_tools()
        setup_tools()
        second_call_count = len(tool_registry.get_all_tools())

        # 验证工具数量仍然是5（幂等性）
        # 注意：由于 langchain_core.tools 的 @tool 装饰器会创建新的工具对象，
        # 注册时会覆盖之前的同名工具，所以总数仍然是5
        assert first_call_count == 5
        assert second_call_count == 5

    def test_setup_tools_replaces_old_builtin_snapshot(self):
        """setup_tools() removes retired builtin tools before registering five tools."""
        tool_registry.register(query_logistics)
        assert tool_registry.get_spec("query_logistics") is not None

        setup_tools()

        assert {spec.name for spec in tool_registry.snapshot()} == {
            "query_order",
            "query_product",
            "query_faq",
            "create_ticket",
            "submit_return_application",
        }

    def test_setup_tools_tool_order_independence(self):
        """测试注册工具的顺序不影响结果"""
        setup_tools()

        tool_names_set = {tool.name for tool in tool_registry.get_all_tools()}

        # 预期的工具名称集合
        expected_names = {
            "query_order",
            "query_product",
            "query_faq",
            "create_ticket",
            "submit_return_application",
        }

        # 验证两个集合相等
        assert tool_names_set == expected_names
