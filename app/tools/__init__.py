"""
工具系统基础模块

提供：
- ToolRegistry: 工具注册中心，集中管理所有工具实例
- tool_registry: 全局工具注册中心实例
- setup_tools: 工具初始化函数，注册所有工具
"""

from app.tools.registry import ToolRegistry, tool_registry
from app.tools.setup import setup_tools
from app.tools.spec import ToolSpec
from app.tools.policy import local_access_for

__all__ = [
    'ToolRegistry',
    'tool_registry',
    'setup_tools',
    'ToolSpec',
    'local_access_for',
]
