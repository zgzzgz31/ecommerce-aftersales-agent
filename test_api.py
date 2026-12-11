#!/usr/bin/env python
"""测试 API 接口"""
import asyncio
import httpx

async def test_simple_message():
    """测试简单消息"""
    print("=== 测试简单消息 ===")
    async with httpx.AsyncClient() as client:
        response = await client.post(
            "http://localhost:8000/api/chat/stream",
            json={"session_id": "test_session", "message": "你好"},
            timeout=30.0
        )

        print(f"状态码: {response.status_code}")

        async for line in response.aiter_lines():
            if line.startswith("data: "):
                print(f"收到: {line}")

async def test_tool_call():
    """测试工具调用"""
    print("\n=== 测试工具调用 ===")
    async with httpx.AsyncClient() as client:
        response = await client.post(
            "http://localhost:8000/api/chat/stream",
            json={"session_id": "test_session_2", "message": "查询订单1001"},
            timeout=30.0
        )

        print(f"状态码: {response.status_code}")

        async for line in response.aiter_lines():
            if line.startswith("data: "):
                print(f"收到: {line}")

if __name__ == "__main__":
    asyncio.run(test_simple_message())
    asyncio.run(test_tool_call())
