"""手动验收测试脚本"""
import json
import requests
import time
import sys
import io

# 设置输出编码
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

API_BASE = "http://localhost:8000"

def test_acceptance_1():
    """验收1: 查询订单+物流"""
    print("\n" + "="*60)
    print("验收 1: 查询订单+物流（工具调用链）")
    print("="*60)

    url = f"{API_BASE}/api/chat/stream"
    params = {
        "session_id": "acceptance_001",
        "message": "订单ORD001的物流到哪了"
    }

    print(f"\n发送请求: {params['message']}")
    print("\n收到事件:")

    tools_called = []
    response_text = ""

    response = requests.get(url, params=params, stream=True, timeout=60)

    for line in response.iter_lines():
        if line:
            line_str = line.decode('utf-8')
            if line_str.startswith('data: '):
                data_str = line_str[6:]
                try:
                    data = json.loads(data_str)
                    event_type = data.get('type')

                    if event_type == 'tool_call':
                        tool_name = data.get('tool')
                        tools_called.append(tool_name)
                        print(f"  - 工具调用: {tool_name} {data.get('args', {})}")

                    elif event_type == 'tool_result':
                        print(f"  - 工具结果: {data.get('result', '')[:50]}...")

                    elif event_type == 'chunk':
                        response_text += data.get('content', '')

                    elif event_type == 'done':
                        print(f"\n最终回答:\n{response_text}\n")
                        break

                except json.JSONDecodeError:
                    pass

    # 验证
    print("验证结果:")
    if 'query_order' in tools_called:
        print("  ✅ 订单查询工具已调用")
    else:
        print("  ❌ 订单查询工具未调用")

    if 'query_logistics' in tools_called:
        print("  ✅ 物流查询工具已调用")
    else:
        print("  ❌ 物流查询工具未调用")

    if len(response_text) > 0:
        print("  ✅ 收到AI回答")
    else:
        print("  ❌ 未收到AI回答")

    return len(tools_called) >= 1 and len(response_text) > 0


def test_acceptance_2():
    """验收2: 查询FAQ"""
    print("\n" + "="*60)
    print("验收 2: 查询FAQ（知识库检索）")
    print("="*60)

    url = f"{API_BASE}/api/chat/stream"
    params = {
        "session_id": "acceptance_002",
        "message": "退货政策是什么"
    }

    print(f"\n发送请求: {params['message']}")
    print("\n收到事件:")

    tools_called = []
    response_text = ""

    response = requests.get(url, params=params, stream=True, timeout=60)

    for line in response.iter_lines():
        if line:
            line_str = line.decode('utf-8')
            if line_str.startswith('data: '):
                data_str = line_str[6:]
                try:
                    data = json.loads(data_str)
                    event_type = data.get('type')

                    if event_type == 'tool_call':
                        tool_name = data.get('tool')
                        tools_called.append(tool_name)
                        print(f"  - 工具调用: {tool_name}")

                    elif event_type == 'chunk':
                        response_text += data.get('content', '')

                    elif event_type == 'done':
                        print(f"\n最终回答:\n{response_text}\n")
                        break

                except json.JSONDecodeError:
                    pass

    # 验证
    print("验证结果:")
    if 'query_faq' in tools_called:
        print("  ✅ FAQ查询工具已调用")
    else:
        print("  ❌ FAQ查询工具未调用")

    if len(response_text) > 0:
        print("  ✅ 收到AI回答")
    else:
        print("  ❌ 未收到AI回答")

    return 'query_faq' in tools_called and len(response_text) > 0


if __name__ == "__main__":
    print("\n" + "🚀 开始验收测试".center(60, "="))

    results = []

    # 验收 1
    try:
        result = test_acceptance_1()
        results.append(("验收1: 查询订单+物流", result))
    except Exception as e:
        print(f"\n❌ 验收1失败: {e}")
        results.append(("验收1: 查询订单+物流", False))

    time.sleep(2)

    # 验收 2
    try:
        result = test_acceptance_2()
        results.append(("验收2: 查询FAQ", result))
    except Exception as e:
        print(f"\n❌ 验收2失败: {e}")
        results.append(("验收2: 查询FAQ", False))

    # 总结
    print("\n" + "="*60)
    print("验收测试总结")
    print("="*60)
    for name, result in results:
        status = "✅ 通过" if result else "❌ 失败"
        print(f"{name}: {status}")

    passed = sum(1 for _, r in results if r)
    total = len(results)
    print(f"\n总计: {passed}/{total} 通过")

    if passed == total:
        print("\n🎉 所有验收测试通过！")
    else:
        print(f"\n⚠️  {total - passed} 个测试失败，需要检查")
