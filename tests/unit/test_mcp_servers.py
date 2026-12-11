def test_logistics_server_declares_query_logistics():
    from mcp_servers.logistics_server import mcp

    names = {tool.name for tool in mcp._tool_manager.list_tools()}
    assert "query_logistics" in names


def test_logistics_status_matches_shared_order_fixture():
    import json

    from mcp_servers.logistics_server import query_logistics

    expected = {
        "ORD001": "运输中",
        "ORD002": "已签收",
        "ORD003": "待发货",
    }
    for order_id, status in expected.items():
        result = json.loads(query_logistics(order_id))
        assert result["status"] == status


def test_after_sales_server_declares_two_read_tools():
    from mcp_servers.after_sales_server import mcp

    names = {tool.name for tool in mcp._tool_manager.list_tools()}
    assert {"query_warranty", "query_return_progress"} <= names


def test_healthcheck_accepts_success_and_method_not_allowed():
    from urllib.error import HTTPError

    from mcp_servers.healthcheck import check_url

    assert check_url("http://mcp", opener=lambda _: object()) is True
    assert check_url(
        "http://mcp",
        opener=lambda _: (_ for _ in ()).throw(
            HTTPError("http://mcp", 405, "method", {}, None)
        ),
    ) is True
    assert check_url(
        "http://mcp",
        opener=lambda _: (_ for _ in ()).throw(
            HTTPError("http://mcp", 406, "not acceptable", {}, None)
        ),
    ) is True


def test_healthcheck_rejects_connection_and_other_http_errors():
    from urllib.error import HTTPError, URLError

    from mcp_servers.healthcheck import check_url

    assert check_url(
        "http://mcp",
        opener=lambda _: (_ for _ in ()).throw(URLError("refused")),
    ) is False
    assert check_url(
        "http://mcp",
        opener=lambda _: (_ for _ in ()).throw(
            HTTPError("http://mcp", 500, "error", {}, None)
        ),
    ) is False


def test_mcp_image_uses_minimal_dependency_file():
    from pathlib import Path

    dockerfile = Path("mcp_servers/Dockerfile").read_text()
    requirements = Path("mcp_servers/requirements.txt").read_text()
    assert "mcp_servers/requirements.txt" in dockerfile
    assert "COPY requirements.txt" not in dockerfile
    assert "mcp" in requirements.lower()
    assert "FlagEmbedding" not in requirements


def test_mcp_dependencies_require_mcpserver_sdk_major_version():
    from pathlib import Path

    root_requirement = next(
        line
        for line in Path("requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.startswith("mcp")
    )
    server_requirement = Path("mcp_servers/requirements.txt").read_text().strip()
    assert root_requirement == "mcp>=1.24.0,<2"
    assert server_requirement == root_requirement
