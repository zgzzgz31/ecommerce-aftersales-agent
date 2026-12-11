import json
import os
import subprocess
import tempfile
from pathlib import Path

import yaml


COMPOSE_FILE = Path(__file__).resolve().parents[2] / "docker-compose.yml"
ROOT = COMPOSE_FILE.parent

REQUIRED_CREDENTIALS = {
    "LANGFUSE_DB_USER": "test_db_user",
    "LANGFUSE_DB_PASSWORD": "test_db_password",
    "LANGFUSE_CLICKHOUSE_USER": "test_ch_user",
    "LANGFUSE_CLICKHOUSE_PASSWORD": "test_ch_password",
    "LANGFUSE_S3_ACCESS_KEY_ID": "test_s3_user",
    "LANGFUSE_S3_SECRET_ACCESS_KEY": "test_s3_password",
    "LANGFUSE_NEXTAUTH_SECRET": "test_nextauth_secret",
    "LANGFUSE_SALT": "test_langfuse_salt",
    "LANGFUSE_ENCRYPTION_KEY": "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef",
}


def _required(name: str) -> str:
    return f"${{{name}:?Set {name}}}"


def test_compose_includes_persistent_langfuse_stack_without_hardcoded_secrets():
    compose = yaml.safe_load(COMPOSE_FILE.read_text(encoding="utf-8"))
    services = compose["services"]

    expected_services = {
        "langfuse-web",
        "langfuse-worker",
        "langfuse-postgres",
        "langfuse-clickhouse",
        "langfuse-redis",
        "langfuse-minio",
    }
    assert expected_services <= services.keys()

    volumes = compose["volumes"]
    persistent_services = {
        "langfuse-postgres",
        "langfuse-clickhouse",
        "langfuse-redis",
        "langfuse-minio",
    }
    for service_name in persistent_services:
        service = services[service_name]
        assert service.get("volumes"), f"{service_name} must persist its data"
        assert any(
            isinstance(mount, str) and mount.split(":", 1)[0] in volumes
            for mount in service["volumes"]
        ), f"{service_name} must use a named volume"

    for service_name in ("langfuse-web", "langfuse-worker"):
        service = services[service_name]
        environment = service["environment"]
        for secret in ("NEXTAUTH_SECRET", "SALT", "ENCRYPTION_KEY"):
            assert environment[secret] == _required(f"LANGFUSE_{secret}")
        assert environment["DATABASE_URL"] == (
            "postgresql://${LANGFUSE_DB_USER:?Set LANGFUSE_DB_USER}:"
            "${LANGFUSE_DB_PASSWORD:?Set LANGFUSE_DB_PASSWORD}"
            "@langfuse-postgres:5432/${LANGFUSE_DB_NAME:-langfuse}"
        )
        assert environment["CLICKHOUSE_PASSWORD"] == _required("LANGFUSE_CLICKHOUSE_PASSWORD")
        assert environment["LANGFUSE_S3_EVENT_UPLOAD_ACCESS_KEY_ID"] == _required("LANGFUSE_S3_ACCESS_KEY_ID")
        assert environment["LANGFUSE_S3_EVENT_UPLOAD_SECRET_ACCESS_KEY"] == _required("LANGFUSE_S3_SECRET_ACCESS_KEY")
        assert service["image"].endswith(":4")

    assert services["langfuse-postgres"]["environment"]["POSTGRES_USER"] == _required("LANGFUSE_DB_USER")
    assert services["langfuse-postgres"]["environment"]["POSTGRES_PASSWORD"] == _required("LANGFUSE_DB_PASSWORD")
    assert services["langfuse-clickhouse"]["environment"]["CLICKHOUSE_USER"] == _required("LANGFUSE_CLICKHOUSE_USER")
    assert services["langfuse-clickhouse"]["environment"]["CLICKHOUSE_PASSWORD"] == _required("LANGFUSE_CLICKHOUSE_PASSWORD")
    for service_name in ("langfuse-minio", "langfuse-minio-create-bucket"):
        environment = services[service_name]["environment"]
        assert environment["MINIO_ROOT_USER"] == _required("LANGFUSE_S3_ACCESS_KEY_ID")
        assert environment["MINIO_ROOT_PASSWORD"] == _required("LANGFUSE_S3_SECRET_ACCESS_KEY")

    app_environment = services["app"]["environment"]
    assert app_environment["LANGFUSE_ENABLED"] == "${LANGFUSE_ENABLED:-false}"
    assert app_environment["LANGFUSE_HOST"] == "${LANGFUSE_HOST:-http://langfuse-web:3000}"
    assert app_environment["LANGFUSE_PUBLIC_KEY"] == "${LANGFUSE_PUBLIC_KEY:-}"
    assert app_environment["LANGFUSE_SECRET_KEY"] == "${LANGFUSE_SECRET_KEY:-}"

    for service_name in persistent_services | {"langfuse-minio-create-bucket", "langfuse-worker"}:
        assert "ports" not in services[service_name]

    app_dependencies = services["app"]["depends_on"]
    for dependency in ("mysql", "logistics-mcp", "after-sales-mcp"):
        assert app_dependencies[dependency]["condition"] == "service_healthy"

    with tempfile.TemporaryDirectory() as temp_dir:
        temp_root = Path(temp_dir)
        env_file = temp_root / "compose-test.env"
        env_file.write_text(
            "".join(f"{name}={value}\n" for name, value in REQUIRED_CREDENTIALS.items()),
            encoding="utf-8",
        )
        missing_secret_env_file = temp_root / "compose-test-missing-secret.env"
        missing_secret_env_file.write_text(
            "".join(
                f"{name}={value}\n"
                for name, value in REQUIRED_CREDENTIALS.items()
                if name != "LANGFUSE_NEXTAUTH_SECRET"
            ),
            encoding="utf-8",
        )
        compose_environment = os.environ.copy()
        for name in REQUIRED_CREDENTIALS:
            compose_environment.pop(name, None)
        result = subprocess.run(
            ["docker", "compose", "--project-directory", str(ROOT), "--env-file", str(env_file), "config", "--format", "json"],
            cwd=ROOT,
            env=compose_environment,
            capture_output=True,
            text=True,
            check=False,
        )
        missing_secret_result = subprocess.run(
            ["docker", "compose", "--project-directory", str(ROOT), "--env-file", str(missing_secret_env_file), "config", "--quiet"],
            cwd=ROOT,
            env=compose_environment,
            capture_output=True,
            text=True,
            check=False,
        )
    assert result.returncode == 0, result.stderr
    assert missing_secret_result.returncode != 0
    assert "LANGFUSE_NEXTAUTH_SECRET" in missing_secret_result.stderr

    resolved_services = json.loads(result.stdout)["services"]
    backing_stores = ("langfuse-postgres", "langfuse-clickhouse", "langfuse-redis")
    for service_name in ("langfuse-web", "langfuse-worker"):
        dependencies = resolved_services[service_name]["depends_on"]
        for dependency in backing_stores:
            assert dependencies[dependency]["condition"] == "service_healthy"
        assert dependencies["langfuse-minio-create-bucket"]["condition"] == "service_completed_successfully"

    bucket_dependencies = resolved_services["langfuse-minio-create-bucket"]["depends_on"]
    assert bucket_dependencies["langfuse-minio"]["condition"] == "service_healthy"

    app = resolved_services["app"]
    assert any(port["target"] == 8000 and port["published"] == "8000" for port in app["ports"])
    assert any(
        mount["type"] == "bind"
        and Path(mount["source"]).resolve() == ROOT.resolve()
        and mount["target"] == "/app"
        for mount in app["volumes"]
    )
