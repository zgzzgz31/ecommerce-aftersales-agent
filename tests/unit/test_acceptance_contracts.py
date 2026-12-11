"""Contracts for the deterministic acceptance-suite boundary."""

import subprocess
import sys
from pathlib import Path

from app.prompts import get_extraction_prompt


ROOT = Path(__file__).resolve().parents[2]


def test_default_pytest_selection_deselects_real_service_modules():
    """Removing the external marker or default exclusion runs live-service tests."""
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests/integration/test_e2e_tool_calling.py",
            "--collect-only",
            "-q",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 5
    assert "3 deselected" in result.stdout


def test_default_pytest_selection_keeps_only_offline_api_e2e_tests():
    """Unmarked live API tests would make the default suite environment-dependent."""
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "tests/e2e/test_api.py",
            "--collect-only",
            "-q",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0
    assert "test_health_check" in result.stdout
    assert "test_empty_message_error" in result.stdout
    assert "test_stream_chat" not in result.stdout
    assert "test_context_persistence" not in result.stdout
    assert "test_extraction" not in result.stdout
    assert "3 deselected" in result.stdout


def test_extraction_json_mode_prompt_requests_a_json_object():
    """Removing the JSON instruction makes the OpenAI-compatible endpoint reject json_mode."""
    messages = get_extraction_prompt().format_messages(text="sample request")

    assert "json object" in messages[0].content.lower()
