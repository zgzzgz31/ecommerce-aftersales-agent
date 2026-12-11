"""The read-only topic status command must exit successfully."""

import sys

import pytest

from scripts import ch10_cli


def test_topics_status_exit_code(monkeypatch, capsys):
    async def status(*args, **kwargs):
        return {"total_questions": 31, "classified_questions": 0}

    monkeypatch.setattr(ch10_cli, "topics_command", status)
    monkeypatch.setattr(sys, "argv", ["ch10_cli", "topics", "status"])
    assert ch10_cli.main() == 0
    assert '"total_questions": 31' in capsys.readouterr().out


def test_topics_retry_accepts_job_id_and_propagates_failure(monkeypatch, capsys):
    async def unavailable(action, **kwargs):
        assert action == "retry" and kwargs["job_id"] == 7
        return {"status": "unavailable", "error": "runtime unavailable"}

    monkeypatch.setattr(ch10_cli, "topics_command", unavailable)
    monkeypatch.setattr(sys, "argv", ["ch10_cli", "topics", "retry", "--job-id", "7"])
    assert ch10_cli.main() == 2
    assert '"status": "unavailable"' in capsys.readouterr().out


@pytest.mark.parametrize("job_id", ["0", "-1", "abc"])
def test_topics_retry_rejects_invalid_job_id(monkeypatch, job_id):
    monkeypatch.setattr(sys, "argv", ["ch10_cli", "topics", "retry", "--job-id", job_id])
    with pytest.raises(SystemExit) as error:
        ch10_cli.main()
    assert error.value.code == 2
