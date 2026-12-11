"""Recorded Task 10 evidence must fail closed when a required result is false."""

import copy
import json
import sys
from pathlib import Path

import pytest

from scripts import verify_ch10


@pytest.mark.parametrize("action,proof,field,value", [
    ("batch", "live-batch.json", "raw_hashes_preserved", False),
    ("batch", "live-batch.json", "idempotent", False),
    ("candidate-gate", "candidate-gate.json", "worker_processed", True),
    ("isolated-worker", "isolated-worker-gate.json", "worker_gate_passed", False),
    ("fixture-create", "fixture-create.json", "source_count", 0),
    ("outage-check", "outage-check.json", "admin_submit_status", 202),
    ("outage-check", "outage-check.json", "chat_done", False),
    ("fixture-close", "fixture-close.json", "source_rows_left", 1),
    ("mysql-control-create", "mysql-control-create.json", "distinct_topic_rows", 2),
    ("mysql-control-recover", "mysql-control-recover.json", "lease_recovery_passed", False),
    ("mysql-control-finish", "mysql-control-finish.json", "original_question_hashes_preserved", False),
    ("mysql-control-finish", "mysql-control-finish.json", "wrong_version_processed", True),
])
def test_invalid_recorded_outcome_is_rejected(action, proof, field, value):
    original = json.loads((Path("reports/ch10") / proof).read_text(encoding="utf-8"))
    verify_ch10.verify_outcome(action, original)
    altered = copy.deepcopy(original)
    altered[field] = value
    with pytest.raises(RuntimeError, match=action):
        verify_ch10.verify_outcome(action, altered)


@pytest.mark.asyncio
async def test_failed_action_does_not_write_success_report(tmp_path, monkeypatch):
    proof = json.loads(Path("reports/ch10/outage-check.json").read_text(encoding="utf-8"))
    proof["admin_submit_status"] = 202

    async def failed_outage():
        return proof

    output = tmp_path / "false-success.json"
    monkeypatch.setattr(verify_ch10, "outage_check", failed_outage)
    monkeypatch.setattr(sys, "argv", ["verify_ch10", "outage-check", "--output", str(output)])
    with pytest.raises(RuntimeError, match="outage-check"):
        await verify_ch10.main()
    assert not output.exists()
