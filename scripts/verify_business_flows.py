"""Live API regression: isolated conversations, ticket cancellation only.

Run with services running: python scripts/verify_business_flows.py
Writes a JSON report; never submits a ticket or changes a real user's session.
"""

import asyncio
import json
from pathlib import Path
from uuid import uuid4

import httpx


async def run():
    prefix = f"business-smoke-{uuid4().hex[:10]}"
    results = []
    async with httpx.AsyncClient(base_url="http://127.0.0.1:8000", timeout=180) as client:
        async def chat(session, message=None, order_id=None):
            body = {"session_id": session, "visitor_id": prefix}
            body.update({"order_id": order_id} if order_id else {"message": message})
            response = await client.post("/api/chat/stream", json=body)
            response.raise_for_status()
            events = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
            errors = [event for event in events if event.get("type") == "error"]
            assert not errors, errors
            return events

        def record(name, events):
            assert any(event.get("content") for event in events if event.get("type") == "chunk") or any(
                event.get("type") in {"ticket_preview", "ticket_fields", "order_options"} for event in events
            ), f"{name}: response was empty"
            results.append({
                "case": name,
                "answer": "".join(event.get("content", "") for event in events if event.get("type") == "chunk"),
                "stages": [event for event in events if event.get("type") == "workflow_stage"],
                "cards": [event for event in events if event.get("type") in {"ticket_preview", "ticket_fields", "order_options", "action_options"}],
            })
            print(json.dumps({"case": name, "status": "passed"}, ensure_ascii=True), flush=True)

        async def ticket_cases():
            session = prefix + "-ticket"
            first = await chat(session, "帮我建个工单")
            fields = next(event for event in first if event.get("type") == "ticket_fields")
            assert set(fields["missing"]) == {"description", "ticket_type"}
            assert not any(event.get("type") == "ticket_preview" for event in first)
            record("ticket_missing_fields", first)
            second = await chat(session, "工单类型：售后，问题描述：商品屏幕碎了")
            preview = next(event for event in second if event.get("type") == "ticket_preview")
            assert preview["ticket_type"] == "technical" and preview["description"] == "商品屏幕碎了"
            record("ticket_followup_preview", second)
            response = await client.post("/api/chat/ticket-resume", json={"session_id": session, "tool_call_id": preview["tool_call_id"], "decision": "cancel"})
            response.raise_for_status()
            cancelled = [json.loads(line[6:]) for line in response.text.splitlines() if line.startswith("data: ")]
            assert not any(event.get("type") == "error" for event in cancelled), cancelled
            assert any(event.get("type") == "done" for event in cancelled)
            record("ticket_cancel", cancelled)
            natural = await chat(session, "帮我创建一个物流工单：订单1001长时间没有更新物流，请协助核实。")
            preview = next(event for event in natural if event.get("type") == "ticket_preview")
            assert preview["ticket_type"] == "other"
            record("natural_logistics_ticket", natural)
            response = await client.post("/api/chat/ticket-resume", json={"session_id": session, "tool_call_id": preview["tool_call_id"], "decision": "cancel"})
            response.raise_for_status()
            unrelated = await chat(session, "你们的退换货政策是什么？")
            assert not any(event.get("type") in {"ticket_fields", "ticket_preview", "order_options"} for event in unrelated)
            record("leave_ticket_for_policy", unrelated)

        async def refund_cases():
            session = prefix + "-refund"
            first = await chat(session, "我买的东西想退货，帮我看看能不能退")
            assert any(event.get("type") == "order_options" for event in first), first
            record("refund_missing_order", first)
            accepted = await client.post("/api/chat/order-selection", json={"session_id": session, "order_id": "ORD002"})
            accepted.raise_for_status()
            second = await chat(session, order_id="ORD002")
            assert any(event.get("stage") == "refund_order_lookup" for event in second)
            assert not any(event.get("type") == "order_options" for event in second)
            assert any(event.get("type") == "done" for event in second)
            assert not any(event.get("type") == "tool_call" and event.get("tool") == "query_return_progress" for event in second)
            record("refund_card_resume", second)
            third = await chat(session, "如果符合条件，我想申请退款。")
            assert not any(event.get("type") == "order_options" for event in third)
            assert any(event.get("stage") == "refund_order_lookup" for event in third)
            record("refund_selected_order_followup", third)
            numeric = prefix + "-numeric"
            _ = await chat(numeric, "帮我查一下订单1001的状态")
            fourth = await chat(numeric, "这个能退么？")
            assert not any(event.get("type") == "order_options" for event in fourth)
            assert any(event.get("stage") == "refund_order_lookup" for event in fourth)
            record("refund_numeric_history", fourth)

        await asyncio.gather(ticket_cases(), refund_cases())
    report = Path("reports/ch09/business-flow-smoke.json")
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps({"session_prefix": prefix, "cases": results}, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Passed {len(results)} cases. Report: {report}")


if __name__ == "__main__":
    asyncio.run(run())
