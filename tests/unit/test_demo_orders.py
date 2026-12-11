import pytest

from app.models.schemas import OrderOption, OrderSelectionRequest, OrderSelectionResponse
from app.workflow.demo_orders import get_demo_order, list_demo_orders


def test_demo_orders_are_stable_and_defensively_copied():
    first = list_demo_orders()
    first[0]["product"] = "changed"

    second = list_demo_orders()

    assert [item["order_id"] for item in second] == ["ORD001", "ORD002", "ORD003"]
    assert second[0]["product"] != "changed"


def test_demo_order_lookup_returns_defensive_copy_and_none_for_unknown_id():
    order = get_demo_order("ORD001")
    assert order == {
        "order_id": "ORD001",
        "product": "无线耳机",
        "status": "运输中",
        "amount": 299.0,
    }
    assert order is not None
    order["status"] = "changed"
    assert get_demo_order("ORD001")["status"] == "运输中"
    assert get_demo_order("missing") is None


def test_order_selection_contracts_forbid_extra_fields_and_blank_ids():
    assert OrderSelectionRequest(session_id="s", order_id="ORD001").order_id == "ORD001"
    assert OrderSelectionResponse(status="accepted", order_id="ORD001").status == "accepted"
    assert OrderOption(order_id="ORD001", product="无线耳机", status="运输中", amount=0.0).amount == 0

    with pytest.raises(ValueError):
        OrderSelectionRequest(session_id=" ", order_id="ORD001")
    with pytest.raises(ValueError):
        OrderOption(order_id="ORD001", product="无线耳机", status="运输中", amount=-1)
    with pytest.raises(ValueError):
        OrderOption(order_id="ORD001", product="无线耳机", status="运输中", amount="299.0")
    with pytest.raises(ValueError):
        OrderOption(order_id="ORD001", product="无线耳机", status="运输中", amount=True)
    with pytest.raises(ValueError):
        OrderSelectionResponse(status="accepted", order_id="ORD001", extra="nope")
