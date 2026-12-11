"""PII redaction behavior for reusable dialogue knowledge."""

import pytest

from app.knowledge.privacy import contains_pii, redact_pii


@pytest.mark.parametrize(
    ("value", "placeholder"),
    [
        ("电话13800138000", "[PHONE]"),
        ("邮箱a@b.com", "[EMAIL]"),
        ("订单号A20260916001", "[ORDER_ID]"),
        ("送到上海市浦东新区世纪大道1号", "[ADDRESS]"),
    ],
)
def test_redact_pii_replaces_each_supported_concrete_value(value, placeholder):
    """Removing any supported pattern would leave that concrete value exposed."""
    redacted = redact_pii(value)

    assert placeholder in redacted
    assert not contains_pii(redacted)


def test_redact_pii_replaces_values_but_keeps_business_labels():
    """Replacing whole phrases would remove useful business context with the values."""
    original = "订单号A20260916001，电话13800138000，邮箱a@b.com，送到上海市浦东新区世纪大道1号"

    redacted = redact_pii(original)

    assert "A20260916001" not in redacted
    assert "13800138000" not in redacted
    assert "a@b.com" not in redacted
    assert "世纪大道1号" not in redacted
    assert "订单号" in redacted
    assert "电话" in redacted
    assert "邮箱" in redacted
    assert "送到" in redacted
    assert all(
        token in redacted
        for token in ("[PHONE]", "[EMAIL]", "[ORDER_ID]", "[ADDRESS]")
    )


def test_contains_pii_allows_placeholders_and_business_numbers():
    """Treating placeholders or policy thresholds as PII would discard safe knowledge."""
    assert not contains_pii("订单满99元包邮，联系电话[PHONE]，订单号[ORDER_ID]，地址[ADDRESS]")
    assert contains_pii("请联系13800138000")


@pytest.mark.parametrize(
    ("value", "label"),
    [
        ("收货地址：上海市浦东新区世纪大道东方明珠附近", "收货地址"),
        ("地址北京市朝阳区国贸中心A座", "地址"),
    ],
)
def test_redact_pii_replaces_labeled_address_without_numeric_hao(value, label):
    """Street/building addresses without a trailing numeric 号 must not reach the model."""
    redacted = redact_pii(value)

    assert redacted != value
    assert label in redacted
    assert "[ADDRESS]" in redacted


def test_contains_pii_rejects_labeled_address_without_numeric_hao():
    """Output validation must reject the same address variants as input redaction."""
    assert contains_pii("配送到上海市浦东新区世纪大道东方明珠附近")
