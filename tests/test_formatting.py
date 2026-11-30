"""Tests for readable KPI formatting helpers."""

from src.utils.formatting import format_exact_value, format_metric_value, is_currency_metric


def test_currency_detection_and_compact_formatting() -> None:
    assert is_currency_metric("Revenue") is True
    assert is_currency_metric("Unit Price (USD)") is True
    assert is_currency_metric("Units Sold") is False
    assert is_currency_metric("Orders") is False

    assert format_metric_value(1_500_000_000, "Revenue") == "$1.50B"
    assert format_metric_value(2_340_000, "Units Sold") == "2.34M"
    assert format_metric_value(125_400, "Revenue") == "$125.4K"
    assert format_metric_value(420, "Orders") == "420"
    assert format_metric_value(float("nan"), "Sales") == "N/A"
    assert format_exact_value(1_234_567.89, "Revenue") == "$1,234,567.89"
    assert format_exact_value(1_234_567.89, "Units Sold") == "1,234,567.89"
