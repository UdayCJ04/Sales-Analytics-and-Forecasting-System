"""Formatting helpers for readable KPIs and metric-aware dashboard display."""

from __future__ import annotations

import math

_CURRENCY_HINTS = ("$", "usd", "eur", "gbp", "revenue", "price", "cost", "profit", "income", "budget", "spend")


def is_currency_metric(metric_label: str) -> bool:
    """Return True only when the user-supplied metric label explicitly indicates currency."""
    lowered = metric_label.lower()
    return any(hint in lowered for hint in _CURRENCY_HINTS)


def format_metric_value(value: float | int | None, metric_label: str = "Sales", compact: bool = True) -> str:
    """Format numeric KPI values cleanly without clipping large millions/billions."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "N/A"

    num = float(value)
    prefix = "$" if is_currency_metric(metric_label) and "$" not in metric_label else ""
    sign = "-" if num < 0 else ""
    abs_num = abs(num)

    if compact:
        if abs_num >= 1_000_000_000:
            return f"{sign}{prefix}{abs_num / 1_000_000_000:.2f}B"
        if abs_num >= 1_000_000:
            return f"{sign}{prefix}{abs_num / 1_000_000:.2f}M"
        if abs_num >= 100_000:
            return f"{sign}{prefix}{abs_num / 1_000:.1f}K"

    if abs_num >= 1000 or abs_num == 0 or abs_num.is_integer():
        return f"{sign}{prefix}{abs_num:,.0f}"
    return f"{sign}{prefix}{abs_num:,.2f}"


def format_exact_value(value: float | int | None, metric_label: str = "Sales") -> str:
    """Format full uncompacted value for metric tooltips and detailed tables."""
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return "N/A"
    num = float(value)
    prefix = "$" if is_currency_metric(metric_label) and "$" not in metric_label else ""
    sign = "-" if num < 0 else ""
    return f"{sign}{prefix}{abs(num):,.2f}"
