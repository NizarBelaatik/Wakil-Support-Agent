from __future__ import annotations

from datetime import timedelta
from decimal import Decimal

import pytest

from app.db.models import OrderStatus
from app.guardrails.rules import OrderSnapshot, RefundDenial, check_refund
from tests.conftest import NOW


def snapshot(**overrides) -> OrderSnapshot:
    fields = {
        "status": OrderStatus.delivered,
        "delivered_at": NOW - timedelta(days=5),
        "total_amount_mad": Decimal("429.00"),
        "refunded_amount_mad": Decimal("0.00"),
    }
    fields.update(overrides)
    return OrderSnapshot(**fields)


def run(policy, amount: str, matches: bool = True, **order_overrides):
    return check_refund(snapshot(**order_overrides), Decimal(amount), NOW, policy, matches)


def test_allows_refund_within_all_limits(policy):
    result = run(policy, "249.00")
    assert result.allowed
    assert result.denials == []


def test_limit_is_inclusive(policy):
    assert run(policy, "500.00", total_amount_mad=Decimal("900.00")).allowed


def test_denies_over_limit_even_by_one_cent(policy):
    result = run(policy, "500.01", total_amount_mad=Decimal("900.00"))
    assert not result.allowed
    assert result.denials == [RefundDenial.amount_over_limit]


@pytest.mark.parametrize("amount", ["0", "-10"])
def test_denies_non_positive_amount(policy, amount):
    assert RefundDenial.non_positive_amount in run(policy, amount).denials


def test_denies_more_than_refundable_balance(policy):
    result = run(policy, "200.00", refunded_amount_mad=Decimal("300.00"))
    assert result.denials == [RefundDenial.exceeds_refundable_balance]


def test_window_boundary(policy):
    assert run(policy, "100.00", delivered_at=NOW - timedelta(days=14)).allowed
    late = run(policy, "100.00", delivered_at=NOW - timedelta(days=15))
    assert late.denials == [RefundDenial.outside_refund_window]


@pytest.mark.parametrize(
    "status", [OrderStatus.pending, OrderStatus.shipped, OrderStatus.cancelled]
)
def test_denies_undelivered_orders(policy, status):
    result = run(policy, "100.00", status=status, delivered_at=None)
    assert result.denials == [RefundDenial.order_not_delivered]


def test_denies_other_customer(policy):
    assert run(policy, "100.00", matches=False).denials == [RefundDenial.customer_mismatch]


def test_reports_every_broken_rule(policy):
    result = run(policy, "5000.00", matches=False, delivered_at=NOW - timedelta(days=40))
    assert set(result.denials) == {
        RefundDenial.amount_over_limit,
        RefundDenial.exceeds_refundable_balance,
        RefundDenial.outside_refund_window,
        RefundDenial.customer_mismatch,
    }
