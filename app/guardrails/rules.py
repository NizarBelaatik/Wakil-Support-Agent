"""Refund rules, enforced in code (requirement F4).

The LLM may *ask* for any refund. This module decides. It is pure (no DB, no clock)
so every edge case can be unit tested.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal

from app.db.models import OrderStatus


class RefundDenial(str, enum.Enum):
    non_positive_amount = "non_positive_amount"
    amount_over_limit = "amount_over_limit"
    exceeds_refundable_balance = "exceeds_refundable_balance"
    order_not_delivered = "order_not_delivered"
    outside_refund_window = "outside_refund_window"
    customer_mismatch = "customer_mismatch"


@dataclass(frozen=True)
class RefundPolicy:
    limit_mad: Decimal
    window_days: int


@dataclass(frozen=True)
class OrderSnapshot:
    status: OrderStatus
    delivered_at: datetime | None
    total_amount_mad: Decimal
    refunded_amount_mad: Decimal


@dataclass(frozen=True)
class RuleResult:
    allowed: bool
    denials: list[RefundDenial] = field(default_factory=list)


def check_refund(
    order: OrderSnapshot,
    amount_mad: Decimal,
    now: datetime,
    policy: RefundPolicy,
    customer_matches: bool,
) -> RuleResult:
    """Return every rule the request breaks; allowed only if it breaks none."""
    denials: list[RefundDenial] = []

    if amount_mad <= 0:
        denials.append(RefundDenial.non_positive_amount)
    if amount_mad > policy.limit_mad:
        denials.append(RefundDenial.amount_over_limit)
    if amount_mad > order.total_amount_mad - order.refunded_amount_mad:
        denials.append(RefundDenial.exceeds_refundable_balance)
    if order.status != OrderStatus.delivered or order.delivered_at is None:
        denials.append(RefundDenial.order_not_delivered)
    elif (now - order.delivered_at).days > policy.window_days:
        denials.append(RefundDenial.outside_refund_window)
    if not customer_matches:
        denials.append(RefundDenial.customer_mismatch)

    return RuleResult(allowed=not denials, denials=denials)
