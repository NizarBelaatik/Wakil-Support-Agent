from __future__ import annotations

from datetime import date
from decimal import Decimal

from app.datagen.orders import generate_orders
from app.guardrails.pii import mask_email, same_email


def test_mask_email():
    assert mask_email("john.doe@example.com") == "j******e@example.com"
    assert mask_email("ab@example.com") == "a*@example.com"
    assert mask_email("broken") == "***"


def test_same_email():
    assert same_email(" A@Example.com ", "a@example.com")
    assert not same_email(None, "a@example.com")


def test_generate_orders_is_deterministic_and_consistent():
    a = generate_orders(50, seed=7, reference_date=date(2026, 12, 8))
    b = generate_orders(50, seed=7, reference_date=date(2026, 12, 8))
    assert a == b
    assert len({o["order_id"] for o in a}) == 50
    for o in a:
        total = sum(Decimal(i["unit_price_mad"]) * i["qty"] for i in o["items"])
        assert Decimal(o["total_amount_mad"]) == total
        assert o["customer_email"].isascii()
        if o["status"] in ("delivered", "returned"):
            assert o["delivered_at"] is not None
        else:
            assert o["delivered_at"] is None


def test_generated_orders_cover_refund_window_cases():
    orders = generate_orders(500, seed=42, reference_date=date(2026, 12, 8))
    statuses = {o["status"] for o in orders}
    assert {"delivered", "shipped", "pending", "cancelled", "returned"} <= statuses
    assert any(Decimal(o["total_amount_mad"]) > 500 for o in orders)
    assert any(Decimal(o["total_amount_mad"]) <= 500 for o in orders)
