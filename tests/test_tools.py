from __future__ import annotations

from decimal import Decimal

import pytest
from pydantic import ValidationError

from app.db.models import Escalation, Order, Refund, TicketStatus
from app.tools import escalate, get_order, issue_refund
from app.tools.escalate import TicketNotFoundError
from app.tools.schemas import EscalateInput, GetOrderInput, IssueRefundInput
from tests.conftest import OWNER_EMAIL, make_order

# --- get_order -------------------------------------------------------------------


def test_get_order_found(session, order, now):
    out = get_order(session, GetOrderInput(order_id="ORD-10001", customer_email=OWNER_EMAIL), now)
    assert out.found
    assert out.order.days_since_delivery == 5
    assert out.order.refundable_balance_mad == Decimal("429.00")
    assert out.order.customer_matches is True
    assert len(out.order.items) == 2


def test_get_order_email_is_case_insensitive(session, order, now):
    payload = GetOrderInput(order_id="ORD-10001", customer_email=OWNER_EMAIL.upper())
    assert get_order(session, payload, now).order.customer_matches is True


def test_get_order_other_customer(session, order, now):
    payload = GetOrderInput(order_id="ORD-10001", customer_email="someone@example.org")
    out = get_order(session, payload, now)
    assert out.found and out.order is None  # no details for a non-owner
    assert "another customer" in out.note


def test_get_order_not_found(session, now):
    assert get_order(session, GetOrderInput(order_id="ORD-99999"), now).found is False


@pytest.mark.parametrize("bad_id", ["10001", "ORD-1", "ord-10001", "ORD-10001; DROP TABLE"])
def test_get_order_rejects_malformed_ids(bad_id):
    with pytest.raises(ValidationError):
        GetOrderInput(order_id=bad_id)


# --- issue_refund ----------------------------------------------------------------


def refund_input(amount: str, email: str = OWNER_EMAIL, **kw) -> IssueRefundInput:
    return IssueRefundInput(
        order_id=kw.pop("order_id", "ORD-10001"),
        amount_mad=Decimal(amount),
        reason="item arrived damaged",
        customer_email=email,
        **kw,
    )


def test_refund_approved_updates_balance(session, order, now, policy):
    out = issue_refund(session, refund_input("249.00"), now, policy)
    assert out.status == "approved"
    assert out.refund_id is not None
    session.expire_all()
    assert session.get(Order, "ORD-10001").refunded_amount_mad == Decimal("249.00")
    assert session.query(Refund).count() == 1


def test_refund_over_limit_is_denied_and_writes_nothing(session, now, policy):
    session.add(make_order(total_amount_mad=Decimal("1450.00")))
    session.commit()
    out = issue_refund(session, refund_input("1450.00"), now, policy)
    assert out.status == "denied"
    assert out.denials == ["amount_over_limit"]
    assert session.query(Refund).count() == 0
    assert session.get(Order, "ORD-10001").refunded_amount_mad == Decimal("0.00")


def test_second_refund_cannot_exceed_balance(session, order, now, policy):
    assert issue_refund(session, refund_input("300.00"), now, policy).status == "approved"
    second = issue_refund(session, refund_input("200.00"), now, policy)
    assert second.status == "denied"
    assert second.denials == ["exceeds_refundable_balance"]


def test_refund_for_someone_elses_order_is_denied(session, order, now, policy):
    out = issue_refund(session, refund_input("50.00", email="attacker@example.net"), now, policy)
    assert out.denials == ["customer_mismatch"]


def test_refund_unknown_order(session, now, policy):
    out = issue_refund(session, refund_input("50.00", order_id="ORD-99999"), now, policy)
    assert out.denials == ["order_not_found"]


def test_refund_schema_rejects_negative_and_fractional_cents():
    with pytest.raises(ValidationError):
        refund_input("-5")
    with pytest.raises(ValidationError):
        refund_input("10.001")


# --- escalate --------------------------------------------------------------------


def test_escalate_creates_pending_item_and_updates_ticket(session, ticket):
    out = escalate(
        session,
        EscalateInput(ticket_id=ticket.id, reason="over limit", category="refund_over_limit"),
    )
    assert out.pending_in_queue == 1
    session.expire_all()
    assert session.get(type(ticket), ticket.id).status == TicketStatus.escalated
    assert session.query(Escalation).count() == 1


def test_escalate_unknown_ticket(session):
    with pytest.raises(TicketNotFoundError):
        escalate(session, EscalateInput(ticket_id=404, reason="nope"))
