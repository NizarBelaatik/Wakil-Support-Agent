from __future__ import annotations

from datetime import datetime

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Order, Refund
from app.guardrails.pii import same_email
from app.guardrails.rules import OrderSnapshot, RefundPolicy, check_refund
from app.tools.orders import as_utc
from app.tools.schemas import IssueRefundInput, IssueRefundOutput


def issue_refund(
    session: Session, payload: IssueRefundInput, now: datetime, policy: RefundPolicy
) -> IssueRefundOutput:
    """Issue a refund only if every rule in app/guardrails/rules.py passes.

    Locks the order row (Postgres) so two concurrent refunds cannot both pass the
    balance check.
    """
    order = session.scalars(
        select(Order).where(Order.order_id == payload.order_id).with_for_update()
    ).one_or_none()
    if order is None:
        return IssueRefundOutput(
            status="denied",
            order_id=payload.order_id,
            amount_mad=payload.amount_mad,
            denials=["order_not_found"],
        )

    result = check_refund(
        OrderSnapshot(
            status=order.status,
            delivered_at=as_utc(order.delivered_at),
            total_amount_mad=order.total_amount_mad,
            refunded_amount_mad=order.refunded_amount_mad,
        ),
        amount_mad=payload.amount_mad,
        now=now,
        policy=policy,
        customer_matches=same_email(payload.customer_email, order.customer_email),
    )
    if not result.allowed:
        session.rollback()  # release the row lock
        return IssueRefundOutput(
            status="denied",
            order_id=order.order_id,
            amount_mad=payload.amount_mad,
            denials=[d.value for d in result.denials],
        )

    refund = Refund(
        order_id=order.order_id,
        ticket_id=payload.ticket_id,
        amount_mad=payload.amount_mad,
        reason=payload.reason,
    )
    order.refunded_amount_mad = order.refunded_amount_mad + payload.amount_mad
    session.add(refund)
    session.commit()
    return IssueRefundOutput(
        status="approved",
        order_id=order.order_id,
        amount_mad=payload.amount_mad,
        refund_id=refund.id,
    )
