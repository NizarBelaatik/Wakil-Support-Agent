from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy.orm import Session

from app.db.models import Order
from app.guardrails.pii import same_email
from app.tools.schemas import GetOrderInput, GetOrderOutput, OrderInfo, OrderItem


def as_utc(dt: datetime | None) -> datetime | None:
    """SQLite drops tzinfo; treat naive datetimes from the DB as UTC."""
    if dt is None:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def get_order(session: Session, payload: GetOrderInput, now: datetime) -> GetOrderOutput:
    order = session.get(Order, payload.order_id)
    if order is None:
        return GetOrderOutput(found=False)

    if payload.customer_email is not None and not same_email(
        payload.customer_email, order.customer_email
    ):  # privacy: never show an order to someone who does not own it
        return GetOrderOutput(
            found=True, note="This order belongs to another customer. Do not share any detail."
        )

    delivered_at = as_utc(order.delivered_at)
    days = (now - delivered_at).days if delivered_at else None
    matches = None if payload.customer_email is None else True
    return GetOrderOutput(
        found=True,
        order=OrderInfo(
            order_id=order.order_id,
            status=order.status.value,
            created_at=as_utc(order.created_at),
            delivered_at=delivered_at,
            days_since_delivery=days,
            total_amount_mad=order.total_amount_mad,
            refunded_amount_mad=order.refunded_amount_mad,
            refundable_balance_mad=order.total_amount_mad - order.refunded_amount_mad,
            items=[OrderItem(**item) for item in order.items],
            customer_matches=matches,
        ),
    )
