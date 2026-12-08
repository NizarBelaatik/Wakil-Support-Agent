from __future__ import annotations

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.db.models import Escalation, EscalationStatus, Ticket, TicketStatus
from app.tools.schemas import EscalateInput, EscalateOutput


class TicketNotFoundError(LookupError):
    pass


def escalate(session: Session, payload: EscalateInput) -> EscalateOutput:
    ticket = session.get(Ticket, payload.ticket_id)
    if ticket is None:
        raise TicketNotFoundError(f"ticket {payload.ticket_id} does not exist")

    escalation = Escalation(ticket_id=ticket.id, reason=payload.reason, category=payload.category)
    ticket.status = TicketStatus.escalated
    session.add(escalation)
    session.commit()

    pending = session.scalar(
        select(func.count())
        .select_from(Escalation)
        .where(Escalation.status == EscalationStatus.pending)
    )
    return EscalateOutput(
        escalation_id=escalation.id, ticket_id=ticket.id, pending_in_queue=pending or 0
    )
