"""Dashboard metrics, run traces, and human review queue endpoints (phase 4)."""

from __future__ import annotations

import logging
import secrets
from typing import Annotated

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.security import HTTPBasic, HTTPBasicCredentials
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.schemas import (
    EscalationRead,
    EscalationReviewRequest,
    MetricsRead,
    RunRead,
)
from app.config import Settings, get_settings
from app.db.models import Escalation, EscalationStatus, Run, Ticket, TicketStatus, utcnow
from app.db.session import get_session
from app.guardrails.pii import mask_email

logger = logging.getLogger(__name__)

router = APIRouter(tags=["dashboard"])
_basic_auth = HTTPBasic(auto_error=False)

_ACTION_TO_STATUS = {
    "approve": EscalationStatus.approved,
    "edit": EscalationStatus.edited,
    "reject": EscalationStatus.rejected,
}


def require_admin(
    credentials: Annotated[HTTPBasicCredentials | None, Depends(_basic_auth)],
    settings: Settings = Depends(get_settings),
) -> str:
    """Validate admin HTTP Basic credentials against Settings."""
    if credentials is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="admin authentication required",
            headers={"WWW-Authenticate": "Basic"},
        )
    user_ok = secrets.compare_digest(credentials.username, settings.admin_username)
    pass_ok = secrets.compare_digest(
        credentials.password, settings.admin_password.get_secret_value()
    )
    if not (user_ok and pass_ok):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="invalid admin credentials",
            headers={"WWW-Authenticate": "Basic"},
        )
    return credentials.username


def _to_escalation_read(escalation: Escalation, ticket: Ticket) -> EscalationRead:
    return EscalationRead(
        id=escalation.id,
        ticket_id=escalation.ticket_id,
        reason=escalation.reason,
        category=escalation.category,
        status=escalation.status.value,
        ticket_subject=ticket.subject,
        ticket_body=ticket.body,
        masked_customer_email=mask_email(ticket.customer_email),
        ticket_order_id=ticket.order_id,
        ticket_intent=ticket.intent,
        ticket_language=ticket.language,
        ticket_status=ticket.status.value,
        draft_reply=ticket.draft_reply,
        reviewed_reply=escalation.reviewed_reply,
        review_note=escalation.review_note,
        reviewed_by=escalation.reviewed_by,
        reviewed_at=escalation.reviewed_at,
        created_at=escalation.created_at,
    )


@router.get("/admin/me")
def admin_me(admin: str = Depends(require_admin)) -> dict[str, str]:
    """Verify admin credentials for the dashboard review queue."""
    return {"username": admin}


@router.get("/metrics", response_model=MetricsRead)
def get_metrics(session: Session = Depends(get_session)) -> MetricsRead:
    """Return aggregate operational metrics computed from tickets, runs, and escalations."""
    total_tickets = session.scalar(select(func.count()).select_from(Ticket)) or 0
    runs = list(session.scalars(select(Run)))
    total_runs = len(runs)

    decisions = {"auto_resolved": 0, "escalated": 0, "needs_info": 0}
    for run in runs:
        decisions[run.decision] = decisions.get(run.decision, 0) + 1

    failed_tool_calls = sum(
        1
        for run in runs
        for call in (run.tool_calls or [])
        if isinstance(call.get("result"), dict) and "error" in call["result"]
    )
    failed_runs = sum(1 for run in runs if run.error)

    costs = [float(run.cost_usd or 0) for run in runs]
    latencies = [int(run.latency_ms or 0) for run in runs]

    pending_escalations = (
        session.scalar(
            select(func.count())
            .select_from(Escalation)
            .where(Escalation.status == EscalationStatus.pending)
        )
        or 0
    )
    reviewed_escalations = (
        session.scalar(
            select(func.count())
            .select_from(Escalation)
            .where(Escalation.status != EscalationStatus.pending)
        )
        or 0
    )

    denom = total_runs or 1
    return MetricsRead(
        total_tickets=total_tickets,
        total_runs=total_runs,
        decisions=decisions,
        auto_resolved_rate=round(decisions["auto_resolved"] / denom, 4) if total_runs else 0.0,
        escalation_rate=round(decisions["escalated"] / denom, 4) if total_runs else 0.0,
        needs_info_rate=round(decisions["needs_info"] / denom, 4) if total_runs else 0.0,
        failed_tool_calls=failed_tool_calls,
        failed_runs=failed_runs,
        total_cost_usd=round(sum(costs), 6),
        avg_cost_usd=round(sum(costs) / total_runs, 6) if total_runs else 0.0,
        avg_latency_ms=round(sum(latencies) / total_runs, 1) if total_runs else 0.0,
        p95_latency_ms=round(float(np.percentile(latencies, 95)), 1) if total_runs else 0.0,
        pending_escalations=pending_escalations,
        reviewed_escalations=reviewed_escalations,
    )


@router.get("/runs", response_model=list[RunRead])
def list_runs(
    decision: str | None = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    session: Session = Depends(get_session),
) -> list[RunRead]:
    """List recent agent runs with ticket context and masked customer email."""
    stmt = select(Run, Ticket).join(Ticket, Run.ticket_id == Ticket.id)
    if decision:
        stmt = stmt.where(Run.decision == decision)
    stmt = stmt.order_by(Run.id.desc()).limit(limit).offset(offset)
    rows = session.execute(stmt).all()
    return [
        RunRead(
            id=run.id,
            ticket_id=run.ticket_id,
            ticket_subject=ticket.subject,
            masked_customer_email=mask_email(ticket.customer_email),
            provider=run.provider,
            model=run.model,
            prompt_version=run.prompt_version,
            decision=run.decision,
            intent=run.intent,
            tool_calls=run.tool_calls or [],
            input_tokens=run.input_tokens,
            output_tokens=run.output_tokens,
            cost_usd=float(run.cost_usd or 0),
            latency_ms=run.latency_ms,
            error=run.error,
            created_at=run.created_at,
        )
        for run, ticket in rows
    ]


@router.get("/escalations", response_model=list[EscalationRead])
def list_escalations(
    status_filter: EscalationStatus | None = Query(default=None, alias="status"),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    session: Session = Depends(get_session),
) -> list[EscalationRead]:
    """List escalations for the human review queue, newest first."""
    stmt = select(Escalation, Ticket).join(Ticket, Escalation.ticket_id == Ticket.id)
    if status_filter is not None:
        stmt = stmt.where(Escalation.status == status_filter)
    stmt = stmt.order_by(Escalation.id.desc()).limit(limit).offset(offset)
    rows = session.execute(stmt).all()
    return [_to_escalation_read(escalation, ticket) for escalation, ticket in rows]


@router.post("/escalations/{escalation_id}/review", response_model=EscalationRead)
def review_escalation(
    escalation_id: int,
    payload: EscalationReviewRequest,
    admin: str = Depends(require_admin),
    session: Session = Depends(get_session),
) -> EscalationRead:
    """Approve, edit, or reject a pending escalation and close the ticket."""
    escalation = session.get(Escalation, escalation_id)
    if escalation is None:
        raise HTTPException(status_code=404, detail="escalation not found")
    if escalation.status != EscalationStatus.pending:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"escalation already reviewed ({escalation.status.value})",
        )

    ticket = session.get(Ticket, escalation.ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail="ticket not found")

    escalation.status = _ACTION_TO_STATUS[payload.action]
    if payload.action == "approve":
        cleaned = payload.final_reply.strip() if payload.final_reply else ""
        escalation.reviewed_reply = cleaned or ticket.draft_reply
    elif payload.action == "edit":
        escalation.reviewed_reply = (payload.final_reply or "").strip()
    else:
        escalation.reviewed_reply = None

    escalation.review_note = payload.note.strip() if payload.note and payload.note.strip() else None
    escalation.reviewed_by = admin
    escalation.reviewed_at = utcnow()
    ticket.status = TicketStatus.closed
    session.commit()
    session.refresh(escalation)
    session.refresh(ticket)

    logger.info(
        "escalation reviewed id=%s ticket_id=%s action=%s by=%s",
        escalation.id,
        ticket.id,
        payload.action,
        admin,
    )
    return _to_escalation_read(escalation, ticket)
