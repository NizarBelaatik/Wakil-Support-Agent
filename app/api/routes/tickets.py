"""Ticket endpoints (requirement F1).

POST /tickets stores the ticket, runs the agent, and returns its decision in `status`
(auto_resolved / escalated / needs_info) with the draft reply (F2).
"""

from __future__ import annotations

import logging
from functools import lru_cache
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agent.llm import LLM
from app.agent.run import run_agent
from app.api.schemas import TicketCreate, TicketRead
from app.config import get_settings
from app.db.models import Ticket
from app.db.session import get_session
from app.guardrails.pii import mask_email
from app.rag.embeddings import Embedder, get_embedder

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/tickets", tags=["tickets"])


@lru_cache
def get_agent_llm() -> Any:
    return LLM()


@lru_cache
def get_agent_embedder() -> Embedder:
    return get_embedder(get_settings())


@router.post("", response_model=TicketRead, status_code=status.HTTP_201_CREATED)
def create_ticket(
    payload: TicketCreate,
    session: Session = Depends(get_session),
    llm: Any = Depends(get_agent_llm),
    embedder: Embedder = Depends(get_agent_embedder),
) -> Ticket:
    ticket = Ticket(**payload.model_dump())
    session.add(ticket)
    session.commit()
    logger.info("ticket created id=%s customer=%s", ticket.id, mask_email(ticket.customer_email))
    run_agent(session, ticket, llm, embedder)
    session.refresh(ticket)
    return ticket


@router.get("/{ticket_id}", response_model=TicketRead)
def get_ticket(ticket_id: int, session: Session = Depends(get_session)) -> Ticket:
    ticket = session.get(Ticket, ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail="ticket not found")
    return ticket


@router.get("", response_model=list[TicketRead])
def list_tickets(
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    session: Session = Depends(get_session),
) -> list[Ticket]:
    stmt = select(Ticket).order_by(Ticket.id.desc()).limit(limit).offset(offset)
    return list(session.scalars(stmt))
