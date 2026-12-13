from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field, model_validator

from app.tools.schemas import ORDER_ID_PATTERN


class TicketCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    subject: str = Field(min_length=1, max_length=300)
    body: str = Field(min_length=1, max_length=10_000)
    customer_email: EmailStr
    order_id: str | None = Field(default=None, pattern=ORDER_ID_PATTERN)
    channel: Literal["api", "form", "email"] = "api"


class TicketRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    subject: str
    status: str
    intent: str | None
    language: str | None
    order_id: str | None
    draft_reply: str | None
    created_at: datetime
    updated_at: datetime


class RunRead(BaseModel):
    id: int
    ticket_id: int
    ticket_subject: str
    masked_customer_email: str
    provider: str
    model: str
    prompt_version: str
    decision: str
    intent: str | None
    tool_calls: list[dict[str, Any]]
    input_tokens: int
    output_tokens: int
    cost_usd: float
    latency_ms: int
    error: str | None
    created_at: datetime


class MetricsRead(BaseModel):
    total_tickets: int
    total_runs: int
    decisions: dict[str, int]
    auto_resolved_rate: float
    escalation_rate: float
    needs_info_rate: float
    failed_tool_calls: int
    failed_runs: int
    total_cost_usd: float
    avg_cost_usd: float
    avg_latency_ms: float
    p95_latency_ms: float
    pending_escalations: int
    reviewed_escalations: int


class EscalationRead(BaseModel):
    id: int
    ticket_id: int
    reason: str
    category: str
    status: str
    ticket_subject: str
    ticket_body: str
    masked_customer_email: str
    ticket_order_id: str | None
    ticket_intent: str | None
    ticket_language: str | None
    ticket_status: str
    draft_reply: str | None
    reviewed_reply: str | None
    review_note: str | None
    reviewed_by: str | None
    reviewed_at: datetime | None
    created_at: datetime


class EscalationReviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    action: Literal["approve", "edit", "reject"]
    final_reply: str | None = Field(default=None, max_length=4000)
    note: str | None = Field(default=None, max_length=1000)

    @model_validator(mode="after")
    def require_reply_on_edit(self) -> EscalationReviewRequest:
        if self.action == "edit" and not (self.final_reply and self.final_reply.strip()):
            raise ValueError("final_reply is required when action is 'edit'")
        return self
