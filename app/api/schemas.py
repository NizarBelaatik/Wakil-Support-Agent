from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, EmailStr, Field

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
