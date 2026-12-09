"""Pydantic input and output schemas for the agent's tools.

These models double as the JSON schemas given to the LLM for tool calling (phase 2),
so field descriptions are written for the model to read.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

ORDER_ID_PATTERN = r"^ORD-\d{5}$"


class ToolModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --- get_order -----------------------------------------------------------------


class GetOrderInput(ToolModel):
    order_id: str = Field(pattern=ORDER_ID_PATTERN, description="Order ID, e.g. ORD-10042")
    customer_email: str | None = Field(
        default=None, description="Email from the ticket, used to check the order belongs to them"
    )


class OrderItem(ToolModel):
    sku: str
    name: str
    qty: int
    unit_price_mad: Decimal


class OrderInfo(ToolModel):
    order_id: str
    status: str
    created_at: datetime
    delivered_at: datetime | None
    days_since_delivery: int | None
    total_amount_mad: Decimal
    refunded_amount_mad: Decimal
    refundable_balance_mad: Decimal
    items: list[OrderItem]
    customer_matches: bool | None = Field(
        description="True if the ticket email owns this order; None if no email was given"
    )


class GetOrderOutput(ToolModel):
    found: bool
    order: OrderInfo | None = None
    note: str | None = None


# --- search_policy ---------------------------------------------------------------


class SearchPolicyInput(ToolModel):
    query: str = Field(min_length=3, max_length=500, description="What to look up in the policy")
    k: int = Field(default=4, ge=1, le=8, description="Number of policy sections to return")
    lang: Literal["en", "fr"] | None = Field(
        default=None, description="Restrict to one language version of the policy"
    )


class PolicyHitOut(ToolModel):
    section_id: str = Field(description="Cite this, e.g. 'Policy §3.2'")
    section_title: str
    lang: str
    source: str
    text: str
    score: float


class SearchPolicyOutput(ToolModel):
    hits: list[PolicyHitOut]


# --- issue_refund -----------------------------------------------------------------


class IssueRefundInput(ToolModel):
    order_id: str = Field(pattern=ORDER_ID_PATTERN)
    amount_mad: Decimal = Field(gt=0, max_digits=10, decimal_places=2)
    reason: str = Field(default="customer request", min_length=3, max_length=500)
    customer_email: str = Field(description="Email from the ticket; must own the order")
    ticket_id: int | None = None


class IssueRefundOutput(ToolModel):
    status: Literal["approved", "denied"]
    order_id: str
    amount_mad: Decimal
    refund_id: int | None = None
    denials: list[str] = Field(
        default_factory=list, description="Rules broken; if any, escalate instead"
    )


# --- escalate ---------------------------------------------------------------------

EscalationCategory = Literal[
    "refund_over_limit",
    "outside_refund_window",
    "missing_information",
    "complaint",
    "policy_unclear",
    "suspected_abuse",
    "tool_failure",
    "other",
]


class EscalateInput(ToolModel):
    ticket_id: int
    reason: str = Field(min_length=3, max_length=1000)
    category: EscalationCategory = "other"

    @field_validator("category", mode="before")
    @classmethod
    def unknown_category_is_other(cls, value: object) -> object:
        """A wrong category label should not block an escalation."""
        return value if value in EscalationCategory.__args__ else "other"


class EscalateOutput(ToolModel):
    escalation_id: int
    ticket_id: int
    pending_in_queue: int
