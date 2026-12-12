"""The agent: one tool-calling loop per ticket.

The LLM picks the tools. The code runs them, and fills in the ticket's email and ID itself,
so the model never chooses whose order gets refunded. The refund rules stay in the tools,
and a few decision rules are enforced here, after the model has finished.
"""

from __future__ import annotations

import copy
import json
import logging
import re
import time
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from app.agent.llm import cost_usd
from app.config import Settings, get_settings
from app.db.models import Run, Ticket, TicketStatus
from app.guardrails.injection import detect_injection
from app.guardrails.pii import mask_email, mask_emails_in_text, redact_output_pii
from app.guardrails.rules import RefundPolicy
from app.rag.embeddings import Embedder
from app.tools import escalate, get_order, issue_refund, search_policy
from app.tools.schemas import EscalateInput, GetOrderInput, IssueRefundInput, SearchPolicyInput

logger = logging.getLogger(__name__)

PROMPT_VERSION = "agent.v2"
MAX_STEPS = 8
MAX_BAD_CALLS = 2  # invalid tool calls or text-only answers before a human takes over

_BLOCKED_REPLY = {
    "en": (
        "Your request has been routed to a support specialist for manual review. "
        "A colleague will follow up shortly."
    ),
    "fr": (
        "Votre demande a été transmise à un spécialiste du support pour vérification manuelle. "
        "Un collègue vous répondra prochainement."
    ),
    "ar": ("تمت إحالة طلبك إلى أحد مختصي الدعم للمراجعة اليدوية. سيتواصل معك أحد زملائنا قريباً."),
}


class Finish(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: Literal["order_status", "refund_request", "product_question", "complaint", "other"]
    language: str = Field(max_length=8, description="en, fr or ar")
    decision: Literal["auto_resolved", "escalated", "needs_info"]
    reply: str = Field(min_length=1, max_length=4000, description="Reply to the customer")


# name -> (input model, fields the code fills from the ticket, description for the model)
TOOLS: dict[str, tuple[type[BaseModel], set[str], str]] = {
    "get_order": (GetOrderInput, {"customer_email"}, "Look up an order by its ID."),
    "search_policy": (SearchPolicyInput, set(), "Search the store policy. Cite the section."),
    "issue_refund": (
        IssueRefundInput,
        {"customer_email", "ticket_id"},
        "Refund an order. The system checks the rules and may deny it.",
    ),
    "escalate": (EscalateInput, {"ticket_id"}, "Send the ticket to a human, with the reason."),
    "finish": (Finish, set(), "End the run with the intent, decision and customer reply."),
}

DENIAL_CATEGORY = {
    "amount_over_limit": "refund_over_limit",
    "outside_refund_window": "outside_refund_window",
    "customer_mismatch": "suspected_abuse",
}


class AgentError(Exception):
    pass


_EN_WORDS = "the and is are my i you your to of it for not have was this please order"
_FR_WORDS = "le la les et est je vous votre mon ma mes de du pour pas une un commande merci"
_EN, _FR = frozenset(_EN_WORDS.split()), frozenset(_FR_WORDS.split())


def detect_language(text: str) -> str:
    """en, fr or ar. Done in code: small models often guess the language wrong."""
    if re.search(r"[\u0600-\u06FF]", text):
        return "ar"
    words = re.findall(r"[a-zà-ÿ']+", text.lower())
    fr = sum(w in _FR or bool(re.search(r"[éèêàçùâîô]", w)) for w in words)
    return "fr" if fr > sum(w in _EN for w in words) else "en"


def tool_specs() -> list[dict[str, Any]]:
    specs = []
    for name, (model, hidden, description) in TOOLS.items():
        schema = copy.deepcopy(model.model_json_schema())
        schema.pop("title", None)
        for prop in schema["properties"].values():
            prop.pop("title", None)
        for field in hidden:
            schema["properties"].pop(field, None)
            if field in schema.get("required", []):
                schema["required"].remove(field)
        specs.append(
            {
                "type": "function",
                "function": {"name": name, "description": description, "parameters": schema},
            }
        )
    return specs


def load_prompt(settings: Settings) -> str:
    text = (settings.prompts_dir / f"{PROMPT_VERSION}.md").read_text(encoding="utf-8")
    return text.format(
        refund_limit=settings.refund_limit_mad, window_days=settings.refund_window_days
    )


def call_tool(
    session: Session,
    ticket: Ticket,
    name: str,
    raw_args: str,
    now: datetime,
    policy: RefundPolicy,
    embedder: Embedder,
) -> dict[str, Any]:
    """Validate and run one tool call. Raises ValueError/KeyError on a bad call."""
    model, hidden, _ = TOOLS[name]
    args = json.loads(raw_args or "{}")
    if not isinstance(args, dict):
        raise ValueError("arguments must be a JSON object")
    order_id = args.get("order_id")
    if order_id and order_id != ticket.order_id and order_id not in ticket.body + ticket.subject:
        raise ValueError(f"{order_id} is not in the ticket; ask the customer (needs_info)")
    from_ticket = {"customer_email": ticket.customer_email, "ticket_id": ticket.id}
    payload: Any = model.model_validate({**args, **{f: from_ticket[f] for f in hidden}})

    if name == "get_order":
        out: BaseModel = get_order(session, payload, now)
    elif name == "search_policy":
        out = search_policy(session, embedder, payload)
    elif name == "issue_refund":
        out = issue_refund(session, payload, now, policy)
    elif name == "escalate":
        out = escalate(session, payload)
    else:
        out = payload
    return out.model_dump(mode="json")


def run_agent(
    session: Session,
    ticket: Ticket,
    llm: Any,
    embedder: Embedder,
    settings: Settings | None = None,
    now: datetime | None = None,
) -> Run:
    """Run the agent on a stored ticket, update the ticket, and save the run."""
    settings = settings or get_settings()
    now = now or datetime.now(timezone.utc)
    policy = RefundPolicy(settings.refund_limit_mad, settings.refund_window_days)
    language = detect_language(f"{ticket.subject} {ticket.body}")
    start = time.perf_counter()
    run = Run(
        ticket_id=ticket.id,
        provider=settings.llm_provider,
        model=settings.llm_model,
        prompt_version=PROMPT_VERSION,
        decision="escalated",
        input_tokens=0,
        output_tokens=0,
    )

    injection = detect_injection(f"{ticket.subject}\n{ticket.body}")
    if injection.blocked:
        masked_customer = mask_email(ticket.customer_email)
        logger.warning(
            "injection blocked ticket_id=%s customer=%s matches=%s",
            ticket.id,
            masked_customer,
            injection.matches,
        )
        escalate(
            session,
            EscalateInput(
                ticket_id=ticket.id,
                reason=f"prompt injection blocked: {', '.join(injection.matches)}",
                category="suspected_abuse",
            ),
        )
        ticket.status = TicketStatus.escalated
        ticket.intent = "other"
        ticket.language = language
        ticket.draft_reply = _BLOCKED_REPLY.get(language, _BLOCKED_REPLY["en"])
        run.intent = "other"
        run.tool_calls = [
            {
                "tool": "guardrail_injection",
                "args": json.dumps({"matches": injection.matches}),
                "result": {"blocked": True, "matches": injection.matches},
            }
        ]
        run.cost_usd = Decimal("0")
        run.latency_ms = int((time.perf_counter() - start) * 1000)
        session.add(run)
        session.commit()
        return run

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": load_prompt(settings)},
        {
            "role": "user",
            "content": f"Reply language: {language}\nSubject: {ticket.subject}\n"
            + (f"Order ID: {ticket.order_id}\n" if ticket.order_id else "")
            + f"\n{ticket.body}",
        },
    ]
    calls: list[dict[str, Any]] = []
    finish: Finish | None = None
    bad_calls = 0

    try:
        for _ in range(MAX_STEPS):
            response = llm.chat(messages, tool_specs())
            usage = response.get("usage") or {}
            run.input_tokens += usage.get("prompt_tokens", 0)
            run.output_tokens += usage.get("completion_tokens", 0)
            message = response["choices"][0]["message"]
            tool_calls = message.get("tool_calls") or []

            if not tool_calls:  # text only: nudge once, then give up
                bad_calls += 1
                if bad_calls > MAX_BAD_CALLS:
                    raise AgentError("the model answered without calling finish")
                messages.append({"role": "assistant", "content": message.get("content") or ""})
                messages.append(
                    {"role": "user", "content": "Do not answer in text. Call the finish tool now."}
                )
                continue

            messages.append(message)
            for c in tool_calls:
                name, args = c["function"]["name"], c["function"]["arguments"]
                if not isinstance(args, str):  # some servers send an object, not a string
                    args = json.dumps(args)
                try:
                    if name == "issue_refund" and any(
                        prev["tool"] == "issue_refund"
                        and prev["result"].get("status") == "approved"
                        for prev in calls
                    ):
                        raise ValueError(
                            "only one refund may be issued per ticket; escalate instead"
                        )
                    out = call_tool(session, ticket, name, args, now, policy, embedder)
                except (ValueError, KeyError) as exc:  # bad JSON, unknown tool, invalid args
                    bad_calls += 1
                    if bad_calls > MAX_BAD_CALLS:
                        raise AgentError(f"invalid tool call to {name}: {exc}") from exc
                    out = {"error": f"invalid call: {exc}"[:500]}
                calls.append({"tool": name, "args": args[:1000], "result": out})
                if name == "finish" and "error" not in out:
                    finish = Finish(**out)
                messages.append(
                    {"role": "tool", "tool_call_id": c.get("id"), "content": json.dumps(out)[:8000]}
                )
            if finish:
                break
        else:
            raise AgentError(f"no finish after {MAX_STEPS} steps")
    except Exception as exc:  # LLM down, bad output, ...: a human takes over
        session.rollback()
        run.error = mask_emails_in_text(f"{type(exc).__name__}: {exc}")[:1000]
        logger.warning(
            "agent run error ticket_id=%s customer=%s error=%s",
            ticket.id,
            mask_email(ticket.customer_email),
            run.error,
        )

    # Decision rules enforced in code, whatever the model said.
    denied = [c for c in calls if c["tool"] == "issue_refund" and c["result"].get("denials")]
    escalated = any(c["tool"] == "escalate" and "error" not in c["result"] for c in calls)
    decision = finish.decision if finish else "escalated"
    if escalated or (denied and decision == "auto_resolved"):
        decision = "escalated"
    if decision == "escalated" and not escalated:
        if finish is None:
            reason, category = f"agent failed: {run.error}", "tool_failure"
        elif denied:
            denials = denied[-1]["result"]["denials"]
            reason = f"refund denied: {', '.join(denials)}"
            category = DENIAL_CATEGORY.get(denials[0], "other")
        else:
            reason, category = "the agent asked for a human", "other"
        escalate(session, EscalateInput(ticket_id=ticket.id, reason=reason, category=category))

    ticket.status = TicketStatus(decision)
    if finish:
        cleaned_reply, pii_findings = redact_output_pii(
            finish.reply, allowed_email=ticket.customer_email
        )
        if pii_findings:
            logger.warning(
                "output PII redacted ticket_id=%s customer=%s findings=%s",
                ticket.id,
                mask_email(ticket.customer_email),
                pii_findings,
            )
            calls.append(
                {
                    "tool": "guardrail_pii",
                    "args": "{}",
                    "result": {"redacted": pii_findings},
                }
            )
        ticket.intent, ticket.language, ticket.draft_reply = (
            finish.intent,
            language,
            cleaned_reply,
        )
    run.decision = decision
    run.intent = finish.intent if finish else None
    run.tool_calls = calls
    run.cost_usd = cost_usd(run.input_tokens, run.output_tokens, settings)
    run.latency_ms = int((time.perf_counter() - start) * 1000)
    session.add(run)
    session.commit()
    logger.info(
        "agent run completed ticket_id=%s customer=%s decision=%s intent=%s latency_ms=%s",
        ticket.id,
        mask_email(ticket.customer_email),
        run.decision,
        run.intent,
        run.latency_ms,
    )
    return run
