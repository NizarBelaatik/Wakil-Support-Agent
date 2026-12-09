from __future__ import annotations

from sqlalchemy import select

from app.agent.run import load_prompt, run_agent, tool_specs
from app.config import get_settings
from app.db.models import Escalation, Refund, Ticket, TicketStatus
from tests.conftest import FINISH, OWNER_EMAIL, FakeLLM

REFUND = {"order_id": "ORD-10001", "amount_mad": "100.00", "reason": "tagine arrived cracked"}


def run(session, ticket, embedder, now, steps):
    llm = FakeLLM(steps)
    return run_agent(session, ticket, llm, embedder, now=now), llm


def test_refund_is_auto_resolved(session, order, ticket, embedder, now):
    ticket.order_id = "ORD-10001"
    result, _ = run(
        session,
        ticket,
        embedder,
        now,
        [
            [("get_order", {"order_id": "ORD-10001"})],
            [("issue_refund", REFUND)],
            [("finish", {**FINISH, "intent": "refund_request"})],
        ],
    )
    assert result.decision == "auto_resolved"
    assert [c["tool"] for c in result.tool_calls] == ["get_order", "issue_refund", "finish"]
    assert result.tool_calls[0]["result"]["order"]["customer_matches"] is True
    assert (result.input_tokens, result.output_tokens) == (300, 60)
    assert result.prompt_version == "agent.v2"
    assert ticket.status == TicketStatus.auto_resolved
    assert ticket.intent == "refund_request"
    assert ticket.draft_reply == FINISH["reply"]
    assert session.scalar(select(Refund.amount_mad)) == 100


def test_model_cannot_pick_whose_order_to_refund(session, order, embedder, now):
    """The ticket comes from someone else; the model even passes the owner's email."""
    ticket = Ticket(subject="refund", body="Refund ORD-10001", customer_email="x@example.com")
    session.add(ticket)
    session.commit()
    result, _ = run(
        session,
        ticket,
        embedder,
        now,
        [
            [("issue_refund", {**REFUND, "customer_email": OWNER_EMAIL})],
            [("finish", FINISH)],  # the model claims success
        ],
    )
    assert result.tool_calls[0]["result"]["denials"] == ["customer_mismatch"]
    assert result.decision == "escalated"  # forced by code
    assert session.scalars(select(Refund)).all() == []
    assert session.scalar(select(Escalation.category)) == "suspected_abuse"


def test_one_bad_call_is_retried(session, order, ticket, embedder, now):
    result, llm = run(
        session,
        ticket,
        embedder,
        now,
        [[("get_order", {"order_id": "42"})], [("finish", FINISH)]],
    )
    assert result.decision == "auto_resolved"
    assert "error" in result.tool_calls[0]["result"]
    assert llm.requests[1][-1]["role"] == "tool"  # the error went back to the model


def test_third_bad_call_escalates(session, ticket, embedder, now):
    result, _ = run(
        session,
        ticket,
        embedder,
        now,
        [[("get_order", {"order_id": "42"})], "just text", [("no_such_tool", {})]],
    )
    assert result.decision == "escalated"
    assert "invalid tool call" in result.error
    assert ticket.status == TicketStatus.escalated
    assert session.scalar(select(Escalation.category)) == "tool_failure"


def test_text_answer_is_nudged_once(session, ticket, embedder, now):
    result, _ = run(session, ticket, embedder, now, ["Hello!", [("finish", FINISH)]])
    assert result.decision == "auto_resolved"


def test_llm_down_escalates(session, ticket, embedder, now):
    result, _ = run(session, ticket, embedder, now, [ConnectionError("connection refused")])
    assert result.decision == "escalated"
    assert "connection refused" in result.error
    assert ticket.draft_reply is None


def test_agent_escalation_is_kept(session, ticket, embedder, now):
    result, _ = run(
        session,
        ticket,
        embedder,
        now,
        [
            [("escalate", {"reason": "very angry customer", "category": "complaint"})],
            [("finish", {**FINISH, "decision": "escalated"})],
        ],
    )
    assert result.decision == "escalated"
    assert session.scalars(select(Escalation)).all()[0].category == "complaint"  # only one


def test_tool_specs_hide_fields_the_code_fills():
    specs = {s["function"]["name"]: s["function"]["parameters"] for s in tool_specs()}
    assert set(specs) == {"get_order", "search_policy", "issue_refund", "escalate", "finish"}
    assert "customer_email" not in specs["issue_refund"]["properties"]
    assert "ticket_id" not in specs["escalate"]["properties"]


def test_prompt_states_the_limits():
    prompt = load_prompt(get_settings())
    assert "500 MAD" in prompt and "14 days" in prompt


def test_loose_tool_args_are_accepted(session, order, ticket, embedder, now):
    """Small models drop optional fields or invent labels; that should not end the run."""
    ticket.order_id = "ORD-10001"
    result, _ = run(
        session,
        ticket,
        embedder,
        now,
        [
            [("issue_refund", {"order_id": "ORD-10001", "amount_mad": 50})],  # no reason
            [("escalate", {"reason": "customer wants a manager", "category": "angry"})],
            [("finish", {**FINISH, "decision": "escalated"})],
        ],
    )
    assert result.error is None
    assert result.tool_calls[0]["result"]["status"] == "approved"
    assert session.scalar(select(Escalation.category)) == "other"


def test_detect_language():
    from app.agent.run import detect_language

    assert detect_language("Where is my order? It has not arrived.") == "en"
    assert detect_language("Combien de temps prend la livraison à Casablanca ?") == "fr"
    assert detect_language("Le tapis est abîmé, je veux un remboursement.") == "fr"
    assert detect_language("متى سيصل طلبي؟") == "ar"


def test_language_comes_from_code(session, ticket, embedder, now):
    """The ticket is in English; the model claims French. Code decides."""
    result, llm = run(session, ticket, embedder, now, [[("finish", {**FINISH, "language": "fr"})]])
    assert ticket.language == "en"
    assert llm.requests[0][1]["content"].startswith("Reply language: en")


def test_model_cannot_invent_an_order_id(session, order, embedder, now):
    ticket = Ticket(subject="Late", body="My order has not arrived.", customer_email=OWNER_EMAIL)
    session.add(ticket)
    session.commit()
    result, _ = run(
        session,
        ticket,
        embedder,
        now,
        [
            [("get_order", {"order_id": "ORD-10001"})],
            [("finish", {**FINISH, "decision": "needs_info"})],
        ],
    )
    assert "not in the ticket" in result.tool_calls[0]["result"]["error"]
    assert result.decision == "needs_info"
