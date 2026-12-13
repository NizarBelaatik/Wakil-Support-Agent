from __future__ import annotations

from collections.abc import Iterator
from decimal import Decimal

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr
from sqlalchemy.orm import Session, sessionmaker

from app.api.main import create_app
from app.api.routes.tickets import get_agent_llm
from app.config import Settings, get_settings
from app.db.models import Escalation, EscalationStatus, Run, Ticket, TicketStatus
from app.db.session import get_session
from tests.conftest import FINISH, OWNER_EMAIL, FakeLLM


@pytest.fixture
def dashboard_client(engine) -> Iterator[TestClient]:
    app = create_app()
    maker = sessionmaker(bind=engine, expire_on_commit=False)

    def override_session() -> Iterator[Session]:
        with maker() as s:
            yield s

    test_settings = Settings(
        app_env="test",
        embedding_provider="hash",
        embedding_dim=256,
        admin_username="admin",
        admin_password=SecretStr("secret-pass"),
    )
    app.dependency_overrides[get_session] = override_session
    app.dependency_overrides[get_settings] = lambda: test_settings
    app.dependency_overrides[get_agent_llm] = lambda: FakeLLM([[("finish", FINISH)]])
    with TestClient(app) as c:
        yield c


def _seed_runs_and_escalation(session: Session) -> tuple[Ticket, Ticket, Escalation]:
    t1 = Ticket(
        subject="Where is my order?",
        body="Checking status",
        customer_email=OWNER_EMAIL,
        order_id="ORD-10001",
        status=TicketStatus.auto_resolved,
        intent="order_status",
        language="en",
        draft_reply="Your order is on the way.",
    )
    t2 = Ticket(
        subject="Refund my damaged lamp",
        body="It is broken, please refund 700 MAD.",
        customer_email=OWNER_EMAIL,
        order_id="ORD-10002",
        status=TicketStatus.escalated,
        intent="refund_request",
        language="en",
        draft_reply="I am escalating this request to a specialist.",
    )
    session.add_all([t1, t2])
    session.commit()

    r1 = Run(
        ticket_id=t1.id,
        provider="ollama",
        model="qwen2.5:7b",
        prompt_version="agent.v2",
        decision="auto_resolved",
        intent="order_status",
        tool_calls=[
            {"tool": "get_order", "args": "{}", "result": {"found": True}},
            {"tool": "finish", "args": "{}", "result": {"decision": "auto_resolved"}},
        ],
        input_tokens=100,
        output_tokens=25,
        cost_usd=Decimal("0.001000"),
        latency_ms=1000,
    )
    r2 = Run(
        ticket_id=t2.id,
        provider="ollama",
        model="qwen2.5:7b",
        prompt_version="agent.v2",
        decision="escalated",
        intent="refund_request",
        tool_calls=[
            {"tool": "issue_refund", "args": "{}", "result": {"error": "invalid call: bad args"}},
            {"tool": "escalate", "args": "{}", "result": {"escalation_id": 1}},
        ],
        input_tokens=200,
        output_tokens=50,
        cost_usd=Decimal("0.003000"),
        latency_ms=3000,
        error="AgentError: tool failed",
    )
    esc = Escalation(
        ticket_id=t2.id,
        reason="refund over limit",
        category="refund_over_limit",
    )
    session.add_all([r1, r2, esc])
    session.commit()
    return t1, t2, esc


def test_metrics_empty(dashboard_client: TestClient):
    res = dashboard_client.get("/metrics")
    assert res.status_code == 200
    body = res.json()
    assert body["total_tickets"] == 0
    assert body["total_runs"] == 0
    assert body["auto_resolved_rate"] == 0.0
    assert body["escalation_rate"] == 0.0
    assert body["failed_tool_calls"] == 0
    assert body["p95_latency_ms"] == 0.0


def test_metrics_and_runs(dashboard_client: TestClient, session: Session):
    t1, t2, _ = _seed_runs_and_escalation(session)

    metrics = dashboard_client.get("/metrics").json()
    assert metrics["total_tickets"] == 2
    assert metrics["total_runs"] == 2
    assert metrics["decisions"] == {"auto_resolved": 1, "escalated": 1, "needs_info": 0}
    assert metrics["auto_resolved_rate"] == 0.5
    assert metrics["escalation_rate"] == 0.5
    assert metrics["failed_tool_calls"] == 1
    assert metrics["failed_runs"] == 1
    assert metrics["total_cost_usd"] == pytest.approx(0.004)
    assert metrics["avg_cost_usd"] == pytest.approx(0.002)
    assert metrics["avg_latency_ms"] == pytest.approx(2000.0)
    assert metrics["p95_latency_ms"] == pytest.approx(2900.0)
    assert metrics["pending_escalations"] == 1
    assert metrics["reviewed_escalations"] == 0

    runs = dashboard_client.get("/runs").json()
    assert [r["ticket_id"] for r in runs] == [t2.id, t1.id]
    assert all(OWNER_EMAIL not in r["masked_customer_email"] for r in runs)
    assert runs[0]["masked_customer_email"].endswith("@example.com")

    esc_runs = dashboard_client.get("/runs", params={"decision": "escalated"}).json()
    assert len(esc_runs) == 1
    assert esc_runs[0]["ticket_id"] == t2.id


def test_admin_auth(dashboard_client: TestClient):
    assert dashboard_client.get("/admin/me").status_code == 401
    bad = dashboard_client.get("/admin/me", auth=("admin", "wrong"))
    assert bad.status_code == 401
    ok = dashboard_client.get("/admin/me", auth=("admin", "secret-pass"))
    assert ok.status_code == 200
    assert ok.json() == {"username": "admin"}


def test_review_queue_approve_edit_reject(dashboard_client: TestClient, session: Session):
    _, t2, esc = _seed_runs_and_escalation(session)

    # Unauthenticated review fails
    unauth = dashboard_client.post(f"/escalations/{esc.id}/review", json={"action": "approve"})
    assert unauth.status_code == 401

    # Edit requires a non-empty final_reply
    missing_reply = dashboard_client.post(
        f"/escalations/{esc.id}/review",
        json={"action": "edit", "final_reply": "   "},
        auth=("admin", "secret-pass"),
    )
    assert missing_reply.status_code == 422

    # Edit succeeds, stores feedback while keeping original draft_reply, and closes the ticket
    edited = dashboard_client.post(
        f"/escalations/{esc.id}/review",
        json={
            "action": "edit",
            "final_reply": "Approved 500 MAD partial refund per §5.2.",
            "note": "Clarified policy section",
        },
        auth=("admin", "secret-pass"),
    )
    assert edited.status_code == 200
    body = edited.json()
    assert body["status"] == "edited"
    assert body["draft_reply"] == "I am escalating this request to a specialist."
    assert body["reviewed_reply"] == "Approved 500 MAD partial refund per §5.2."
    assert body["review_note"] == "Clarified policy section"
    assert body["reviewed_by"] == "admin"
    assert body["ticket_status"] == "closed"
    assert OWNER_EMAIL not in body["masked_customer_email"]

    # Double review is rejected with 409
    again = dashboard_client.post(
        f"/escalations/{esc.id}/review",
        json={"action": "approve"},
        auth=("admin", "secret-pass"),
    )
    assert again.status_code == 409

    # Filtering escalations by status
    assert dashboard_client.get("/escalations", params={"status": "pending"}).json() == []
    assert len(dashboard_client.get("/escalations", params={"status": "edited"}).json()) == 1

    # Approve and reject flows on separate escalations
    esc2 = Escalation(ticket_id=t2.id, reason="second check", category="other")
    esc3 = Escalation(ticket_id=t2.id, reason="spam check", category="suspected_abuse")
    session.add_all([esc2, esc3])
    session.commit()

    app_res = dashboard_client.post(
        f"/escalations/{esc2.id}/review",
        json={"action": "approve"},
        auth=("admin", "secret-pass"),
    )
    assert app_res.status_code == 200
    assert app_res.json()["status"] == EscalationStatus.approved.value
    assert app_res.json()["reviewed_reply"] == "I am escalating this request to a specialist."

    rej_res = dashboard_client.post(
        f"/escalations/{esc3.id}/review",
        json={"action": "reject", "note": "Abusive prompt"},
        auth=("admin", "secret-pass"),
    )
    assert rej_res.status_code == 200
    assert rej_res.json()["status"] == EscalationStatus.rejected.value
    assert rej_res.json()["reviewed_reply"] is None
    assert rej_res.json()["review_note"] == "Abusive prompt"

    assert (
        dashboard_client.post(
            "/escalations/9999/review",
            json={"action": "approve"},
            auth=("admin", "secret-pass"),
        ).status_code
        == 404
    )
