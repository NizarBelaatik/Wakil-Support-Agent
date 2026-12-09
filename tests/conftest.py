from __future__ import annotations

import json
import os
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest

# Keep tests offline and independent of any local .env.
os.environ.setdefault("APP_ENV", "test")
os.environ["EMBEDDING_PROVIDER"] = "hash"
os.environ["EMBEDDING_DIM"] = "256"

from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import Session, sessionmaker  # noqa: E402
from sqlalchemy.pool import StaticPool  # noqa: E402

from app.api.main import create_app  # noqa: E402
from app.api.routes.tickets import get_agent_llm  # noqa: E402
from app.config import get_settings  # noqa: E402
from app.db.models import Order, OrderStatus, Ticket  # noqa: E402
from app.db.session import get_session, init_db  # noqa: E402
from app.guardrails.rules import RefundPolicy  # noqa: E402
from app.rag.embeddings import HashEmbedder  # noqa: E402

NOW = datetime(2026, 12, 8, 12, 0, tzinfo=timezone.utc)
OWNER_EMAIL = "salma.idrissi@example.com"
FINISH = {
    "intent": "order_status",
    "language": "en",
    "decision": "auto_resolved",
    "reply": "Your order was delivered.",
}


class FakeLLM:
    """Stands in for app.agent.llm.LLM. Each step is a list of (tool, args) calls,
    a plain string (a text-only answer), or an exception to raise."""

    def __init__(self, steps: list) -> None:
        self.steps = list(steps)
        self.requests: list[list[dict]] = []

    def chat(self, messages: list[dict], tools: list[dict]) -> dict:
        self.requests.append(list(messages))
        step = self.steps.pop(0)
        if isinstance(step, Exception):
            raise step
        message = {"role": "assistant", "content": step if isinstance(step, str) else None}
        if not isinstance(step, str):
            message["tool_calls"] = [
                {
                    "id": f"call_{i}",
                    "type": "function",
                    "function": {
                        "name": name,
                        "arguments": args if isinstance(args, str) else json.dumps(args),
                    },
                }
                for i, (name, args) in enumerate(step)
            ]
        usage = {"prompt_tokens": 100, "completion_tokens": 20}
        return {"choices": [{"message": message}], "usage": usage}


@pytest.fixture
def now() -> datetime:
    return NOW


@pytest.fixture
def policy() -> RefundPolicy:
    return RefundPolicy(limit_mad=Decimal("500"), window_days=14)


@pytest.fixture
def embedder() -> HashEmbedder:
    return HashEmbedder(get_settings().embedding_dim)


@pytest.fixture
def engine():
    engine = create_engine(
        "sqlite+pysqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    init_db(engine)
    yield engine
    engine.dispose()


@pytest.fixture
def session(engine) -> Iterator[Session]:
    with sessionmaker(bind=engine, expire_on_commit=False)() as s:
        yield s


def make_order(order_id: str = "ORD-10001", **overrides) -> Order:
    fields = {
        "order_id": order_id,
        "customer_name": "Salma Idrissi",
        "customer_email": OWNER_EMAIL,
        "status": OrderStatus.delivered,
        "created_at": NOW - timedelta(days=8),
        "delivered_at": NOW - timedelta(days=5),
        "total_amount_mad": Decimal("429.00"),
        "refunded_amount_mad": Decimal("0.00"),
        "items": [
            {"sku": "SKU-1002", "name": "Ceramic tagine pot", "qty": 1, "unit_price_mad": "249.00"},
            {"sku": "SKU-1003", "name": "Mint tea set", "qty": 1, "unit_price_mad": "180.00"},
        ],
    }
    fields.update(overrides)
    return Order(**fields)


@pytest.fixture
def order(session: Session) -> Order:
    o = make_order()
    session.add(o)
    session.commit()
    return o


@pytest.fixture
def ticket(session: Session) -> Ticket:
    t = Ticket(subject="Broken pot", body="My tagine arrived cracked.", customer_email=OWNER_EMAIL)
    session.add(t)
    session.commit()
    return t


@pytest.fixture
def client(engine) -> Iterator[TestClient]:
    app = create_app()
    maker = sessionmaker(bind=engine, expire_on_commit=False)

    def override() -> Iterator[Session]:
        with maker() as s:
            yield s

    app.dependency_overrides[get_session] = override
    app.dependency_overrides[get_agent_llm] = lambda: FakeLLM([[("finish", FINISH)]])
    with TestClient(app) as c:
        yield c
