"""Runs only against a real Postgres + pgvector (CI service, or docker compose locally).

$env:TEST_DATABASE_URL="postgresql+psycopg://wakil:wakil@localhost:5432/wakil_test"
pytest -m postgres
"""

from __future__ import annotations

import os
from decimal import Decimal

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db.base import Base
from app.db.session import init_db
from app.rag.chunking import load_policy_chunks
from app.rag.store import index_chunks
from app.tools import issue_refund, search_policy
from app.tools.schemas import IssueRefundInput, SearchPolicyInput
from tests.conftest import OWNER_EMAIL, make_order

URL = os.environ.get("TEST_DATABASE_URL")

pytestmark = [
    pytest.mark.postgres,
    pytest.mark.skipif(not URL, reason="TEST_DATABASE_URL not set"),
]


@pytest.fixture
def pg_session():
    engine = create_engine(URL)
    init_db(engine)
    with Session(engine, expire_on_commit=False) as s:
        yield s
    Base.metadata.drop_all(engine)
    engine.dispose()


def test_pgvector_search(pg_session, embedder):
    index_chunks(pg_session, embedder, load_policy_chunks(get_settings().policies_dir))
    out = search_policy(
        pg_session,
        embedder,
        SearchPolicyInput(
            query="can support approve automatic refunds without a manager", lang="en"
        ),
    )
    assert "5.2" in [h.section_id for h in out.hits[:3]]
    assert 0 < out.hits[0].score <= 1


def test_refund_with_row_lock(pg_session, now, policy):
    pg_session.add(make_order())
    pg_session.commit()
    payload = IssueRefundInput(
        order_id="ORD-10001",
        amount_mad=Decimal("100.00"),
        reason="damaged",
        customer_email=OWNER_EMAIL,
    )
    assert issue_refund(pg_session, payload, now, policy).status == "approved"
