"""Create tables, load synthetic orders, and index the policy documents.

Usage (with the DB running: docker compose up -d db):
    python scripts/seed_db.py                    # generate 500 orders if none on disk
    python scripts/seed_db.py --reset            # drop and recreate all tables first
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from decimal import Decimal
from pathlib import Path

from sqlalchemy import delete
from sqlalchemy.orm import Session

from app.config import ROOT_DIR, get_settings
from app.db.base import Base
from app.db.models import Order, OrderStatus
from app.db.session import get_engine, init_db
from app.rag.chunking import load_policy_chunks
from app.rag.embeddings import get_embedder
from app.rag.store import index_chunks

ORDERS_FILE = ROOT_DIR / "data" / "synthetic" / "output" / "orders.jsonl"


def load_orders(path: Path) -> list[Order]:
    if not path.exists():
        from app.datagen.orders import generate_orders

        rows = generate_orders()
    else:
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    return [
        Order(
            order_id=r["order_id"],
            customer_name=r["customer_name"],
            customer_email=r["customer_email"],
            status=OrderStatus(r["status"]),
            created_at=datetime.fromisoformat(r["created_at"]),
            delivered_at=datetime.fromisoformat(r["delivered_at"]) if r["delivered_at"] else None,
            total_amount_mad=Decimal(r["total_amount_mad"]),
            refunded_amount_mad=Decimal(r["refunded_amount_mad"]),
            items=r["items"],
        )
        for r in rows
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reset", action="store_true", help="drop all tables first")
    args = parser.parse_args()

    settings = get_settings()
    engine = get_engine()
    if args.reset:
        import app.db.models  # noqa: F401

        Base.metadata.drop_all(engine)
    init_db(engine)

    with Session(engine) as session:
        session.execute(delete(Order))
        orders = load_orders(ORDERS_FILE)
        session.add_all(orders)
        session.commit()
        print(f"loaded {len(orders)} orders")

        chunks = load_policy_chunks(settings.policies_dir)
        count = index_chunks(session, get_embedder(settings), chunks)
        print(f"indexed {count} policy chunks with the '{settings.embedding_provider}' embedder")


if __name__ == "__main__":
    main()
