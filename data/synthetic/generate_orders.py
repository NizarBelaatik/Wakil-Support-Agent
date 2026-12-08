"""Write synthetic orders to data/synthetic/output/orders.jsonl.

Usage:
    python data/synthetic/generate_orders.py --n 500 --seed 42
    python data/synthetic/generate_orders.py --reference-date 2026-12-08
"""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

from app.datagen.orders import generate_orders

OUTPUT = Path(__file__).parent / "output" / "orders.jsonl"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reference-date", type=date.fromisoformat, default=None)
    parser.add_argument("--out", type=Path, default=OUTPUT)
    args = parser.parse_args()

    orders = generate_orders(args.n, args.seed, args.reference_date)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as f:
        for order in orders:
            f.write(json.dumps(order, ensure_ascii=False) + "\n")
    print(f"wrote {len(orders)} orders to {args.out}")


if __name__ == "__main__":
    main()
