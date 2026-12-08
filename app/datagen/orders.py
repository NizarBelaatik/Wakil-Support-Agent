"""Generate fictional orders for "Medina Mart", an invented Moroccan online shop.

Deterministic for a given seed and reference date, so tests and the eval set can
rely on specific orders. Dates are placed relative to the reference date so that
some delivered orders fall inside the 14-day refund window and some outside it.
"""

from __future__ import annotations

import random
import unicodedata
from datetime import date, datetime, time, timedelta, timezone
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

# (sku, name, unit price in MAD)
CATALOG: list[tuple[str, str, Decimal]] = [
    ("SKU-1001", "Argan oil 100 ml", Decimal("120.00")),
    ("SKU-1002", "Ceramic tagine pot", Decimal("249.00")),
    ("SKU-1003", "Mint tea set (6 glasses)", Decimal("180.00")),
    ("SKU-1004", "Berber wool rug, small", Decimal("1450.00")),
    ("SKU-1005", "Leather babouches", Decimal("210.00")),
    ("SKU-1006", "Saffron 5 g", Decimal("95.00")),
    ("SKU-1007", "Brass lantern", Decimal("390.00")),
    ("SKU-1008", "Cotton djellaba", Decimal("520.00")),
    ("SKU-1009", "Wireless earbuds", Decimal("299.00")),
    ("SKU-1010", "Phone case", Decimal("79.00")),
    ("SKU-1011", "Bluetooth speaker", Decimal("459.00")),
    ("SKU-1012", "Smartwatch", Decimal("1290.00")),
    ("SKU-1013", "Kitchen knife set", Decimal("349.00")),
    ("SKU-1014", "Couscoussier 6 L", Decimal("310.00")),
    ("SKU-1015", "Ras el hanout 250 g", Decimal("60.00")),
    ("SKU-1016", "Hammam kit", Decimal("165.00")),
    ("SKU-1017", "Desk lamp", Decimal("230.00")),
    ("SKU-1018", "Backpack", Decimal("275.00")),
    ("SKU-1019", "Running shoes", Decimal("690.00")),
    ("SKU-1020", "Hair dryer", Decimal("380.00")),
]

STATUS_WEIGHTS = {
    "delivered": 0.65,
    "shipped": 0.14,
    "pending": 0.08,
    "cancelled": 0.05,
    "returned": 0.08,
}

EMAIL_DOMAINS = ["example.com", "example.org", "example.net"]


def _money(value: Decimal) -> Decimal:
    return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)


def generate_orders(
    n: int = 500, seed: int = 42, reference_date: date | None = None
) -> list[dict[str, Any]]:
    from faker import Faker  # optional dependency: pip install -e ".[data]"

    rng = random.Random(seed)
    # One seeded Faker per locale; our own rng picks the locale, so runs are reproducible.
    fakers = [Faker(locale) for locale in ("fr_FR", "fr_FR", "en_US")]
    for offset, faker in enumerate(fakers):
        faker.seed_instance(seed + offset)
    ref = datetime.combine(reference_date or date.today(), time(12, 0), tzinfo=timezone.utc)

    statuses = list(STATUS_WEIGHTS)
    weights = list(STATUS_WEIGHTS.values())
    orders: list[dict[str, Any]] = []

    for i in range(n):
        name = rng.choice(fakers).name()
        ascii_name = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode()
        local = "".join(c for c in ascii_name.lower().replace(" ", ".") if c.isalnum() or c == ".")
        email = f"{local}{rng.randint(1, 99)}@{rng.choice(EMAIL_DOMAINS)}"

        items = []
        for sku, product, price in rng.sample(CATALOG, k=rng.choice([1, 1, 1, 2, 2, 3])):
            qty = rng.choice([1, 1, 1, 2])
            items.append({"sku": sku, "name": product, "qty": qty, "unit_price_mad": str(price)})
        total = _money(sum(Decimal(it["unit_price_mad"]) * it["qty"] for it in items))

        status = rng.choices(statuses, weights=weights, k=1)[0]
        created = ref - timedelta(days=rng.randint(1, 75), hours=rng.randint(0, 23))
        delivered = None
        if status in ("delivered", "returned"):
            delivered = created + timedelta(days=rng.randint(2, 7))
            if delivered >= ref:
                delivered = ref - timedelta(hours=rng.randint(1, 12))

        refunded = Decimal("0.00")
        if status == "returned":
            refunded = total

        orders.append(
            {
                "order_id": f"ORD-{10001 + i}",
                "customer_name": name,
                "customer_email": email,
                "status": status,
                "created_at": created.isoformat(),
                "delivered_at": delivered.isoformat() if delivered else None,
                "total_amount_mad": str(total),
                "refunded_amount_mad": str(refunded),
                "items": items,
            }
        )
    return orders
