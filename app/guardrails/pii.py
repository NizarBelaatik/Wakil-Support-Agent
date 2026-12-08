"""PII helpers. Logs may hold a ticket ID and a masked email, nothing more."""

from __future__ import annotations


def mask_email(email: str) -> str:
    """`john.doe@example.com` -> `j******e@example.com`."""
    local, sep, domain = email.partition("@")
    if not sep:
        return "***"
    if len(local) <= 2:
        return f"{local[:1]}*@{domain}"
    masked = local[0] + "*" * (len(local) - 2) + local[-1]
    return f"{masked}@{domain}"


def same_email(a: str | None, b: str | None) -> bool:
    if not a or not b:
        return False
    return a.strip().lower() == b.strip().lower()
