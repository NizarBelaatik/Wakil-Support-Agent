"""PII helpers: email masking for logs and output PII redaction."""

from __future__ import annotations

import re

_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_CARD_RE = re.compile(r"\b(?:\d[ -]?){13,19}\b")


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


def redact_emails(text: str, allowed_email: str | None = None) -> tuple[str, int]:
    """Mask emails in `text` unless they match `allowed_email`. Returns (text, masked_count)."""
    count = 0

    def _replace(match: re.Match[str]) -> str:
        nonlocal count
        found = match.group(0)
        if allowed_email and same_email(found, allowed_email):
            return found
        count += 1
        return mask_email(found)

    return _EMAIL_RE.sub(_replace, text), count


def mask_emails_in_text(text: str) -> str:
    """Mask every email address appearing in free-form text (e.g. log or error strings)."""
    return redact_emails(text, allowed_email=None)[0]


def redact_output_pii(text: str, allowed_email: str | None = None) -> tuple[str, list[str]]:
    """Scrub leaked emails (other than the ticket owner) and payment card numbers from replies."""
    findings: list[str] = []
    cleaned, email_count = redact_emails(text, allowed_email=allowed_email)
    if email_count:
        findings.append("foreign_email")

    card_found = False

    def _replace_card(match: re.Match[str]) -> str:
        nonlocal card_found
        digits = re.sub(r"\D", "", match.group(0))
        if 13 <= len(digits) <= 19:
            card_found = True
            return "[redacted-card]"
        return match.group(0)

    cleaned = _CARD_RE.sub(_replace_card, cleaned)
    if card_found:
        findings.append("payment_card")
    return cleaned, findings
