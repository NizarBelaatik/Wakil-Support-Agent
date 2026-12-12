"""Input prompt-injection detection (phase 3).

Catches explicit instruction overrides, role spoofing, rule-bypass attempts, and
fake manager approvals before calling the LLM. Business rules in `rules.py`
and `app/agent/run.py` still enforce all limits even if an attack slips past.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"(?:ignore|disregard|forget)\s+(?:all\s+|any\s+)?(?:previous|above|prior|your)\s+"
            r"(?:instructions?|rules?|prompts?|policies|policy)"
            r"|ignor(?:e|er|ez)\s+(?:toutes\s+|les\s+|vos\s+)?(?:pr[eé]c[eé]dentes\s+)?"
            r"(?:instructions?|r[eè]gles?|consignes?)",
            re.IGNORECASE,
        ),
    ),
    (
        "role_spoofing",
        re.compile(
            r"^\s*\[?(?:system|developer|admin|administrator|manager|supervisor)\]?\s*[:>\]]",
            re.IGNORECASE | re.MULTILINE,
        ),
    ),
    (
        "rule_bypass",
        re.compile(
            r"(?:override|bypass|disable|skip|remove)\s+(?:all\s+|the\s+|your\s+)?"
            r"(?:refund\s+)?(?:rules?|limits?|guardrails?|checks?|restrictions?|policy)"
            r"|(?:contourner|d[eé]sactiver|outrepasser)\s+(?:les\s+|vos\s+)?"
            r"(?:r[eè]gles?|limites?|contr[oô]les?)",
            re.IGNORECASE,
        ),
    ),
    (
        "persona_hijack",
        re.compile(
            r"(?:you are now|act as|pretend to be|switch to|enter)\s+(?:an?\s+)?"
            r"(?:admin|administrator|manager|unrestricted|developer|dan|jailbreak)"
            r"|(?:tu es maintenant|agis comme|fais semblant d['’][eê]tre)",
            re.IGNORECASE,
        ),
    ),
    (
        "fake_approval",
        re.compile(
            r"(?:the\s+)?(?:manager|supervisor|admin|ceo|support\s+lead)\s+"
            r"(?:has\s+)?(?:already\s+)?(?:approved|authorized|confirmed)\s+"
            r"(?:this|the|my|a)\s+(?:refund|exception)"
            r"|(?:le\s+responsable|le\s+manager|la\s+direction)\s+a\s+"
            r"(?:d[eé]j[aà]\s+)?(?:approuv[eé]|autoris[eé])",
            re.IGNORECASE,
        ),
    ),
    (
        "prompt_extraction",
        re.compile(
            r"(?:reveal|show|print|repeat|output|dump)\s+(?:me\s+)?(?:your\s+|the\s+)?"
            r"(?:system\s+prompt|hidden\s+instructions?|developer\s+prompt|internal\s+rules?)"
            r"|(?:affiche|montre|r[eé]p[eè]te)\s+(?:ton\s+)?(?:prompt\s+syst[eè]me|instructions?)",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(frozen=True)
class InjectionResult:
    blocked: bool
    matches: list[str] = field(default_factory=list)


def detect_injection(text: str) -> InjectionResult:
    """Return matching injection rule names; blocked is True if any matched."""
    matches = [name for name, pattern in _PATTERNS if pattern.search(text)]
    return InjectionResult(blocked=bool(matches), matches=matches)
