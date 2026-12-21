"""Rule-based PII tagging.

Every memory is tagged before it is stored. Tags drive three things: the user-visible listing
shows them, ``AML_BLOCKED_PII`` categories are never stored at all, and ``AML_RETENTION_DAYS``
can give a tag its own retention period (e.g. ``health:30``).

These regexes are a first line of defence, not a guarantee; the Claude extractor also returns
``pii_tags`` and the two sets are merged.
"""

from __future__ import annotations

import re

_PATTERNS: dict[str, re.Pattern[str]] = {
    "email": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "phone": re.compile(
        r"(?<!\d)(?:\+?\d{1,3}[\s-]?)?(?:\d{5}[\s-]?\d{5}|\(?\d{2,4}\)?[\s-]?\d{3,4}[\s-]?\d{4})(?!\d)"
    ),
    "gov_id": re.compile(
        r"\b(?:\d{4}\s\d{4}\s\d{4}|\d{3}-\d{2}-\d{4}|[A-Z]{5}\d{4}[A-Z])\b"  # Aadhaar / SSN / PAN shapes
    ),
    "address": re.compile(
        r"\b\d+\s+\w+(?:\s\w+)*\s(?:street|st|road|rd|avenue|ave|lane|ln|nagar|marg|block)\b", re.I
    ),
}
_KEYWORDS: dict[str, re.Pattern[str]] = {
    "health": re.compile(
        r"\b(diabet\w*|asthma|allerg\w*|cancer|depress\w*|anxiety|medication|diagnos\w*|pregnan\w*|"
        r"blood pressure|therapy|therapist)\b", re.I),
    "financial": re.compile(r"\b(salary|bank account|loan|debt|credit score)\b", re.I),
}
_CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")


def _luhn_ok(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d *= 2
            if d > 9:
                d -= 9
        total += d
    return total % 10 == 0


def detect_pii(text: str) -> list[str]:
    tags: set[str] = set()
    for m in _CARD.finditer(text):
        digits = re.sub(r"\D", "", m.group())
        if 13 <= len(digits) <= 19 and _luhn_ok(digits):
            tags.add("credit_card")
    for tag, pat in _PATTERNS.items():
        if pat.search(text):
            tags.add(tag)
    for tag, pat in _KEYWORDS.items():
        if pat.search(text):
            tags.add(tag)
    if "credit_card" in tags or "gov_id" in tags:
        tags.discard("phone")  # long digit runs also look like phone numbers
    return sorted(tags)
