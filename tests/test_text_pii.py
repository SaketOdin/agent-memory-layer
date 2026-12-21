from aml.pii import detect_pii
from aml.text import estimate_tokens, stem, terms


def test_stem_conflates_inflections():
    assert stem("lives") == stem("lived") == stem("living") == stem("live")
    assert stem("allergies") == stem("allergy")
    assert stem("savings") == stem("saving")


def test_terms_drop_stopwords_and_dedupe():
    assert terms("Where do I live? I live!") == ["liv"]


def test_estimate_tokens():
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcdefgh") == 2


def _luhn_number() -> str:
    # Build a Luhn-valid 16-digit test number at runtime (no card-like literal in the repo).
    body = [4] + [1] * 14
    total = 0
    for i, d in enumerate(reversed(body)):
        d2 = d * 2 if i % 2 == 0 else d
        total += d2 - 9 if d2 > 9 else d2
    check = (10 - total % 10) % 10
    return "".join(map(str, body + [check]))


def test_detect_pii_tags():
    assert "email" in detect_pii("reach me at someone@example.org")
    assert "phone" in detect_pii("call 98200 11111")
    assert "health" in detect_pii("I was diagnosed with asthma")
    tags = detect_pii(f"card {_luhn_number()}")
    assert "credit_card" in tags and "phone" not in tags
    assert detect_pii("I like hiking") == []
