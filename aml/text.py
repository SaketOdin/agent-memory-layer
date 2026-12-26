"""Tiny, dependency-free text utilities shared by retrieval, embeddings and the eval reader."""

from __future__ import annotations

import math
import re

_WORD = re.compile(r"[a-z0-9]+")

_STOP_TEXT = """a an and are as at be been but by can could did do does doing for from had has have he her
hers him his how i if in into is it its me my mine myself no not now of on or our ours she so than that
the their them then there these they this those to too up us was we were what when where which while who
whom why will with would you your yours yourself about again all am any just know remember tell said say
should some such very okay ok please hey hi hello really"""
STOPWORDS = frozenset(_STOP_TEXT.split())

_SUFFIXES = ("ingly", "edly", "ing", "ied", "ies", "ed", "es", "ly", "s")


def words(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def stem(word: str) -> str:
    """Very light suffix stripping ("lives"/"lived"/"living" -> "liv", "allergies"/"allergy" ->
    "allergy"). Applied up to twice so "savings" and "saving" meet. Good enough for short memories."""
    for _ in range(2):
        before = word
        for suf in _SUFFIXES:
            if word.endswith(suf) and len(word) - len(suf) >= 3:
                word = word[: -len(suf)] + ("y" if suf in ("ies", "ied") else "")
                break
        if word == before:
            break
    if len(word) > 3 and word.endswith("e"):
        word = word[:-1]
    return word


def terms(text: str) -> list[str]:
    """Content terms: lowercase, stopwords removed, stemmed, order preserved, de-duplicated."""
    seen: dict[str, None] = {}
    for w in words(text):
        if w in STOPWORDS or len(w) < 2:
            continue
        seen.setdefault(stem(w), None)
    return list(seen)


_NEGATION_TEXT = """no not never none nor neither without cannot cant dont doesnt didnt wont isnt arent wasnt
werent hasnt havent hadnt wouldnt shouldnt couldnt stopped quit former formerly"""
_NEGATIONS = frozenset(_NEGATION_TEXT.split())


def adds_information(new: str, existing: str) -> bool:
    """True when ``new`` says something ``existing`` does not.

    Cosine similarity alone cannot tell: "allergic to peanuts" and "not allergic to peanuts", or
    "25 mg" and "50 mg", are near-identical vectors but opposite facts. Any content word, number
    or negation that is only in the new text counts as new information, and so does a negation that is gone.
    """
    if set(terms(new)) - set(terms(existing)):
        return True

    def digits(text: str) -> set[str]:
        return set(re.findall(r"\d+(?:[.,]\d+)*", text))

    def negations(text: str) -> int:
        return sum(w in _NEGATIONS for w in words(re.sub(r"['\u2019]", "", text)))

    return bool(digits(new) - digits(existing)) or negations(new) != negations(existing)


def estimate_tokens(text: str) -> int:
    """~4 characters per token. A deliberate approximation: the eval reports it as an estimate."""
    return max(1, math.ceil(len(text) / 4)) if text else 0
