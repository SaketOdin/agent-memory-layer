"""Deterministic stand-ins for the LLM ports (offline demo, tests, CI benchmark).

* ``RuleBasedExtractor`` - regex patterns for common first-person statements. Deliberately
  simple; it exists so the CLI demo and API work with no API key.
* ``ScriptedExtractor`` - returns pre-written extractions keyed by the exact user text. The
  benchmark uses it so that the *memory layer* (update logic, retrieval, privacy) is what gets
  measured, not extraction quality.
* ``FakeAssistant`` - answers from the top ``search_memory`` hit, or abstains.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from aml.core.retrieval import temporal_intent
from aml.domain import CandidateMemory, Category, Extraction, ForgetRequest, MemoryKind, TurnInput
from aml.text import terms
from aml.tools import MemoryTools

_CUT = re.compile(r"\s+(?:now|last|since|and|but|because|recently|these days|this|next)\b.*$", re.I)


def _clean(value: str) -> str:
    value = _CUT.sub("", value.strip())
    return value.strip(" .,!?;:'\"")


_RELATIONS = "wife|husband|partner|sister|brother|mother|mom|father|dad|son|daughter|friend|manager|boss|dog|cat"

_SLOT_WORDS = {
    "home_city": ("live", "city", "address", "moved", "where i"),
    "employer": ("work", "job", "employer", "company"),
    "phone": ("phone", "number", "mobile"),
    "email": ("email",),
    "diet": ("diet", "vegetarian", "vegan"),
}


def _sentences(text: str) -> list[str]:
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if s.strip()]


class RuleBasedExtractor:
    PATTERNS: list[tuple[re.Pattern[str], str]] = [
        (re.compile(r"\bmy name is (\w+)", re.I), "name"),
        (re.compile(r"\bI(?:'ve| have)? (?:just |recently )?moved to ([A-Z][\w]+(?: [A-Z][\w]+)?)"), "city"),
        (re.compile(r"\bI(?: currently)? live in ([A-Z][\w]+(?: [A-Z][\w]+)?)"), "city"),
        (re.compile(r"\bI(?:'m| am) based in ([A-Z][\w]+(?: [A-Z][\w]+)?)"), "city"),
        (re.compile(r"\bI (?:now )?work (?:at|for) ([A-Z][\w&.]*(?: [A-Z][\w&.]*)*)"), "employer"),
        (re.compile(r"\bI(?:'ve| have)? (?:just )?joined ([A-Z][\w&.]*(?: [A-Z][\w&.]*)*)"), "employer"),
        (re.compile(r"\bI(?:'m| am) (?:a |an )?(vegetarian|vegan|pescatarian)\b", re.I), "diet"),
        (re.compile(rf"\bmy ({_RELATIONS})(?:'s name)? is (?:called |named )?([A-Z]\w+)", re.I), "relation"),
        (re.compile(r"\bmy (?:phone|mobile)(?: number)? is ([+\d][\d \-]{6,}\d)", re.I), "phone"),
        (re.compile(r"\bmy email(?: address)? is (\S+@\S+)", re.I), "email"),
        (re.compile(r"\bI (?:really )?(?:love|like|enjoy|prefer) (.+)", re.I), "like"),
        (re.compile(r"\bI (?:hate|dislike|don't like|do not like|can't stand) (.+)", re.I), "dislike"),
        (re.compile(r"\b(?:today|yesterday|this morning|last night|this week) I (.+)", re.I), "event"),
    ]
    _FORGET = re.compile(r"\b(?:please )?(?:forget|delete|erase)(?: about)? (.+)", re.I)

    def extract(self, turn: TurnInput, known_slots: Sequence[str]) -> Extraction:
        out = Extraction()
        for sent in _sentences(turn.user_text):
            fm = self._FORGET.search(sent)
            if fm:
                query = _clean(fm.group(1))
                low = query.lower()
                slot = next((s for s, kws in _SLOT_WORDS.items() if s in known_slots
                             and any(k in low for k in kws)), None)
                out.forget.append(ForgetRequest(slot=slot, query=query))
                continue
            structured = False
            for pattern, kind in self.PATTERNS:
                if structured and kind in ("like", "dislike", "event"):
                    break  # free-text patterns only when nothing more specific matched
                m = pattern.search(sent)
                cand = self._candidate(kind, m) if m else None
                if cand is not None and all(c.slot != cand.slot or not c.slot for c in out.memories):
                    out.memories.append(cand)
                    structured = True
        return out

    @staticmethod
    def _candidate(kind: str, m: re.Match[str]) -> CandidateMemory | None:
        g = _clean(m.group(1))
        if not g:
            return None
        sem, fact = MemoryKind.SEMANTIC, Category.FACT
        if kind == "name":
            return CandidateMemory(text=f"User's name is {g}.", category=fact, slot="name", value=g,
                                   importance=0.9)
        if kind == "city":
            return CandidateMemory(text=f"User lives in {g}.", category=fact, slot="home_city", value=g,
                                   importance=0.8)
        if kind == "employer":
            return CandidateMemory(text=f"User works at {g}.", category=fact, slot="employer", value=g,
                                   importance=0.7)
        if kind == "diet":
            return CandidateMemory(text=f"User is {g.lower()}.", category=Category.PREFERENCE, slot="diet",
                                   value=g.lower(), importance=0.7)
        if kind == "relation":
            rel, name = g.lower(), _clean(m.group(2))
            return CandidateMemory(text=f"User's {rel} is named {name}.", category=Category.RELATIONSHIP,
                                   slot=f"{rel}_name", value=name, importance=0.8)
        if kind == "phone":
            return CandidateMemory(text=f"User's phone number is {g}.", category=fact, slot="phone", value=g,
                                   importance=0.6, pii_tags=["phone"])
        if kind == "email":
            return CandidateMemory(text=f"User's email is {g}.", category=fact, slot="email", value=g,
                                   importance=0.6, pii_tags=["email"])
        if kind == "like":
            return CandidateMemory(text=f"User likes {g}.", kind=sem, category=Category.PREFERENCE,
                                   importance=0.5)
        if kind == "dislike":
            return CandidateMemory(text=f"User dislikes {g}.", kind=sem, category=Category.PREFERENCE,
                                   importance=0.5)
        if kind == "event":
            return CandidateMemory(text=f"User {g}.", kind=MemoryKind.EPISODIC, category=Category.EVENT,
                                   importance=0.3)
        return None


class ScriptedExtractor:
    """Exact-text lookup with an optional fallback extractor for unscripted turns."""

    def __init__(self, script: Mapping[str, Extraction] | None = None,
                 fallback: RuleBasedExtractor | None = None) -> None:
        self.script: dict[str, Extraction] = dict(script or {})
        self.fallback = fallback
        self.calls = 0

    def add(self, user_text: str, extraction: Extraction) -> None:
        self.script[user_text] = extraction

    def extract(self, turn: TurnInput, known_slots: Sequence[str]) -> Extraction:
        self.calls += 1
        if turn.user_text in self.script:
            return self.script[turn.user_text].model_copy(deep=True)
        return self.fallback.extract(turn, known_slots) if self.fallback else Extraction()


_GENERIC = frozenset(terms("name named called user before previously earlier current currently still "
                           "used originally anymore today"))
_QUESTION = re.compile(r"^(what|where|who|when|which|how|do|does|did|is|are|am|can|could|tell)\b", re.I)


class FakeAssistant:
    """Rule-based assistant used by the offline CLI demo. Uses the same tools Claude would."""

    def respond(self, messages: list[dict[str, Any]], tools: MemoryTools) -> str:
        user_text = str(messages[-1]["content"]).strip()
        low = user_text.lower()
        if re.match(r"^(please )?(forget|delete|erase)\b", low):
            out, _ = tools.execute("forget", {"memory_id": "", "query": user_text})
            n = json.loads(out)["deleted"]
            return f"Done - I deleted {n} memor{'y' if n == 1 else 'ies'}." if n else "I had nothing like that."
        if user_text.endswith("?") or _QUESTION.match(user_text):
            wants_history, _ = temporal_intent(user_text)
            out, _ = tools.execute("search_memory", {"query": user_text, "include_history": wants_history})
            data = json.loads(out)
            # Like a careful model: only answer from a memory that mentions what was asked about.
            focus = [t for t in terms(user_text) if t not in _GENERIC]
            hits = [m for m in data["memories"] if set(focus) <= set(terms(m["text"]))]
            if not data["found"] or not hits:
                return "I don't know - I have nothing about that in memory."
            top = hits[0]
            when = f" (until {top['valid_to']})" if top["valid_to"] else f" (since {top['valid_from']})"
            return f"From memory: {top['text']}{when}"
        if low.startswith("remember that "):
            text = user_text[len("remember that "):].rstrip(".")
            tools.execute("save_memory", {"text": f"User says: {text}.", "category": "fact",
                                          "kind": "semantic", "slot": "", "value": ""})
            return "Saved."
        return "Got it."
