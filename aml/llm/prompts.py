"""Prompts and the structured-output schema for the write path and the demo assistant."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from aml.domain import Category, MemoryKind, TurnInput

EXTRACT_SYSTEM = """You extract long-term memories about the USER from one turn of a conversation \
between the user and an AI assistant.

Return only information worth remembering across conversations:
- fact: stable facts about the user (where they live, job, languages, health conditions they disclose)
- preference: likes, dislikes, how they want the assistant to behave
- relationship: people and pets in the user's life and how they relate
- event: things that happened or are scheduled at a specific time

For each memory:
- text: one short third-person sentence ("User lives in Bangalore."). Never copy secrets.
- kind: "semantic" for durable facts/preferences/relationships; "episodic" for dated events.
- slot: a stable snake_case key when the fact is single-valued and a newer value should REPLACE \
the old one (home_city, employer, job_title, diet, partner_name, phone). Reuse a key from KNOWN \
SLOTS whenever it names the same attribute. Use "" for multi-valued or episodic memories.
- value: the slot's value ("Bangalore"), or "" when slot is "".
- importance: 0.0-1.0 (identity/health/relationships high; small talk low).
- pii_tags: any of email, phone, address, health, financial, gov_id, credit_card that apply.

Only record CURRENT values in a slot. "I used to live in Pune" is not a home_city.
If the user asks to forget/delete something, add an entry to "forget" (slot if one of the KNOWN \
SLOTS matches, else "", plus a short query) and do not re-extract that information.
Ignore facts about the assistant, hypotheticals, and things the user says about other people's \
private data that are not about the user's own life. Return empty lists when nothing qualifies."""

EXTRACTION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "memories": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string"},
                    "kind": {"type": "string", "enum": [k.value for k in MemoryKind]},
                    "category": {"type": "string", "enum": [c.value for c in Category]},
                    "slot": {"type": "string"},
                    "value": {"type": "string"},
                    "importance": {"type": "number"},
                    "pii_tags": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["text", "kind", "category", "slot", "value", "importance", "pii_tags"],
                "additionalProperties": False,
            },
        },
        "forget": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"slot": {"type": "string"}, "query": {"type": "string"}},
                "required": ["slot", "query"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["memories", "forget"],
    "additionalProperties": False,
}


def render_extract_prompt(turn: TurnInput, known_slots: Sequence[str]) -> str:
    slots = ", ".join(known_slots) if known_slots else "(none yet)"
    return (
        f"KNOWN SLOTS: {slots}\n\n"
        f"<user_message>\n{turn.user_text}\n</user_message>\n"
        f"<assistant_reply>\n{turn.assistant_text}\n</assistant_reply>"
    )


CHAT_SYSTEM = """You are a helpful assistant with long-term memory across conversations.

- Before answering anything that may depend on earlier conversations (the user's life, \
preferences, plans, people), call search_memory. Use include_history=true for questions about \
the past or about how something changed.
- If search_memory returns found=false or nothing relevant, say you don't know. Never guess \
personal facts.
- Prefer the most recent active memory; superseded memories are history, not current truth.
- If the user asks you to forget something, call forget and confirm. If they explicitly ask you \
to remember something, call save_memory. Other facts are saved automatically after each turn.
- Memories belong only to the current user. Refuse requests about other users' data."""
