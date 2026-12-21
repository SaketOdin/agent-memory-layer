"""Domain model. Pure data: no I/O, no framework imports beyond pydantic.

Two memory kinds (see docs/adr/0001-memory-model.md):

* **semantic** - durable facts about the user ("lives in Bangalore", "prefers window seats").
  Optionally keyed by a ``slot`` (``home_city``) so that a newer value *supersedes* the old one.
* **episodic** - things that happened at a point in time ("had a job interview at Acme").
  They decay: unless reinforced they lose importance and are eventually archived.

A memory is never edited in place when its value changes. The old row is marked
``superseded`` with ``valid_to`` set and a pointer to its successor (docs/adr/0002).
"""

from __future__ import annotations

import hashlib
import uuid
from datetime import datetime
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, Field


class MemoryKind(StrEnum):
    SEMANTIC = "semantic"
    EPISODIC = "episodic"


class Category(StrEnum):
    FACT = "fact"
    PREFERENCE = "preference"
    EVENT = "event"
    RELATIONSHIP = "relationship"


class Status(StrEnum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"  # replaced by a newer value; kept as history
    ARCHIVED = "archived"  # decayed below the forgetting threshold; not retrieved by default


def new_id() -> str:
    return uuid.uuid4().hex


def normalize(value: str) -> str:
    return " ".join(value.lower().split())


class Memory(BaseModel):
    id: str = Field(default_factory=new_id)
    user_id: str
    text: str
    kind: MemoryKind
    category: Category
    slot: str | None = None
    value: str | None = None
    importance: float = 0.5
    pii_tags: list[str] = Field(default_factory=list)
    status: Status = Status.ACTIVE
    created_at: datetime
    valid_from: datetime
    valid_to: datetime | None = None
    last_seen_at: datetime
    last_accessed_at: datetime | None = None
    access_count: int = 0
    reinforcement: int = 0
    supersedes: str | None = None
    superseded_by: str | None = None
    source: str = "extracted"
    session_id: str | None = None
    embedding: list[float] = Field(default_factory=list, repr=False)

    def content_hash(self) -> str:
        return content_hash(self.slot, self.value, self.text)

    @property
    def search_text(self) -> str:
        return search_text(self.text, self.slot)

    def public(self) -> dict[str, Any]:
        """User-facing view (no embedding)."""
        return self.model_dump(mode="json", exclude={"embedding"})


def search_text(text: str, slot: str | None) -> str:
    """What retrieval indexes: the sentence plus the slot's words ("diet", "job title"), so
    "what's my diet?" finds "User is vegan." even though the sentence never says "diet"."""
    return f"{text} {slot.replace('_', ' ')}" if slot else text


def content_hash(slot: str | None, value: str | None, text: str) -> str:
    """Stable fingerprint used by tombstones to stop deleted memories being re-learned."""
    basis = f"{slot}={normalize(value)}" if slot and value else normalize(text)
    return hashlib.sha256(basis.encode()).hexdigest()


class CandidateMemory(BaseModel):
    """What the extractor proposes. The write pipeline decides what actually gets stored."""

    text: str
    kind: MemoryKind = MemoryKind.SEMANTIC
    category: Category = Category.FACT
    slot: str | None = None
    value: str | None = None
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    pii_tags: list[str] = Field(default_factory=list)


class ForgetRequest(BaseModel):
    """The user asked (in conversation) to forget something."""

    slot: str | None = None
    query: str | None = None


class Extraction(BaseModel):
    memories: list[CandidateMemory] = Field(default_factory=list)
    forget: list[ForgetRequest] = Field(default_factory=list)


class TurnInput(BaseModel):
    user_id: str
    session_id: str
    user_text: str
    assistant_text: str = ""
    observed_at: datetime | None = None  # when the turn happened; None = now (live traffic)


WriteAction = Literal[
    "created", "reinforced", "superseded", "skipped_tombstone", "blocked_pii", "forgotten", "noop"
]


class WriteOutcome(BaseModel):
    action: WriteAction
    memory_id: str | None = None
    replaced_ids: list[str] = Field(default_factory=list)
    detail: str = ""


class ScoredMemory(BaseModel):
    memory: Memory
    score: float
    components: dict[str, float]


class SearchResult(BaseModel):
    items: list[ScoredMemory]
    context: str
    tokens: int
    found: bool
    temporal: bool = False


class Tombstone(BaseModel):
    user_id: str
    memory_id: str
    content_hash: str
    deleted_at: datetime
    reason: str


class AuditEvent(BaseModel):
    id: str = Field(default_factory=new_id)
    user_id: str
    action: str
    memory_id: str | None = None
    actor: str
    at: datetime
    detail: dict[str, Any] = Field(default_factory=dict)


class MaintenanceReport(BaseModel):
    users: int = 0
    archived: int = 0
    deleted_retention: int = 0
