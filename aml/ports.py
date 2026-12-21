"""Ports (hexagonal architecture). Core logic depends only on these protocols.

Every store method takes ``user_id``: per-user isolation is part of the port contract, so no
adapter can offer a cross-user read even by accident (docs/adr/0004-privacy-and-deletion.md).
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from datetime import datetime
from typing import Protocol

from aml.domain import AuditEvent, Extraction, Memory, Status, Tombstone, TurnInput


class Clock(Protocol):
    def now(self) -> datetime: ...


class Embedder(Protocol):
    dim: int

    def embed(self, text: str) -> list[float]: ...


class Extractor(Protocol):
    """Turns one conversation turn into candidate memories (the LLM-backed write path)."""

    def extract(self, turn: TurnInput, known_slots: Sequence[str]) -> Extraction: ...


class MemoryStore(Protocol):
    def start(self) -> None: ...

    def close(self) -> None: ...

    def add(self, memory: Memory) -> None: ...

    def update(self, memory: Memory) -> None: ...

    def get(self, user_id: str, memory_id: str) -> Memory | None: ...

    def list_memories(self, user_id: str, statuses: Iterable[Status] | None = None) -> list[Memory]: ...

    def find_by_slot(self, user_id: str, slot: str, statuses: Iterable[Status]) -> list[Memory]: ...

    def candidates(
        self,
        user_id: str,
        query_vec: Sequence[float],
        query_terms: Sequence[str],
        limit: int,
        statuses: Iterable[Status],
    ) -> list[Memory]:
        """Candidate generation only (vector top-N union keyword matches). Scoring is in core."""
        ...

    def hard_delete(self, user_id: str, memory_id: str) -> bool: ...

    def add_tombstone(self, tombstone: Tombstone) -> None: ...

    def find_tombstone(self, user_id: str, content_hash: str) -> Tombstone | None:
        """The most recent tombstone with this content hash, if any."""
        ...

    def list_tombstones(self, user_id: str) -> list[Tombstone]: ...

    def append_audit(self, event: AuditEvent) -> None: ...

    def list_audit(self, user_id: str) -> list[AuditEvent]: ...

    def users(self) -> list[str]: ...
