"""In-memory ``MemoryStore``: dict-of-dicts keyed by user id, so isolation is structural."""

from __future__ import annotations

import threading
from collections.abc import Iterable, Sequence

from aml.adapters.embeddings import cosine
from aml.domain import AuditEvent, Memory, Status, Tombstone
from aml.text import terms


class InMemoryStore:
    def __init__(self) -> None:
        self._mem: dict[str, dict[str, Memory]] = {}
        self._tomb: dict[str, dict[str, Tombstone]] = {}
        self._audit: dict[str, list[AuditEvent]] = {}
        self._lock = threading.RLock()

    def start(self) -> None:
        return None

    def close(self) -> None:
        return None

    def add(self, memory: Memory) -> None:
        with self._lock:
            self._mem.setdefault(memory.user_id, {})[memory.id] = memory.model_copy(deep=True)

    def update(self, memory: Memory) -> None:
        with self._lock:
            bucket = self._mem.get(memory.user_id, {})
            if memory.id not in bucket:
                raise KeyError(memory.id)
            bucket[memory.id] = memory.model_copy(deep=True)

    def get(self, user_id: str, memory_id: str) -> Memory | None:
        with self._lock:
            m = self._mem.get(user_id, {}).get(memory_id)
            return m.model_copy(deep=True) if m else None

    def list_memories(self, user_id: str, statuses: Iterable[Status] | None = None) -> list[Memory]:
        allowed = set(statuses) if statuses is not None else None
        with self._lock:
            out = [
                m.model_copy(deep=True)
                for m in self._mem.get(user_id, {}).values()
                if allowed is None or m.status in allowed
            ]
        return sorted(out, key=lambda m: m.created_at)

    def find_by_slot(self, user_id: str, slot: str, statuses: Iterable[Status]) -> list[Memory]:
        return [m for m in self.list_memories(user_id, statuses) if m.slot == slot]

    def candidates(
        self,
        user_id: str,
        query_vec: Sequence[float],
        query_terms: Sequence[str],
        limit: int,
        statuses: Iterable[Status],
    ) -> list[Memory]:
        pool = self.list_memories(user_id, statuses)
        by_vec = sorted(pool, key=lambda m: cosine(query_vec, m.embedding), reverse=True)[:limit]
        q = set(query_terms)
        by_kw = [m for m in pool if q & set(terms(m.search_text))][:limit]
        seen: dict[str, Memory] = {m.id: m for m in by_vec}
        for m in by_kw:
            seen.setdefault(m.id, m)
        return list(seen.values())

    def hard_delete(self, user_id: str, memory_id: str) -> bool:
        with self._lock:
            return self._mem.get(user_id, {}).pop(memory_id, None) is not None

    def add_tombstone(self, tombstone: Tombstone) -> None:
        with self._lock:
            self._tomb.setdefault(tombstone.user_id, {})[tombstone.memory_id] = tombstone

    def find_tombstone(self, user_id: str, content_hash: str) -> Tombstone | None:
        with self._lock:
            hits = [t for t in self._tomb.get(user_id, {}).values() if t.content_hash == content_hash]
        return max(hits, key=lambda t: t.deleted_at) if hits else None

    def list_tombstones(self, user_id: str) -> list[Tombstone]:
        with self._lock:
            return sorted(self._tomb.get(user_id, {}).values(), key=lambda t: t.deleted_at)

    def append_audit(self, event: AuditEvent) -> None:
        with self._lock:
            self._audit.setdefault(event.user_id, []).append(event)

    def list_audit(self, user_id: str) -> list[AuditEvent]:
        with self._lock:
            return list(self._audit.get(user_id, []))

    def users(self) -> list[str]:
        with self._lock:
            return sorted(self._mem)
