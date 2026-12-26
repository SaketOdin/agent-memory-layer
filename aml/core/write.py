"""Write path: candidate -> PII policy -> tombstone check -> dedupe / supersede -> store.

Update rules (docs/adr/0002-supersede-not-overwrite.md):

* **Slotted** candidate (``slot="home_city"``):
  same normalized value as the active memory  -> *reinforce* it (no new row);
  different value                             -> new memory *supersedes* the active one(s):
  the old row keeps its text, gets ``status=superseded``, ``valid_to=now`` and
  ``superseded_by=<new id>``; the new row records ``supersedes=<old id>``.
* **Unslotted** candidate: if an active memory of the same category has cosine >=
  ``dedupe_threshold`` and the candidate adds no word, number or negation to it, it is
  reinforced instead of duplicated. Otherwise the new text is stored: a duplicate row is cheaper
  than losing a changed fact.
* Deleted content leaves a tombstone (hash only). A candidate whose content matches a tombstone
  and was *observed before the deletion* (a replayed transcript, a backfill, an assistant reply
  still quoting it) is dropped, so deleted facts cannot be resurrected. Something the user says
  again after the deletion is new information and is stored.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any

import structlog

from aml.adapters.embeddings import cosine
from aml.domain import (
    AuditEvent,
    CandidateMemory,
    ForgetRequest,
    Memory,
    Status,
    Tombstone,
    WriteAction,
    WriteOutcome,
    content_hash,
    normalize,
    search_text,
)
from aml.observability import MEMORY_WRITES
from aml.pii import detect_pii
from aml.ports import Clock, Embedder, MemoryStore
from aml.text import adds_information, terms

log = structlog.get_logger(__name__)

ALL_STATUSES = (Status.ACTIVE, Status.SUPERSEDED, Status.ARCHIVED)


@dataclass(frozen=True)
class WriteConfig:
    dedupe_threshold: float = 0.88
    blocked_pii: frozenset[str] = frozenset({"credit_card", "gov_id"})


class Auditor:
    def __init__(self, store: MemoryStore, clock: Clock) -> None:
        self._store = store
        self._clock = clock

    def log(self, user_id: str, action: str, actor: str, memory_id: str | None = None, **detail: Any) -> None:
        self._store.append_audit(AuditEvent(
            user_id=user_id, action=action, memory_id=memory_id, actor=actor, at=self._clock.now(),
            detail=detail,
        ))


class WritePipeline:
    def __init__(self, store: MemoryStore, embedder: Embedder, clock: Clock, auditor: Auditor,
                 cfg: WriteConfig) -> None:
        self._store = store
        self._embedder = embedder
        self._clock = clock
        self._audit = auditor
        self.cfg = cfg

    # --- save ---------------------------------------------------------------------------
    def save(self, user_id: str, cand: CandidateMemory, *, source: str = "extracted",
             session_id: str | None = None, actor: str = "system",
             observed_at: datetime | None = None) -> WriteOutcome:
        now = self._clock.now()
        observed = observed_at or now
        tags = sorted(set(cand.pii_tags) | set(detect_pii(cand.text)) | set(detect_pii(cand.value or "")))
        blocked = sorted(set(tags) & self.cfg.blocked_pii)
        if blocked:
            # Only tag names are logged/audited, never the content.
            self._audit.log(user_id, "memory.blocked", actor, tags=blocked)
            MEMORY_WRITES.labels(action="blocked_pii").inc()
            return WriteOutcome(action="blocked_pii", detail=",".join(blocked))

        chash = content_hash(cand.slot, cand.value, cand.text)
        tomb = self._store.find_tombstone(user_id, chash)
        if tomb is not None and observed <= tomb.deleted_at:
            MEMORY_WRITES.labels(action="skipped_tombstone").inc()
            self._audit.log(user_id, "memory.resurrection_blocked", actor, content_hash=chash)
            return WriteOutcome(action="skipped_tombstone")

        embedding = self._embedder.embed(search_text(cand.text, cand.slot))
        replaced: list[Memory] = []
        if cand.slot:
            actives = self._store.find_by_slot(user_id, cand.slot, [Status.ACTIVE])
            same = [a for a in actives if cand.value and a.value and normalize(a.value) == normalize(cand.value)]
            if same:
                return self._reinforce(same[0], cand, now, actor)
            replaced = actives
        else:
            pool = self._store.candidates(user_id, embedding, terms(search_text(cand.text, cand.slot)), 10,
                                          [Status.ACTIVE, Status.ARCHIVED])  # a re-mention revives archived
            for other in pool:
                if (other.category == cand.category
                        and cosine(embedding, other.embedding) >= self.cfg.dedupe_threshold
                        and not adds_information(cand.text, other.text)):
                    return self._reinforce(other, cand, now, actor)

        mem = Memory(
            user_id=user_id, text=cand.text, kind=cand.kind, category=cand.category, slot=cand.slot,
            value=cand.value, importance=cand.importance, pii_tags=tags, created_at=now, valid_from=now,
            last_seen_at=now, source=source, session_id=session_id, embedding=embedding,
            supersedes=replaced[-1].id if replaced else None,
        )
        self._store.add(mem)
        for old in replaced:
            old.status = Status.SUPERSEDED
            old.valid_to = now
            old.superseded_by = mem.id
            self._store.update(old)
            self._audit.log(user_id, "memory.superseded", actor, old.id, superseded_by=mem.id, slot=cand.slot)
        action: WriteAction = "superseded" if replaced else "created"
        self._audit.log(user_id, "memory.created", actor, mem.id, source=source, category=str(mem.category),
                        kind=str(mem.kind), pii_tags=tags)
        MEMORY_WRITES.labels(action=action).inc()
        log.info("memory_write", user_id=user_id, action=action, memory_id=mem.id, slot=cand.slot)
        return WriteOutcome(action=action, memory_id=mem.id, replaced_ids=[o.id for o in replaced])

    def _reinforce(self, existing: Memory, cand: CandidateMemory, now: datetime, actor: str) -> WriteOutcome:
        existing.reinforcement += 1
        existing.importance = min(1.0, max(existing.importance, cand.importance) + 0.02)
        existing.last_seen_at = now
        if existing.status is Status.ARCHIVED:
            existing.status = Status.ACTIVE
        self._store.update(existing)
        self._audit.log(existing.user_id, "memory.reinforced", actor, existing.id)
        MEMORY_WRITES.labels(action="reinforced").inc()
        return WriteOutcome(action="reinforced", memory_id=existing.id)

    # --- delete -------------------------------------------------------------------------
    def chain(self, user_id: str, memory: Memory) -> list[Memory]:
        """The memory plus every version of the same fact (supersede links and same slot)."""
        everything = {m.id: m for m in self._store.list_memories(user_id, ALL_STATUSES)}
        out: dict[str, Memory] = {memory.id: memory}
        frontier = [memory]
        while frontier:
            m = frontier.pop()
            linked = [everything.get(i) for i in (m.supersedes, m.superseded_by) if i]
            if m.slot:
                linked += [o for o in everything.values() if o.slot == m.slot]
            for o in linked:
                if o is not None and o.id not in out:
                    out[o.id] = o
                    frontier.append(o)
        return list(out.values())

    def hard_delete(self, user_id: str, memory_ids: list[str], *, reason: str, actor: str) -> list[str]:
        """Physically delete rows; leave a tombstone (hash, no content) and an audit entry."""
        deleted: list[str] = []
        now = self._clock.now()
        for mid in memory_ids:
            m = self._store.get(user_id, mid)
            if m is None:
                continue
            if self._store.hard_delete(user_id, mid):
                chash = m.content_hash()
                self._store.add_tombstone(Tombstone(user_id=user_id, memory_id=mid, content_hash=chash,
                                                    deleted_at=now, reason=reason))
                self._audit.log(user_id, "memory.deleted", actor, mid, reason=reason, content_hash=chash)
                deleted.append(mid)
        if deleted:
            MEMORY_WRITES.labels(action="deleted").inc(len(deleted))
        return deleted

    def forget_by_slot(self, user_id: str, slot: str, *, reason: str, actor: str) -> list[str]:
        ids = [m.id for m in self._store.find_by_slot(user_id, slot, ALL_STATUSES)]
        return self.hard_delete(user_id, ids, reason=reason, actor=actor)

    def forget_memory(self, user_id: str, memory_id: str, *, reason: str, actor: str) -> list[str]:
        m = self._store.get(user_id, memory_id)
        if m is None:
            return []
        return self.hard_delete(user_id, [o.id for o in self.chain(user_id, m)], reason=reason, actor=actor)

    def apply_forget(self, user_id: str, req: ForgetRequest, best_match: Memory | None, *,
                     actor: str) -> WriteOutcome:
        if req.slot:
            ids = self.forget_by_slot(user_id, req.slot, reason="user_request", actor=actor)
            if ids:
                return WriteOutcome(action="forgotten", replaced_ids=ids)
        if best_match is not None:
            ids = self.forget_memory(user_id, best_match.id, reason="user_request", actor=actor)
            return WriteOutcome(action="forgotten", replaced_ids=ids)
        return WriteOutcome(action="noop", detail="nothing matched the forget request")
