"""Application service: the single entry point used by the API, the tools, the CLI and the evals."""

from __future__ import annotations

from datetime import datetime

import structlog

from aml.core.maintenance import Maintenance
from aml.core.retrieval import Retriever
from aml.core.write import ALL_STATUSES, Auditor, WritePipeline
from aml.domain import (
    AuditEvent,
    CandidateMemory,
    Extraction,
    MaintenanceReport,
    Memory,
    SearchResult,
    Status,
    Tombstone,
    TurnInput,
    WriteOutcome,
)
from aml.observability import EXTRACTIONS, SEARCH_TOKENS, SEARCHES
from aml.ports import Clock, Extractor, MemoryStore

log = structlog.get_logger(__name__)


class MemoryService:
    def __init__(self, store: MemoryStore, extractor: Extractor, retriever: Retriever,
                 writer: WritePipeline, maintenance: Maintenance, auditor: Auditor, clock: Clock) -> None:
        self.store = store
        self.extractor = extractor
        self.retriever = retriever
        self.writer = writer
        self.maintenance = maintenance
        self._audit = auditor
        self.clock = clock

    # --- write path ---------------------------------------------------------------------
    def remember_turn(self, turn: TurnInput) -> list[WriteOutcome]:
        """Run after every conversation turn: extract candidates, then apply update logic."""
        slots = sorted({m.slot for m in self.store.list_memories(turn.user_id, [Status.ACTIVE]) if m.slot})
        try:
            extraction = self.extractor.extract(turn, slots)
            EXTRACTIONS.labels(provider=type(self.extractor).__name__, outcome="ok").inc()
        except Exception:
            EXTRACTIONS.labels(provider=type(self.extractor).__name__, outcome="error").inc()
            raise
        return self.apply_extraction(turn.user_id, extraction, session_id=turn.session_id,
                                     observed_at=turn.observed_at)

    def apply_extraction(self, user_id: str, extraction: Extraction, *, session_id: str | None = None,
                         observed_at: datetime | None = None, actor: str = "extractor") -> list[WriteOutcome]:
        outcomes: list[WriteOutcome] = []
        for req in extraction.forget:  # forget first: "forget X, I now live in Y" keeps Y
            best = self.best_forget_match(user_id, req.query) if req.query else None
            outcomes.append(self.writer.apply_forget(user_id, req, best, actor=actor))
        for cand in extraction.memories:
            outcomes.append(self.writer.save(user_id, cand, source="extracted", session_id=session_id,
                                             actor=actor, observed_at=observed_at))
        return outcomes

    def save(self, user_id: str, cand: CandidateMemory, *, source: str = "tool",
             actor: str = "assistant") -> WriteOutcome:
        return self.writer.save(user_id, cand, source=source, actor=actor)

    # --- read path ----------------------------------------------------------------------
    def search(self, user_id: str, query: str, *, include_history: bool | None = None,
               top_k: int | None = None, token_budget: int | None = None,
               actor: str = "assistant") -> SearchResult:
        now = self.clock.now()
        result = self.retriever.search(user_id, query, now, include_history, top_k, token_budget)
        for item in result.items:  # access tracking feeds effective importance
            m = item.memory
            m.access_count += 1
            m.last_accessed_at = now
            self.store.update(m)
        self._audit.log(user_id, "memory.read", actor, ids=[i.memory.id for i in result.items])
        SEARCHES.labels(found=str(result.found).lower()).inc()
        SEARCH_TOKENS.observe(result.tokens)
        return result

    def list_memories(self, user_id: str, include_inactive: bool = True) -> list[Memory]:
        statuses = ALL_STATUSES if include_inactive else (Status.ACTIVE,)
        return self.store.list_memories(user_id, statuses)

    def history(self, user_id: str, memory_id: str) -> list[Memory]:
        m = self.store.get(user_id, memory_id)
        if m is None:
            return []
        return sorted(self.writer.chain(user_id, m), key=lambda x: x.valid_from)

    # --- privacy ------------------------------------------------------------------------
    def forget(self, user_id: str, *, memory_id: str | None = None, query: str | None = None,
               actor: str = "user") -> list[str]:
        if memory_id:
            return self.writer.forget_memory(user_id, memory_id, reason="user_request", actor=actor)
        if query:
            best = self.best_forget_match(user_id, query)
            if best is not None:
                return self.writer.forget_memory(user_id, best.id, reason="user_request", actor=actor)
        return []

    FORGET_MIN_MATCH = 0.6

    def best_forget_match(self, user_id: str, query: str) -> Memory | None:
        """Deletion needs a much stronger match than retrieval: "forget my sister's name" must not
        delete "User's name is Saket" just because both mention a name."""
        scored, _ = self.retriever.score(user_id, query, self.clock.now(), include_history=True)
        strong = [s for s in scored if max(s.components["keyword"], s.components["vector"]) >= self.FORGET_MIN_MATCH]
        return strong[0].memory if strong else None

    def delete_memory(self, user_id: str, memory_id: str, actor: str = "user") -> list[str]:
        """Hard delete one memory row (not its history), e.g. from the memory listing UI."""
        return self.writer.hard_delete(user_id, [memory_id], reason="user_delete", actor=actor)

    def purge_user(self, user_id: str, actor: str = "user") -> int:
        ids = [m.id for m in self.store.list_memories(user_id, ALL_STATUSES)]
        deleted = self.writer.hard_delete(user_id, ids, reason="user_purge", actor=actor)
        self._audit.log(user_id, "user.purged", actor, count=len(deleted))
        return len(deleted)

    def audit_log(self, user_id: str) -> list[AuditEvent]:
        return self.store.list_audit(user_id)

    def tombstones(self, user_id: str) -> list[Tombstone]:
        return self.store.list_tombstones(user_id)

    def run_maintenance(self) -> MaintenanceReport:
        return self.maintenance.run()
