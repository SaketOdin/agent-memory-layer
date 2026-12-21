"""Hybrid retrieval: vector + keyword + recency + importance, packed into a token budget.

    score = w_v * cosine + w_k * keyword_coverage + w_r * recency + w_i * effective_importance

* The store only generates candidates; scoring lives here so in-memory and Postgres rank the same.
* ``relevance`` (the vector/keyword part alone) must clear ``min_relevance``. Recency and
  importance can reorder relevant memories but can never make an irrelevant one appear: that
  is what lets the assistant *abstain* when nothing relevant is stored.
* Superseded versions are only considered for temporal queries ("before", "used to", "when
  did ..."), and get ``history_boost`` when the query asks about the past.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from datetime import datetime

from aml.adapters.embeddings import cosine
from aml.domain import Memory, MemoryKind, ScoredMemory, SearchResult, Status
from aml.ports import Embedder, MemoryStore
from aml.text import estimate_tokens, terms

_PAST = re.compile(r"\b(before|previous(ly)?|used to|earlier|former(ly)?|originally|prior)\b", re.I)
_TEMPORAL = re.compile(r"\b(when|since|history|changed?|until|how long|ago)\b", re.I)


@dataclass(frozen=True)
class RetrievalConfig:
    w_vector: float = 0.45
    w_keyword: float = 0.30
    w_recency: float = 0.10
    w_importance: float = 0.15
    min_relevance: float = 0.12
    recency_half_life_days: float = 30.0
    history_boost: float = 0.15
    candidate_pool: int = 40
    top_k: int = 8
    token_budget: int = 300
    episodic_half_life_days: float = 45.0


def temporal_intent(query: str) -> tuple[bool, bool]:
    """Returns (wants_history, asks_about_past)."""
    past = bool(_PAST.search(query))
    return past or bool(_TEMPORAL.search(query)), past


def _age_days(now: datetime, then: datetime) -> float:
    return max(0.0, (now - then).total_seconds() / 86400.0)


def effective_importance(m: Memory, now: datetime, episodic_half_life_days: float) -> float:
    """Episodic memories decay exponentially unless reinforced or accessed; semantic ones don't."""
    base = m.importance
    if m.kind is MemoryKind.EPISODIC:
        base *= 0.5 ** (_age_days(now, m.last_seen_at) / episodic_half_life_days)
    bonus = 0.05 * min(m.reinforcement, 4) + 0.02 * min(m.access_count, 5)
    return min(1.0, base + bonus)


def keyword_coverage(query_terms: list[str], memory_text: str) -> float:
    if not query_terms:
        return 0.0
    doc = set(terms(memory_text))
    return sum(1 for t in query_terms if t in doc) / len(query_terms)


def render(m: Memory) -> str:
    since = m.valid_from.date().isoformat()
    if m.status is Status.SUPERSEDED and m.valid_to is not None:
        when = f"{since} to {m.valid_to.date().isoformat()}, superseded"
    else:
        when = f"since {since}" if m.kind is MemoryKind.SEMANTIC else f"on {since}"
    return f"- [{m.id[:8]}] ({m.category}, {when}) {m.text}"


def order_versions_for_past(scored: list[ScoredMemory]) -> list[ScoredMemory]:
    """For "before / previously" questions, the answer is the *previous* version of a fact, so
    within each slot the most recently superseded version goes first, then older ones, then the
    current value. Each slot group keeps the position of its best-scoring member."""
    groups: dict[str, list[ScoredMemory]] = {}
    order: list[str] = []
    for s in scored:
        key = f"slot:{s.memory.slot}" if s.memory.slot else f"id:{s.memory.id}"
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(s)

    def version_key(s: ScoredMemory) -> tuple[int, float]:
        m = s.memory
        if m.status is Status.SUPERSEDED and m.valid_to is not None:
            return (0, -m.valid_to.timestamp())
        return (1, 0.0)

    return [s for key in order for s in sorted(groups[key], key=version_key)]


class Retriever:
    def __init__(self, store: MemoryStore, embedder: Embedder, cfg: RetrievalConfig) -> None:
        self._store = store
        self._embedder = embedder
        self.cfg = cfg

    def score(self, user_id: str, query: str, now: datetime,
              include_history: bool | None = None) -> tuple[list[ScoredMemory], bool]:
        cfg = self.cfg
        wants_history, past = temporal_intent(query)
        if include_history is not None:
            wants_history = include_history or wants_history
        statuses = [Status.ACTIVE, Status.SUPERSEDED] if wants_history else [Status.ACTIVE]
        q_terms = terms(query)
        q_vec = self._embedder.embed(query)
        pool = self._store.candidates(user_id, q_vec, q_terms, cfg.candidate_pool, statuses)

        rel_weight = cfg.w_vector + cfg.w_keyword
        scored: list[ScoredMemory] = []
        for m in pool:
            if m.user_id != user_id:  # defence in depth: adapters already filter
                continue
            vec = max(0.0, cosine(q_vec, m.embedding))
            kw = keyword_coverage(q_terms, m.search_text)
            relevance = (cfg.w_vector * vec + cfg.w_keyword * kw) / rel_weight
            if relevance < cfg.min_relevance:
                continue
            recency = math.exp(-math.log(2) * _age_days(now, m.last_seen_at) / cfg.recency_half_life_days)
            imp = effective_importance(m, now, cfg.episodic_half_life_days)
            total = cfg.w_vector * vec + cfg.w_keyword * kw + cfg.w_recency * recency + cfg.w_importance * imp
            if m.status is Status.SUPERSEDED and past:
                total += cfg.history_boost
            scored.append(ScoredMemory(
                memory=m, score=round(total, 6),
                components={"vector": round(vec, 4), "keyword": round(kw, 4), "recency": round(recency, 4),
                            "importance": round(imp, 4), "relevance": round(relevance, 4)},
            ))
        scored.sort(key=lambda s: (s.score, s.memory.last_seen_at), reverse=True)
        if past:
            scored = order_versions_for_past(scored)
        return scored, wants_history

    def search(self, user_id: str, query: str, now: datetime, include_history: bool | None = None,
               top_k: int | None = None, token_budget: int | None = None) -> SearchResult:
        scored, temporal = self.score(user_id, query, now, include_history)
        k = top_k or self.cfg.top_k
        budget = token_budget or self.cfg.token_budget
        picked: list[ScoredMemory] = []
        lines: list[str] = []
        used = 0
        for s in scored[:k]:
            line = render(s.memory)
            cost = estimate_tokens(line + "\n")
            if used + cost > budget:
                if not picked:  # the single best memory is returned even if it alone exceeds the budget
                    picked.append(s)
                    lines.append(line)
                    used += cost
                break
            picked.append(s)
            lines.append(line)
            used += cost
        context = "\n".join(lines)
        return SearchResult(items=picked, context=context, tokens=estimate_tokens(context) if context else 0,
                            found=bool(picked), temporal=temporal)
