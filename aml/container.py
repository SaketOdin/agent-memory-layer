"""Composition root: the only place that knows which adapter implements which port."""

from __future__ import annotations

from dataclasses import dataclass

from aml.adapters.embeddings import FastEmbedEmbedder, HashingEmbedder
from aml.adapters.memory_store import InMemoryStore
from aml.adapters.pg_store import PostgresStore
from aml.chat import Assistant
from aml.clock import SystemClock
from aml.config import Settings
from aml.core.maintenance import Maintenance, RetentionPolicy
from aml.core.retrieval import RetrievalConfig, Retriever
from aml.core.write import Auditor, WriteConfig, WritePipeline
from aml.llm.claude import ClaudeAssistant, ClaudeExtractor
from aml.llm.fake import FakeAssistant, RuleBasedExtractor
from aml.ports import Clock, Embedder, Extractor, MemoryStore
from aml.service import MemoryService


@dataclass
class Container:
    settings: Settings
    store: MemoryStore
    service: MemoryService
    assistant: Assistant
    clock: Clock

    def start(self) -> None:
        self.store.start()

    def close(self) -> None:
        self.store.close()


def retrieval_config(s: Settings) -> RetrievalConfig:
    return RetrievalConfig(
        w_vector=s.w_vector, w_keyword=s.w_keyword, w_recency=s.w_recency, w_importance=s.w_importance,
        min_relevance=s.min_relevance, recency_half_life_days=s.recency_half_life_days,
        history_boost=s.history_boost, candidate_pool=s.candidate_pool, top_k=s.top_k,
        token_budget=s.token_budget, episodic_half_life_days=s.episodic_half_life_days,
    )


def build_service(s: Settings, store: MemoryStore, embedder: Embedder, extractor: Extractor,
                  clock: Clock) -> MemoryService:
    auditor = Auditor(store, clock)
    writer = WritePipeline(store, embedder, clock, auditor,
                           WriteConfig(s.dedupe_threshold, frozenset(s.blocked_pii_tags())))
    maintenance = Maintenance(store, writer, auditor, clock, RetentionPolicy(
        dict(s.retention_days), s.forget_threshold, s.episodic_half_life_days))
    return MemoryService(store, extractor, Retriever(store, embedder, retrieval_config(s)), writer,
                         maintenance, auditor, clock)


def build_container(
    settings: Settings,
    *,
    store: MemoryStore | None = None,
    extractor: Extractor | None = None,
    assistant: Assistant | None = None,
    clock: Clock | None = None,
) -> Container:
    s = settings
    clock = clock or SystemClock()
    embedder: Embedder = (
        FastEmbedEmbedder(s.embedding_model, s.embedding_dim) if s.embedding_provider == "fastembed"
        else HashingEmbedder(s.embedding_dim)
    )
    if store is None:
        store = PostgresStore(s.database_url, s.embedding_dim) if s.store == "postgres" else InMemoryStore()
    if extractor is None:
        extractor = (
            ClaudeExtractor(s.claude_model, s.claude_extract_effort, s.claude_max_tokens, s.claude_fallbacks)
            if s.llm_provider == "claude" else RuleBasedExtractor()
        )
    if assistant is None:
        assistant = (
            ClaudeAssistant(s.claude_model, s.claude_chat_effort, s.claude_max_tokens, s.max_tool_steps,
                            s.claude_fallbacks)
            if s.llm_provider == "claude" else FakeAssistant()
        )
    service = build_service(s, store, embedder, extractor, clock)
    return Container(settings=s, store=store, service=service, assistant=assistant, clock=clock)
