from __future__ import annotations

from dataclasses import dataclass

import pytest

from aml.adapters.embeddings import HashingEmbedder
from aml.adapters.memory_store import InMemoryStore
from aml.clock import FakeClock
from aml.config import Settings
from aml.container import build_service
from aml.llm.fake import RuleBasedExtractor, ScriptedExtractor
from aml.service import MemoryService


@dataclass
class Env:
    service: MemoryService
    clock: FakeClock
    store: InMemoryStore
    extractor: ScriptedExtractor
    settings: Settings


@pytest.fixture
def settings() -> Settings:
    return Settings(_env_file=None)  # type: ignore[call-arg]


@pytest.fixture
def env(settings: Settings) -> Env:
    clock = FakeClock()
    store = InMemoryStore()
    extractor = ScriptedExtractor(fallback=RuleBasedExtractor())
    service = build_service(settings, store, HashingEmbedder(settings.embedding_dim), extractor, clock)
    return Env(service, clock, store, extractor, settings)
