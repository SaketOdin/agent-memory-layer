"""Systems under test: the memory layer and three baselines, behind one small interface.

Every system sees the same turns and the same probes. ``context()`` returns the items that would
be placed in the model's context for the probe question, most relevant (or newest) first, plus
the estimated token cost of that context.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from typing import Protocol

from aml.adapters.embeddings import HashingEmbedder, cosine
from aml.adapters.memory_store import InMemoryStore
from aml.clock import FakeClock
from aml.config import Settings
from aml.container import build_service
from aml.domain import TurnInput
from aml.llm import prompts
from aml.llm.fake import ScriptedExtractor
from aml.text import estimate_tokens
from aml.tools import MemoryTools
from evals.scenarios import Probe, TurnSpec


def day_to_dt(day: int) -> datetime:
    return datetime(2026, 1, 1, 9, 0, tzinfo=UTC) + timedelta(days=day)


class System(Protocol):
    name: str

    def begin_session(self, user_id: str, day: int) -> None: ...

    def ingest(self, user_id: str, session_id: str, turn: TurnSpec, day: int) -> None: ...

    def end_session(self, user_id: str) -> None: ...

    def context(self, probe: Probe, day: int) -> tuple[list[str], int, bool]:
        """(items, estimated tokens, tool_call_rejected)"""
        ...


class NoMemory:
    name = "no-memory"

    def begin_session(self, user_id: str, day: int) -> None:
        return None

    def ingest(self, user_id: str, session_id: str, turn: TurnSpec, day: int) -> None:
        return None

    def end_session(self, user_id: str) -> None:
        return None

    def context(self, probe: Probe, day: int) -> tuple[list[str], int, bool]:
        return [], 0, False


class FullHistory:
    """Every past user turn of this user, newest first (a generous ordering for the reader)."""

    name = "full-history"

    def __init__(self) -> None:
        self.turns: dict[str, list[tuple[int, str]]] = {}

    def begin_session(self, user_id: str, day: int) -> None:
        return None

    def ingest(self, user_id: str, session_id: str, turn: TurnSpec, day: int) -> None:
        self.turns.setdefault(user_id, []).append((day, turn.text))

    def end_session(self, user_id: str) -> None:
        return None

    def context(self, probe: Probe, day: int) -> tuple[list[str], int, bool]:
        items = [f"[{day_to_dt(d).date()}] user: {t}" for d, t in reversed(self.turns.get(probe.user_id, []))]
        return items, estimate_tokens("\n".join(items)), False


class NaiveVector:
    """Raw turns embedded as-is, top-k cosine per user. No supersede, no forgetting, no decay."""

    name = "naive-vector"

    def __init__(self, top_k: int = 5, dim: int = 256) -> None:
        self.embedder = HashingEmbedder(dim)
        self.top_k = top_k
        self.rows: dict[str, list[tuple[int, str, list[float]]]] = {}

    def begin_session(self, user_id: str, day: int) -> None:
        return None

    def ingest(self, user_id: str, session_id: str, turn: TurnSpec, day: int) -> None:
        self.rows.setdefault(user_id, []).append((day, turn.text, self.embedder.embed(turn.text)))

    def end_session(self, user_id: str) -> None:
        return None

    def context(self, probe: Probe, day: int) -> tuple[list[str], int, bool]:
        q = self.embedder.embed(probe.question)
        rows = sorted(self.rows.get(probe.user_id, []), key=lambda r: cosine(q, r[2]), reverse=True)
        items = [f"[{day_to_dt(d).date()}] user: {t}" for d, t, _ in rows[: self.top_k]]
        return items, estimate_tokens("\n".join(items)), False


class MemoryLayer:
    """The real service (in-memory store) with the scripted extractor standing in for Claude."""

    name = "memory-layer"

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings(_env_file=None)  # type: ignore[call-arg]
        self.clock = FakeClock(day_to_dt(0))
        self.extractor = ScriptedExtractor()
        self.store = InMemoryStore()
        self.service = build_service(self.settings, self.store, HashingEmbedder(self.settings.embedding_dim),
                                     self.extractor, self.clock)
        self.write_calls = 0
        self.write_input_tokens = 0
        self.write_system_tokens = 0
        self.write_output_tokens = 0

    def begin_session(self, user_id: str, day: int) -> None:
        self.clock.set(day_to_dt(day))

    def ingest(self, user_id: str, session_id: str, turn: TurnSpec, day: int) -> None:
        self.extractor.add(turn.text, turn.extraction)
        t = TurnInput(user_id=user_id, session_id=session_id, user_text=turn.text,
                      observed_at=day_to_dt(turn.observed_day) if turn.observed_day is not None else None)
        slots = sorted({m.slot for m in self.store.list_memories(user_id) if m.slot})
        self.write_calls += 1
        self.write_system_tokens += estimate_tokens(prompts.EXTRACT_SYSTEM)
        self.write_input_tokens += estimate_tokens(prompts.render_extract_prompt(t, slots))
        self.write_output_tokens += estimate_tokens(turn.extraction.model_dump_json())
        self.service.remember_turn(t)
        if turn.tool_forget:
            MemoryTools(self.service, user_id).execute("forget", {"memory_id": "", "query": turn.tool_forget})

    def end_session(self, user_id: str) -> None:
        self.service.run_maintenance()

    def context(self, probe: Probe, day: int) -> tuple[list[str], int, bool]:
        self.clock.set(day_to_dt(day))
        tools = MemoryTools(self.service, probe.user_id)
        args: dict[str, object] = {"query": probe.question, "include_history": False}
        if probe.tool_extra:
            args.update(probe.tool_extra)
        content, is_error = tools.execute("search_memory", args)
        if is_error:
            return [], estimate_tokens(content), True
        data = json.loads(content)
        items = []
        for m in data["memories"]:
            span = f"{m['valid_from']} to {m['valid_to']}" if m["valid_to"] else f"since {m['valid_from']}"
            items.append(f"({m['category']}, {m['status']}, {span}) {m['text']}")
        return items, estimate_tokens(content), False


def make_systems() -> list[System]:
    return [MemoryLayer(), NoMemory(), FullHistory(), NaiveVector()]
