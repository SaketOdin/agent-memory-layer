"""Optional loader + retrieval check for the public LoCoMo dataset (Maharana et al., 2024).

Not downloaded in CI and not committed (check the dataset's license before redistributing).
Fetch it yourself, e.g.::

    curl -L -o evals/data/locomo10.json \\
      https://raw.githubusercontent.com/snap-research/locomo/main/data/locomo10.json
    python -m evals.locomo evals/data/locomo10.json --samples 1 --max-questions 100

Offline there is no extractor for free-form dialogue, so the memory layer runs in *raw-turn* mode:
every dialogue turn is stored as an episodic memory (``"Speaker: text"``) at its session's date.
That exercises hybrid retrieval, recency and the token budget, not extraction or supersede logic.

Metric: **evidence recall** - the share of questions (categories 1-4) for which every evidence
turn listed by the dataset appears in the retrieved context. Category 5 (adversarial, unanswerable)
is skipped. This is a retrieval metric; answer accuracy needs a real LLM and was not run.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from aml.adapters.embeddings import HashingEmbedder, cosine
from aml.adapters.memory_store import InMemoryStore
from aml.clock import FakeClock
from aml.config import Settings
from aml.container import build_service
from aml.domain import CandidateMemory, Category, Extraction, MemoryKind
from aml.llm.fake import ScriptedExtractor
from aml.observability import quiet_logging
from aml.text import estimate_tokens

_DATE = re.compile(r"(\d{1,2}):(\d{2})\s*([ap]m)\s+on\s+(\d{1,2})\s+(\w+),?\s+(\d{4})", re.I)


@dataclass
class Turn:
    dia_id: str
    speaker: str
    text: str


@dataclass
class LocomoSession:
    when: datetime
    turns: list[Turn]


@dataclass
class LocomoSample:
    sample_id: str
    sessions: list[LocomoSession]
    qa: list[dict[str, Any]] = field(default_factory=list)


def parse_date(raw: str) -> datetime:
    m = _DATE.search(raw)
    if not m:
        raise ValueError(f"unrecognised LoCoMo date: {raw!r}")
    hour, minute, ampm, day, month, year = m.groups()
    h = int(hour) % 12 + (12 if ampm.lower() == "pm" else 0)
    parsed = datetime.strptime(f"{day} {month} {year}", "%d %B %Y")
    return parsed.replace(hour=h, minute=int(minute), tzinfo=UTC)


def load(path: str | Path) -> list[LocomoSample]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    samples: list[LocomoSample] = []
    for raw in data:
        conv = raw["conversation"]
        idx = sorted(int(k.split("_")[1]) for k in conv if re.fullmatch(r"session_\d+", k))
        sessions = [
            LocomoSession(parse_date(conv[f"session_{i}_date_time"]),
                          [Turn(t["dia_id"], t["speaker"], t.get("text", "")) for t in conv[f"session_{i}"]])
            for i in idx
        ]
        samples.append(LocomoSample(str(raw.get("sample_id", len(samples))), sessions, list(raw.get("qa", []))))
    return samples


def evaluate(samples: list[LocomoSample], max_questions: int, top_k: int = 10,
             token_budget: int = 800) -> dict[str, Any]:
    settings = Settings(_env_file=None, top_k=top_k, token_budget=token_budget)  # type: ignore[call-arg]
    stats: dict[str, dict[str, float]] = {n: {"hits": 0, "tokens": 0} for n in
                                          ("memory-layer(raw)", "naive-vector", "full-history")}
    asked = 0
    for sample in samples:
        user = f"locomo-{sample.sample_id}"
        clock = FakeClock(sample.sessions[0].when)
        extractor = ScriptedExtractor()
        service = build_service(settings, InMemoryStore(), HashingEmbedder(settings.embedding_dim), extractor, clock)
        embedder = HashingEmbedder(settings.embedding_dim)
        text_of: dict[str, str] = {}
        rows: list[tuple[str, list[float]]] = []
        history: list[str] = []
        for sess in sample.sessions:
            clock.set(sess.when)
            for t in sess.turns:
                line = f"{t.speaker}: {t.text}"
                text_of[t.dia_id] = line
                rows.append((line, embedder.embed(line)))
                history.append(f"[{sess.when.date()}] {line}")
                cand = CandidateMemory(text=line, kind=MemoryKind.EPISODIC, category=Category.EVENT, importance=0.5)
                service.apply_extraction(user, Extraction(memories=[cand]), session_id=sample.sample_id)
        clock.advance(days=1)
        full_tokens = estimate_tokens("\n".join(history))
        for qa in sample.qa:
            if asked >= max_questions:
                break
            if qa.get("category") == 5 or not qa.get("evidence"):
                continue
            needed = [text_of[e] for e in qa["evidence"] if e in text_of]
            if not needed:
                continue
            asked += 1
            res = service.search(user, qa["question"])
            stats["memory-layer(raw)"]["hits"] += all(n in res.context for n in needed)
            stats["memory-layer(raw)"]["tokens"] += res.tokens
            q = embedder.embed(qa["question"])
            top = [r[0] for r in sorted(rows, key=lambda r: cosine(q, r[1]), reverse=True)[:top_k]]
            stats["naive-vector"]["hits"] += all(n in top for n in needed)
            stats["naive-vector"]["tokens"] += estimate_tokens("\n".join(top))
            stats["full-history"]["hits"] += 1
            stats["full-history"]["tokens"] += full_tokens
    return {
        "questions": asked, "samples": len(samples), "top_k": top_k, "token_budget": token_budget,
        "systems": {n: {"evidence_recall": round(s["hits"] / asked, 4) if asked else 0.0,
                        "avg_context_tokens": round(s["tokens"] / asked, 1) if asked else 0.0}
                    for n, s in stats.items()},
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--samples", type=int, default=1)
    ap.add_argument("--max-questions", type=int, default=100)
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--token-budget", type=int, default=800)
    args = ap.parse_args(argv)
    quiet_logging()
    samples = load(args.path)[: args.samples]
    print(json.dumps(evaluate(samples, args.max_questions, args.top_k, args.token_budget), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
