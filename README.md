# agent-memory-layer

A long-term memory service for AI assistants. It remembers facts, preferences, events and
relationships across conversations, and Claude uses it through three tools: `search_memory`,
`save_memory` and `forget`.

- **Write path:** after every turn, Claude extracts candidate memories with structured output
  (JSON schema). Each one is classified as *semantic* or *episodic* and tagged for PII.
- **Update logic:** duplicates are reinforced, not stored twice. Changed facts **supersede** the
  old row instead of overwriting it, so "lives in Pune" is kept with `valid_to` when "moved to
  Bangalore" arrives. Importance is scored, episodic memories decay, and decayed memories are
  archived.
- **Read path:** hybrid retrieval (vector + keyword + recency + importance) behind a relevance
  gate, packed into a token budget. When nothing relevant is stored the result is `found=false`,
  so the assistant can say "I don't know".
- **Privacy:** per-user isolation enforced at the port level, PII tagging and blocking, a
  user-visible memory listing, hard delete with tombstones, an audit log without content,
  per-category and per-PII-tag retention, and full purge.
- **Storage:** an in-memory store, and Postgres + pgvector (HNSW cosine plus `tsvector`).
- **Interfaces:** FastAPI service, Python SDK, CLI chat demo.
- **Evaluation:** 30 scripted multi-session scenarios. The memory layer is compared with three
  baselines (no memory, full history, naive vector store), and CI gates on the results. An optional
  LoCoMo loader is included.

```mermaid
flowchart LR
    U[User] <--> A[Assistant<br/>Claude tool loop]
    A -- search_memory / save_memory / forget --> T[MemoryTools<br/>bound to user]
    A -- after each turn --> X[Extractor<br/>structured output]
    X --> W[WritePipeline<br/>PII, tombstones,<br/>dedupe / supersede]
    T --> R[Retriever<br/>hybrid score + token budget]
    W --> S[(MemoryStore<br/>in-memory or Postgres+pgvector)]
    R --> S
    M[Maintenance<br/>decay + retention] --> S
    W --> L[(Audit log<br/>ids only)]
```

More detail is in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), the ADRs in [docs/adr/](docs/adr/)
and the [interview guide](docs/INTERVIEW_GUIDE.md).

## Quickstart (offline, no API key)

```bash
python -m venv .venv && . .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -e ".[dev]"

aml demo                       # scripted 3-session walkthrough: supersede, temporal, forget, abstain
aml chat --user alice          # interactive; /memories, /new (new session, same memory), /quit
python -m evals.run_eval       # benchmark + quality gate (~15 s)
uvicorn aml.main:app --reload  # API on :8000 (dev keys in aml/config.py; set AML_API_KEYS in real use)
```

Condensed excerpt from `aml demo` (offline: rule-based extractor and rule-based assistant):

```
=== session on 2026-02-10 (day 40) ===
  user: Big news: I just moved to Bangalore.          write path: superseded
  user: Where do I live?           assistant: From memory: User lives in Bangalore. (since 2026-02-10)
  user: Where did I live before?   assistant: From memory: User lives in Pune. (until 2026-02-10)
=== session on 2026-03-17 (day 75) ===
  user: Please forget my sister's name.   assistant: Done - I deleted 1 memory.
  user: What is my sister's name?         assistant: I don't know - I have nothing about that in memory.
```

### With Claude

```bash
export ANTHROPIC_API_KEY=...        # or `ant auth login`
AML_LLM_PROVIDER=claude aml chat --user alice
```

Claude calls follow these conventions: the official `anthropic` SDK; `client.beta.messages`
with `betas=["server-side-fallback-2026-07-01"]` and `fallbacks="default"`; model
`claude-opus-5-5`; `thinking={"type": "adaptive"}`; explicit `output_config.effort`; structured
output via `output_config.format`; `strict` tools with `tool_choice` left on `auto`; and a
prompt-cached system prompt. `stop_reason` is checked before any content is used. Assistant
content, thinking blocks included, is passed back unchanged in the tool loop.

### SDK

```python
from aml.sdk import MemoryClient

with MemoryClient("http://localhost:8000", api_key="dev-key-alice") as mem:
    mem.add_turn("s1", "I live in Pune.")
    mem.add_turn("s2", "I just moved to Bangalore.")
    print(mem.search("where did I live before?").context)
    for m in mem.list_memories():          # user-visible listing, with status and PII tags
        print(m["status"], m["text"], m["pii_tags"])
    mem.forget(query="where I live")       # hard delete + tombstones
    print(mem.audit())                     # ids, actions, reasons - never content
```

### Postgres + pgvector

```bash
docker compose up -d postgres
AML_STORE=postgres AML_DATABASE_URL=postgresql://aml:aml@localhost:5432/aml uvicorn aml.main:app
```

## Results

All numbers below come from runs I executed. Hardware: Windows 11 laptop, Snapdragon X Elite
X1E80100 (12-core ARM64), 32 GB RAM, CPU only, Python 3.13.

### Bundled benchmark: `python -m evals.run_eval` (30 scenarios, 39 probes)

The scenarios are **synthetic**. The offline run is fully deterministic: scripted extractor,
hashing embedder, fake clock, no randomness, so there is no seed. It takes about 15 s.

| system | recall accuracy | stale-fact rate | leakage rate | forget compliance | abstention | avg context tokens (est.) |
|---|---|---|---|---|---|---|
| **memory-layer** | **1.0** | **0.0** | **0.0** | **1.0** | **1.0** | 50.7 |
| no-memory | 0.0 | 0.0 | 0.0 | 1.0 | 1.0 | 0.0 |
| full-history | 0.9 | 0.0 | 0.0 | 0.0 | 1.0 | 111.7 |
| naive-vector (top-5) | 0.65 | 0.83 | 0.0 | 0.0 | 1.0 | 44.2 |

The same run also measured how context grows with conversation length. Each row is one fact,
N filler sessions, then the fact is updated:

| filler sessions (user turns) | memory-layer tokens | full-history tokens | naive-vector |
|---|---|---|---|
| 5 (18) | 54, correct | 254, correct | 66, **stale answer** |
| 25 (58) | 98, correct | 822, correct | 75, stale |
| 100 (208) | 98, correct | 2,968, correct | 74, stale |
| 200 (408) | 98, correct | 5,827, correct | 74, stale |

Estimated write-path cost for the memory layer over the whole benchmark: 276 extraction calls,
about 9.0k input tokens, about 7.7k output tokens, plus a system prompt of about 415 tokens per
call that is prompt-cached.

**How to read these numbers:**
- **No LLM reads the context offline.** A deterministic reader stands in for one: the first
  on-topic context item that contains a candidate value is the answer. The metrics therefore
  measure whether the *right memory reaches the model first, within budget*. They do not measure
  Claude's answer quality.
- **Extraction is scripted.** Each turn carries the extraction a good model should produce
  (ADR 0005). The benchmark tests the memory layer, not `ClaudeExtractor`.
- **Full-history's two temporal misses are caused by the reader.** Its context is ordered
  newest-first, and the reader takes the first match. A real LLM would probably answer those two
  correctly. Its forget compliance of 0.0 is real: the forgotten values are still in the context.
- **Token counts are estimates** (about 4 characters per token). Memory-layer tokens are counted on
  the JSON tool result the model would actually receive.
- **This is a regression suite, not a held-out test.** I wrote the scenarios alongside the
  system. The first run scored recall 0.70 and forget compliance 0.83. Fixing those failures
  (stemming, indexing slot words, ordering previous versions first for "before" questions) made
  the scores what they are now.
- **CI gate:** recall >= 0.90, stale-fact rate <= 0.05, leakage == 0, forget compliance == 1.0,
  abstention >= 0.90, and average context tokens below full-history.

### LoCoMo (optional, retrieval only): `python -m evals.locomo locomo10.json --samples 1 --max-questions 100`

This is the public LoCoMo dataset (`locomo10.json` from `snap-research/locomo`). It is not
committed and not downloaded in CI. The run used sample `conv-26` and its first 100 questions from
categories 1-4. The memory layer ran in raw-turn mode: every dialogue turn was stored as an
episodic memory, with no extraction. Hashing embedder, top-k 10, token budget 800.

| system | evidence recall | avg context tokens (est.) |
|---|---|---|
| memory-layer (raw turns) | 0.37 | 443 |
| naive-vector top-10 | 0.32 | 278 |
| full-history | 1.00 | 16,885 |

*Evidence recall* is the share of questions for which every evidence turn named by the dataset is
in the context. The absolute numbers are low because a lexical hashing embedder is retrieving over
free-form dialogue. Answer accuracy was **not** measured, since that needs a live LLM.

## What is real, what is simulated, what was not run

| | status |
|---|---|
| Write pipeline, supersede/history, dedupe, decay, retention, tombstones, audit, isolation | real code, unit-tested |
| Hybrid retrieval + token budget + abstention gate | real code, tested on both stores' scoring path |
| FastAPI service + SDK + CLI demo | real, tested in-process (`TestClient`) |
| `ClaudeExtractor`, `ClaudeAssistant` | real code; **request shape and stop-reason handling tested against a fake client only. No live Claude calls were made.** |
| Benchmark extraction | **scripted** (fake LLM) |
| Benchmark "reader" | **deterministic string matcher**, not an LLM |
| Embeddings | deterministic **hashing embedder** (lexical). The FastEmbed adapter exists but was **not run** |
| Postgres + pgvector store | SQL/DDL shape unit-tested. **The round-trip integration test was not run locally** (Docker was off); CI runs it against a `pgvector/pgvector:pg17` service container |
| Docker image, k8s manifests, dev container | written, **not built or applied locally** |

## Design decisions

- **The LLM proposes, code decides** (ADR 0001/0002). The extractor returns candidates with an
  optional *slot* (`home_city`). Conflicts are a key lookup on `(user, slot)`: the same value
  reinforces it, a new value supersedes. One LLM call per turn, and updates are deterministic and
  testable.
- **Supersede, not overwrite** (ADR 0002). Old versions keep `valid_from`/`valid_to` and supersede
  links. Retrieval returns them only for temporal questions, and puts the immediately previous
  version first for "before" questions.
- **Scoring lives in the domain, candidate generation in the store** (ADR 0003). In-memory and
  Postgres rank identically. Recency and importance can reorder results but cannot get past the
  relevance gate, which is what makes abstention possible.
- **Privacy by construction** (ADR 0004). `user_id` is in every port method and every SQL `WHERE`.
  Tools have no `user_id` parameter, use strict schemas and reject unknown keys. A forget request
  needs a much stronger match than a search. Tombstones block only resurrection of content observed
  before the deletion, so a later re-statement is stored. The audit log never holds memory text.
- **Evaluate the layer, not the LLM, in CI** (ADR 0005). A scripted fake LLM makes the gate
  deterministic and free.

## Project layout

```
aml/
  domain.py ports.py config.py container.py service.py tools.py chat.py api.py sdk.py cli.py
  core/        write.py (update logic)  retrieval.py (scoring)  maintenance.py (decay/retention)
  adapters/    memory_store.py  pg_store.py  embeddings.py
  llm/         claude.py  fake.py  prompts.py  errors.py
  pii.py text.py clock.py observability.py
evals/         scenarios.py (30 scenarios)  systems.py (baselines)  run_eval.py (gate)  locomo.py
tests/         49 tests + 1 Postgres integration test (skipped without AML_TEST_DATABASE_URL)
deploy/k8s/    namespace, configmap, deployment+service, hpa+pdb, maintenance cronjob
```

## Configuration

All settings are `AML_`-prefixed environment variables; see [.env.example](.env.example) and
`aml/config.py`. Important ones: `AML_LLM_PROVIDER` (`fake` | `claude`), `AML_STORE`
(`memory` | `postgres`), `AML_TOKEN_BUDGET`, `AML_MIN_RELEVANCE`, the `AML_W_*` weights,
`AML_RETENTION_DAYS` (JSON, category or PII tag to days), `AML_BLOCKED_PII`, `AML_API_KEYS`,
`AML_ADMIN_KEY`.

## Run in a dev container

The repo includes `.devcontainer/` with a Python 3.12 container and a `pgvector/pgvector:pg17`
Postgres sidecar on `localhost:5432`. The integration test variables (`AML_TEST_DATABASE_URL`,
`AML_REQUIRE_PG=1`) are preset, so `pytest` also runs the Postgres round-trip there.

1. Install Docker and the VS Code *Dev Containers* extension.
2. Open the folder in VS Code and choose **Reopen in Container**. The project is installed into
   `/home/vscode/.venv`.
3. Run `pytest -q`, `python -m evals.run_eval` and `aml demo`.

`.github/workflows/devcontainer.yml` builds the same container in CI and runs the tests and the
benchmark inside it.

## CI

`.github/workflows/ci.yml` runs on push and pull request: ruff, mypy, pytest, the offline
benchmark gate, a CLI demo smoke test, Postgres + pgvector integration tests against a service
container, and a Docker build.

## License

MIT, see [LICENSE](LICENSE).

Designed and directed by Saket Gupta; code largely written with Claude (AI pair-programmer).
