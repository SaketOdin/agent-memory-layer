# ADR 0003: Hybrid retrieval scoring in the domain, candidate generation in the store

**Status:** accepted

## Context
Pure vector search over memories has three problems. It misses exact tokens (names, numbers). It
cannot tell a fresh fact from a stale one. It always returns *something*, so the assistant has
nothing that tells it to say "I don't know". Recency and importance help with ranking, but they
must never be enough on their own to surface an unrelated memory.

## Decision
```
relevance = (w_v * cosine + w_k * keyword_coverage) / (w_v + w_k)      must be >= min_relevance
score     = w_v * cosine + w_k * keyword_coverage + w_r * recency + w_i * effective_importance
```
Defaults: w_v=0.45, w_k=0.30, w_r=0.10, w_i=0.15, min_relevance=0.12. All are `AML_` settings.

- **keyword_coverage** is the share of query content terms (stopwords removed, light stemming)
  that appear in the memory's text plus its slot words. Memories are one sentence long, so
  coverage is easier to read than BM25 and is already bounded to [0, 1].
- **recency** is `exp(-ln2 * age / half_life)` on `last_seen_at`. A reinforced memory counts as
  fresh.
- **effective_importance** is the stored importance. For episodic memories it decays with a
  half-life. Reinforcement and access add small bonuses.
- Results are packed in score order until the **token budget** (default 300 estimated tokens) or
  `top_k` is reached.
- Stores only **generate candidates**: Postgres uses an HNSW cosine top-N unioned with a `tsvector`
  match, and the in-memory store does the same in Python. Final scoring happens in
  `aml.core.retrieval`, so both adapters rank identically and the scoring is unit-testable without
  a database.

## Consequences
- The relevance gate is what makes abstention work: `found=false` reaches the assistant.
- The default embedder is a deterministic hashing embedder, which is lexical. Synonyms ("job" vs
  "employer") get no help from it. Slot words close part of that gap. A real embedding model plugs
  in through the `Embedder` port (`fastembed` extra, not exercised in CI).
- The weights were set by hand and checked against the bundled benchmark. They were not tuned on a
  held-out set.
