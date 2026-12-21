# Interview guide

Talking points for walking someone through this project.

## 30-second pitch
A long-term memory service for AI assistants. After each turn, Claude extracts candidate memories
with structured output. A deterministic write pipeline dedupes them, and supersedes changed facts
instead of overwriting them, so history and timestamps survive. Retrieval is hybrid (vector,
keyword, recency, importance) under a token budget, and has a relevance gate so the assistant can
say "I don't know". Privacy is part of the design: per-user isolation at the port level, PII
tagging, tombstoned hard deletes, an audit log with no content in it, and per-category retention.
A 30-scenario benchmark gates CI: leakage must be 0 and forget compliance must be 100%.

## Questions you should expect

**Why not let the LLM decide updates (ADD/UPDATE/DELETE) like some memory frameworks do?**
The LLM proposes, and deterministic code decides. Slots make conflicts a key lookup. That means
updates are testable, reproducible and cheap: one LLM call per turn. An LLM judge for conflicts
would add a second call and non-determinism to the most safety-relevant step, which is deciding
what to overwrite. The cost is that it depends on slot naming. Known slots go into the prompt to
mitigate this.

**Why supersede instead of overwrite?** Temporal questions ("where did I live before?"),
auditability, and recovery from extraction mistakes. See ADR 0002.

**How do you stop memories leaking across users?** In layers: every store method takes
`user_id`; every SQL statement filters on it (tests check the compiled SQL); the API takes the
identity from the key; tools have no `user_id` parameter and reject unknown keys; the retriever
re-checks `m.user_id`. The benchmark includes a prompt-injected `user_id` in a tool call. A next
step would be Postgres row-level security.

**What happens when a user says "forget X"?** Either the extractor emits a forget request or the
assistant calls `forget`. Matching is deliberately much stricter than retrieval (keyword or vector
match >= 0.6). Without that, "forget my sister's name" deleted "User's name is Saket" during
development. The whole version chain is hard-deleted, tombstones keep only a hash, and audit
events keep ids and reasons.

**Why tombstones if you hard delete?** To stop resurrection. Backfills, re-processed transcripts
and assistant replies that still quote the fact would otherwise re-learn it. A tombstone only
blocks content *observed before* the deletion. If the user volunteers it again later, that is new
consent.

**How does abstention work?** Recency and importance can reorder relevant memories, but only the
vector and keyword relevance can get a memory past the gate. Nothing relevant means `found=false`,
and the system prompt says to answer "I don't know".

**What would you change for production?** A real embedding model (the `Embedder` port is ready),
Alembic migrations, RLS, an async DB driver, salted tombstone hashes, an LLM-judged eval
over live Claude runs, extraction of explicit dates ("moved here in 2019") into `valid_from`,
and per-tenant encryption keys.

## Numbers you can quote (from `python -m evals.run_eval`, synthetic benchmark)
- Memory layer: recall 1.0, stale-fact rate 0.0, leakage 0, forget compliance 1.0, abstention 1.0,
  about 51 estimated context tokens per question.
- Full history: recall 0.9 and forget compliance 0.0, at about 112 tokens per question (5,827
  tokens at 200 filler sessions, against 98 for the memory layer).
- Naive vector store: stale-fact rate 0.83 on update probes.
- Be honest about what these are: the scenarios are synthetic and written alongside the system.
  The first run scored recall 0.70, and the fixes (stemming, slot-word indexing, past-version
  ordering) came from those failures. The reader is deterministic, not an LLM.
- LoCoMo (conv-26, first 100 non-adversarial questions, raw-turn mode, hashing embedder): evidence
  recall 0.37 for the memory layer against 0.32 for naive top-10 vector. This is a weak absolute
  number, and it is the honest one for a lexical embedder without extraction.

## Weak spots to own
- The hashing embedder is lexical, so synonyms miss.
- Slot drift: the same attribute under two names leaves two "current" values.
- The in-memory store is O(n) per query. It exists for tests and demos.
- No live Claude evaluation was run.
