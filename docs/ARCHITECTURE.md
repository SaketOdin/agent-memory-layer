# Architecture

`agent-memory-layer` uses hexagonal (ports and adapters) architecture. The domain and core logic
depend only on the protocols in `aml/ports.py`. `aml/container.py` is the one place where adapters
are chosen from `AML_` settings.

```mermaid
flowchart LR
    subgraph Clients
        CLI["CLI chat / demo<br/>aml/cli.py"]
        SDK["Python SDK<br/>aml/sdk.py"]
        Claude["Claude tool loop<br/>aml/llm/claude.py"]
    end
    subgraph Service["FastAPI service (aml/api.py)"]
        Auth["API key -> user_id"]
        Tools["MemoryTools<br/>search_memory / save_memory / forget"]
        Svc["MemoryService"]
    end
    subgraph Core["core (pure logic)"]
        Write["WritePipeline<br/>PII -> tombstone -> dedupe / supersede"]
        Read["Retriever<br/>vector + keyword + recency + importance<br/>token budget"]
        Maint["Maintenance<br/>decay -> archive, retention -> hard delete"]
        Audit["Auditor"]
    end
    subgraph Ports
        Ex["Extractor"]
        St["MemoryStore"]
        Em["Embedder"]
        Ck["Clock"]
    end
    CLI --> Svc
    SDK --> Auth --> Svc
    Claude --> Tools --> Svc
    Svc --> Write & Read & Maint
    Write --> Audit
    Write --> St
    Read --> St
    Maint --> St
    Svc --> Ex
    Ex -.-> ClaudeEx["ClaudeExtractor (structured output)"]
    Ex -.-> Fake["RuleBased / Scripted (offline)"]
    St -.-> Mem["InMemoryStore"]
    St -.-> PG["PostgresStore<br/>pgvector HNSW + tsvector"]
    Em -.-> Hash["HashingEmbedder"]
    Em -.-> FE["FastEmbed (optional)"]
```

## Write path (after every turn)

```mermaid
sequenceDiagram
    participant C as ChatSession / POST /v1/turns
    participant S as MemoryService
    participant X as Extractor (Claude)
    participant W as WritePipeline
    participant DB as MemoryStore
    C->>S: remember_turn(user, session, user_text, assistant_text)
    S->>DB: active slot names for user
    S->>X: extract(turn, known_slots)  [json_schema structured output]
    X-->>S: memories[], forget[]
    loop forget requests first
        S->>W: apply_forget(slot | strong query match)
        W->>DB: hard delete chain + tombstones + audit
    end
    loop each candidate
        S->>W: save(candidate)
        W->>W: PII tags; blocked tag? -> drop
        W->>DB: tombstone observed before deletion? -> drop
        alt slot with same value
            W->>DB: reinforce
        else slot with new value
            W->>DB: insert new, mark old superseded (valid_to, superseded_by)
        else no slot, cosine >= 0.88 same category
            W->>DB: reinforce
        else
            W->>DB: insert
        end
    end
```

## Read path

1. `search_memory(query, include_history)` is bound to the conversation's user.
2. Temporal intent detection: "before / previously / used to" adds superseded rows and orders each
   slot's versions newest-superseded first, and "when / since / until" adds superseded rows.
3. The store produces candidates: cosine top-N unioned with keyword matches, always filtered by
   `user_id` and status.
4. Scoring in `core/retrieval.py`. Anything under the relevance gate is dropped, so `found=false`
   lets the assistant abstain.
5. Results are packed to `token_budget` / `top_k`. Access is tracked, and a `memory.read` audit
   event records the returned ids.

## Data model (Postgres)

| table | key columns |
|---|---|
| `aml_memories` | id, user_id, text, kind, category, slot, value, importance, pii_tags (jsonb), status, created_at, valid_from, valid_to, last_seen_at, access_count, reinforcement, supersedes, superseded_by, embedding vector(dim) |
| `aml_tombstones` | (user_id, memory_id), content_hash, deleted_at, reason |
| `aml_audit` | seq, id, user_id, action, memory_id, actor, at, detail (jsonb, never content) |

Indexes: `(user_id, status)`, `(user_id, slot)`, HNSW `vector_cosine_ops` on `embedding`, and a GIN
index on `to_tsvector('simple', text || slot words)`. Tables are created with
`metadata.create_all` at startup. A production deployment would move this to Alembic migrations.

## Observability
- structlog: JSON in prod. Logs carry ids and counts, never memory text.
- Prometheus at `/metrics`: `aml_memory_writes_total{action}`, `aml_searches_total{found}`,
  `aml_search_context_tokens`, `aml_extractions_total`, `aml_llm_tokens_total{phase,kind}`,
  `aml_tool_calls_total{tool,status}`, `aml_maintenance_total`, plus HTTP metrics.

## Deployment
- Multi-stage, non-root `Dockerfile`, and `docker-compose.yml` (pgvector + api + Prometheus).
- `deploy/k8s/`: namespace, configmap, deployment + service (read-only root filesystem, dropped
  capabilities), HPA + PDB, and an hourly maintenance CronJob that calls `/admin/maintenance`.
