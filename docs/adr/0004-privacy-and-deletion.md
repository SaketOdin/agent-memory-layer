# ADR 0004: Privacy: isolation by construction, tombstoned hard delete, audit, retention

**Status:** accepted

## Context
A memory store holds personal data about individual users. Its failure modes are serious: one
user's facts showing up for another user, a "deleted" fact coming back, or no way to show what was
done with someone's data.

## Decision
1. **Isolation by construction.** Every `MemoryStore` method takes `user_id`, and every SQL
   statement filters on it (tests assert this on the compiled SQL). The API derives the user from
   the API key, never from a path or body. Memory tools are bound to the conversation's principal
   and have no `user_id` parameter. Their schemas are `strict` with `additionalProperties: false`,
   and the executor rejects unknown keys, so a prompt-injected `user_id` is refused.
2. **PII tagging.** Regex detectors (email, phone, address, gov_id, credit_card with a Luhn check,
   health and financial keywords) are merged with the extractor's tags. Tags show in the user's
   listing. `AML_BLOCKED_PII` (default `credit_card,gov_id`) is never stored at all.
3. **Hard delete + tombstone.** Delete removes the row physically, plus its supersede chain and
   any other versions in the same slot. A tombstone keeps only `(user_id, memory_id, sha256 of
   slot=value or text, deleted_at, reason)`. If a candidate matches a tombstone **and was observed
   before the deletion** (a replayed transcript, a backfill), it is dropped, so deleted facts are
   not resurrected. If the user states it again after the deletion, that is new consent, and it is
   stored.
4. **Audit log.** Append-only, per user. It records create, supersede, reinforce, read (ids only),
   delete, archive, block and purge. It holds ids, hashes, tag names and reasons, **never memory
   text**. It survives deletion, so the user can see that a deletion happened.
5. **Retention and decay.** `AML_RETENTION_DAYS` maps a category *or* a PII tag to days (default
   `event:365, health:90`). Expired memories are hard-deleted with reason `retention`. Decay is
   separate and soft: episodic memories whose effective importance drops below
   `AML_FORGET_THRESHOLD` are `archived`. They are hidden from retrieval but still listed, and they
   are revived if mentioned again.
6. **User controls.** `GET /v1/memories` shows everything, with status and PII tags;
   `/history`, `DELETE /v1/memories/{id}`, `POST /v1/forget`, `DELETE /v1/me` (purge),
   `GET /v1/audit` and `GET /v1/tombstones`.

## Consequences
- The benchmark has a leakage gate (must be 0) and a forget-compliance gate (must be 1.0).
- Tombstone hashes are a small, deliberate retention of derived data. A content hash can be
  confirmed by someone who already knows the value. The trade-off is documented, and a deployment
  could salt the hashes per user.
- Postgres row-level security would be a second line of defence. It is not implemented.
- Logs carry ids and counts only.
