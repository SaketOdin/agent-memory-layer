# ADR 0002: Supersede, don't overwrite

**Status:** accepted

## Context
When a user says "I moved to Bangalore", the simple approach is `UPDATE ... SET value='Bangalore'`.
That loses information the assistant needs: "where did I live before?", "when did I move?". It
also hides mistakes. If an extractor misreads a turn, an overwrite destroys the correct value.

## Decision
- A slotted candidate whose value equals the active value (after normalisation) **reinforces** it:
  `reinforcement += 1`, `last_seen_at = now`, and importance is nudged up. No new row is written.
- A different value creates a **new row**. Each previously active row with that slot gets
  `status = superseded`, `valid_to = now`, `superseded_by = <new id>`. The new row records
  `supersedes = <old id>` and `valid_from = now`.
- Retrieval returns only `active` rows by default. Superseded rows are added when the query has
  temporal intent ("before", "previously", "used to", "when", "since"...), or when the tool caller
  sets `include_history`.
- For "before / previously" questions, results are ordered within each slot so that the most
  recently superseded version comes first. That version is the answer to "where did I live before
  X?".
- Deletion (ADR 0004) removes the whole chain, so forgetting a fact also forgets its history.

## Consequences
- History is kept by default, so the store grows with every change. Rows are small, and retention
  policies bound the growth.
- Timestamps are the *ingestion* time of the turn. A statement like "I moved here in 2019" is not
  parsed into `valid_from`; that is future work.
- The benchmark checks both sides: `update` probes must return the new value with a stale-fact
  rate of 0, and `temporal` probes must return the previous value or the date.
