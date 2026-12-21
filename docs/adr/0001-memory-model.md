# ADR 0001: Two memory kinds, semantic and episodic, with optional slots

**Status:** accepted

## Context
An assistant needs to remember two different sorts of thing. Some are durable facts ("lives in
Bangalore", "is vegan", "sister is Priya"). Others are things that happened at a point in time
("had an interview at Acme on 16 Jan"). They behave differently over time. Facts change and should
be *replaced*. Events don't change; they just matter less as they get older.

## Decision
- Every memory has a `kind`: `semantic` or `episodic`. It also has a `category` (`fact`,
  `preference`, `relationship`, `event`) for listing, retention and filtering.
- A semantic memory can carry a **slot**: a stable snake_case key for an attribute that holds one
  value at a time (`home_city`, `employer`, `diet`, `sister_name`). The slot is what makes conflict
  detection deterministic. The extractor is shown the user's existing slot names and told to reuse
  them.
- Memories without a slot (multi-valued preferences, episodic events) are deduplicated by
  embedding similarity within a category.
- The slot's words are indexed with the memory text, so "what's my diet?" finds "User is vegan."
- Episodic memories decay (ADR 0004). Semantic memories do not decay with time.

## Consequences
- Supersede logic (ADR 0002) is a lookup on `(user_id, slot)`, not a fuzzy LLM judgement.
- Slot quality depends on the extractor. Two different names for one attribute (`city` and
  `home_city`) would leave two "current" values. Showing known slots in the prompt reduces this,
  and the remaining risk is listed in the interview guide.
- A user can have several unslotted preferences ("likes hiking", "likes chess") side by side.
