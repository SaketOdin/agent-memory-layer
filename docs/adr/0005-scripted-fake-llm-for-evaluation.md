# ADR 0005: Evaluate the memory layer with a scripted fake LLM; keep LLM quality separate

**Status:** accepted

## Context
A memory system has two parts that can fail: extraction (an LLM turning dialogue into candidate
memories) and the memory layer (update logic, retrieval, decay, privacy). If both are measured in
one live run, the results are noisy, cost money, and cannot gate CI.

## Decision
- Each turn in the bundled benchmark carries the extraction a good model *should* produce.
  `ScriptedExtractor` replays these, so CI measures the memory layer deterministically, offline,
  in about 15 seconds.
- No LLM reads the retrieved context offline. A deterministic reader takes its place: the first
  on-topic context item that contains a candidate value is the answer, and no such item means
  abstain. Full-history context is given newest-first, which is generous to that baseline.
- Leakage and forget compliance are judged on the **raw context**, not the reader's answer. A
  forgotten value anywhere in the context counts as a failure.
- The LoCoMo loader runs a retrieval-only metric (evidence recall) in raw-turn mode. It is optional
  and never runs in CI.

## Consequences
- The numbers say "the right memory reaches the model, first, within budget". They do not say
  "Claude answers correctly". A live run with `ClaudeExtractor` + `ClaudeAssistant` is the missing
  piece, and it is listed as not run.
- The scenarios were written by the same author as the system, and the system was improved against
  them. The first run scored recall 0.70 and forget compliance 0.83, and the fixes were real
  defects. Even so, this is a regression suite, not a held-out test.
