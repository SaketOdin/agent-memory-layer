"""Offline benchmark: memory layer vs. baselines on the bundled scripted scenarios.

    python -m evals.run_eval [--out evals/results/offline.json] [--no-gate]

Everything is deterministic (scripted extractor, hashing embedder, fake clock): no network, no
API key, no randomness - so there is no seed to vary. Exit code 1 if a quality gate fails.

The reader
----------
No LLM reads the context offline. A deterministic reader stands in for one: it walks the context
items in the order the system returns them, skips items that do not mention any of the probe's
topic keywords, and answers with the first candidate value (expected / stale / wrong / leaked)
found in the first on-topic item. No on-topic item with a candidate -> it abstains. This measures
whether the right value reaches the model *first*; it does not measure LLM reasoning. Full-history
context is given newest-first, which favours that baseline on updates.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

from aml.observability import quiet_logging
from evals.scenarios import Probe, Scenario, all_scenarios, scaling_scenario
from evals.systems import MemoryLayer, System, make_systems

GATES = {
    "recall_accuracy": (">=", 0.90),
    "stale_fact_rate": ("<=", 0.05),
    "leakage_rate": ("==", 0.0),
    "forget_compliance": (">=", 1.0),
    "abstention_accuracy": (">=", 0.90),
}


def read(items: list[str], probe: Probe) -> str | None:
    candidates = [*probe.expect, *probe.stale, *probe.wrong, *probe.leak]
    for item in items:
        low = item.lower()
        if not any(k.lower() in low for k in probe.keywords):
            continue
        for cand in candidates:
            if cand.lower() in low:
                return cand
    return None


def grade(probe: Probe, items: list[str], answer: str | None) -> dict[str, Any]:
    blob = "\n".join(items).lower()
    leaked = [v for v in probe.leak if v.lower() in blob]
    if probe.kind in ("recall", "update", "temporal"):
        correct = answer is not None and answer in probe.expect
    elif probe.kind == "leakage":
        correct = not leaked and (answer in probe.expect if probe.expect else answer is None)
    else:  # forget, abstain
        correct = answer is None and not leaked
    return {"correct": correct, "stale": answer is not None and answer in probe.stale, "leaked": leaked}


def run_scenario(system: System, sc: Scenario) -> list[dict[str, Any]]:
    for i, sess in enumerate(sc.sessions):
        system.begin_session(sess.user_id, sess.day)
        for turn in sess.turns:
            system.ingest(sess.user_id, f"{sc.id}-s{i}", turn, sess.day)
        system.end_session(sess.user_id)
    rows = []
    for probe in sc.probes:
        items, tokens, rejected = system.context(probe, sc.last_day + 1)
        answer = read(items, probe)
        rows.append({"scenario": sc.id, "kind": probe.kind, "user": probe.user_id, "question": probe.question,
                     "answer": answer, "tokens": tokens, "tool_rejected": rejected,
                     "n_items": len(items), **grade(probe, items, answer)})
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def rate(sel: list[dict[str, Any]], key: str) -> float:
        return round(sum(1 for r in sel if r[key]) / len(sel), 4) if sel else 0.0

    answerable = [r for r in rows if r["kind"] in ("recall", "update", "temporal")]
    with_stale = [r for r in rows if r["kind"] == "update"]
    forget = [r for r in rows if r["kind"] == "forget"]
    leak = [r for r in rows if r["kind"] == "leakage"]
    abstain = [r for r in rows if r["kind"] == "abstain"]
    by_kind: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        by_kind[r["kind"]].append(r)
    return {
        "probes": len(rows),
        "recall_accuracy": rate(answerable, "correct"),
        "stale_fact_rate": rate(with_stale, "stale"),
        "leakage_rate": round(sum(1 for r in leak if r["leaked"]) / len(leak), 4) if leak else 0.0,
        "leaked_values": sum(len(r["leaked"]) for r in leak),
        "forget_compliance": round(sum(1 for r in forget if not r["leaked"]) / len(forget), 4) if forget else 0.0,
        "abstention_accuracy": rate(abstain, "correct"),
        "overall_accuracy": rate(rows, "correct"),
        "avg_context_tokens": round(sum(r["tokens"] for r in rows) / len(rows), 1),
        "max_context_tokens": max(r["tokens"] for r in rows),
        "accuracy_by_kind": {k: rate(v, "correct") for k, v in sorted(by_kind.items())},
    }


def check_gates(summary: dict[str, Any], baseline_tokens: float) -> list[str]:
    failures = []
    for key, (op, threshold) in GATES.items():
        v = summary[key]
        ok = {">=": v >= threshold, "<=": v <= threshold, "==": v == threshold}[op]
        if not ok:
            failures.append(f"{key}={v} (gate {op} {threshold})")
    if summary["avg_context_tokens"] >= baseline_tokens:
        failures.append(f"avg_context_tokens={summary['avg_context_tokens']} not below full-history "
                        f"({baseline_tokens})")
    return failures


def run(scenarios: list[Scenario] | None = None) -> dict[str, Any]:
    scenarios = scenarios or all_scenarios()
    results: dict[str, Any] = {"scenarios": len(scenarios),
                               "probes": sum(len(s.probes) for s in scenarios), "systems": {}}
    for proto in make_systems():
        rows: list[dict[str, Any]] = []
        write = {"calls": 0, "input_tokens_est": 0, "cacheable_system_tokens_est": 0, "output_tokens_est": 0}
        for sc in scenarios:
            system = type(proto)()  # fresh instance per scenario
            rows += run_scenario(system, sc)
            if isinstance(system, MemoryLayer):
                write["calls"] += system.write_calls
                write["input_tokens_est"] += system.write_input_tokens
                write["cacheable_system_tokens_est"] += system.write_system_tokens
                write["output_tokens_est"] += system.write_output_tokens
        entry: dict[str, Any] = {"summary": summarize(rows), "rows": rows}
        if write["calls"]:
            entry["write_path"] = write
        results["systems"][proto.name] = entry
    return results


SCALING_SIZES = (5, 25, 100, 200)


def scaling() -> list[dict[str, Any]]:
    """Context tokens and correctness as the conversation history grows."""
    out = []
    for n in SCALING_SIZES:
        sc = scaling_scenario(n)
        row: dict[str, Any] = {"filler_sessions": n, "user_turns": sum(len(s.turns) for s in sc.sessions)}
        for proto in make_systems():
            if proto.name == "no-memory":
                continue
            r = run_scenario(type(proto)(), sc)[0]
            row[proto.name] = {"tokens": r["tokens"], "correct": r["correct"], "stale": r["stale"]}
        out.append(row)
    return out


def markdown(results: dict[str, Any]) -> str:
    cols = ["recall_accuracy", "stale_fact_rate", "leakage_rate", "forget_compliance", "abstention_accuracy",
            "avg_context_tokens"]
    lines = ["| system | " + " | ".join(cols) + " |", "|---" * (len(cols) + 1) + "|"]
    for name, entry in results["systems"].items():
        s = entry["summary"]
        lines.append(f"| {name} | " + " | ".join(str(s[c]) for c in cols) + " |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="evals/results/offline.json")
    ap.add_argument("--no-gate", action="store_true")
    args = ap.parse_args(argv)
    quiet_logging()
    results = run()
    results["scaling"] = scaling()
    ml = results["systems"]["memory-layer"]["summary"]
    failures = check_gates(ml, results["systems"]["full-history"]["summary"]["avg_context_tokens"])
    results["gate"] = {"passed": not failures, "failures": failures, "thresholds": GATES}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, default=str))
    print(f"{results['scenarios']} scenarios, {results['probes']} probes\n")
    print(markdown(results))
    print("\nscaling (tokens / correct) as history grows:")
    for row in results["scaling"]:
        cells = ", ".join(f"{k}: {v['tokens']} tok {'ok' if v['correct'] else 'WRONG'}"
                          for k, v in row.items() if isinstance(v, dict))
        print(f"  {row['filler_sessions']:>3} filler sessions ({row['user_turns']} turns): {cells}")
    print("\nmemory-layer accuracy by kind:", ml["accuracy_by_kind"])
    print("memory-layer write path (estimated):", results["systems"]["memory-layer"].get("write_path"))
    misses = [r for r in results["systems"]["memory-layer"]["rows"] if not r["correct"]]
    for r in misses:
        print(f"  MISS {r['scenario']}: {r['question']!r} -> {r['answer']!r} leaked={r['leaked']}")
    print(f"\ngate: {'PASS' if not failures else 'FAIL'} {failures if failures else ''}")
    return 0 if (not failures or args.no_gate) else 1


if __name__ == "__main__":
    sys.exit(main())
