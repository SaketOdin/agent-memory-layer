import json

from aml.cli import main as cli_main
from evals.locomo import load, parse_date
from evals.run_eval import check_gates, read, run, summarize
from evals.scenarios import Probe, all_scenarios


def test_benchmark_shape():
    scenarios = all_scenarios()
    assert len(scenarios) == 30
    kinds = {s.kind for s in scenarios}
    assert kinds == {"recall", "update", "temporal", "forget", "leakage", "abstain"}
    assert len({s.id for s in scenarios}) == 30


def test_reader():
    p = Probe("u", "where?", ["live"], "update", expect=["Bangalore"], stale=["Pune"])
    assert read(["(fact) User lives in Bangalore.", "User lives in Pune."], p) == "Bangalore"
    assert read(["User works at Pune Ltd."], p) is None  # off-topic item ignored


def test_memory_layer_passes_gate_on_subset():
    subset = [s for s in all_scenarios() if s.id in {"update-01", "temporal-01", "forget-03", "leakage-03",
                                                     "abstain-02"}]
    results = run(subset)
    ml = results["systems"]["memory-layer"]["summary"]
    assert ml["leakage_rate"] == 0.0 and ml["forget_compliance"] == 1.0 and ml["recall_accuracy"] == 1.0
    assert results["systems"]["naive-vector"]["summary"]["stale_fact_rate"] > 0
    assert not check_gates(ml, results["systems"]["full-history"]["summary"]["avg_context_tokens"])


def test_summarize_counts_leaks():
    rows = [{"kind": "leakage", "correct": False, "stale": False, "leaked": ["x"], "tokens": 3}]
    s = summarize(rows)
    assert s["leakage_rate"] == 1.0 and s["leaked_values"] == 1


def test_locomo_loader_on_tiny_synthetic_fixture(tmp_path):
    data = [{"sample_id": "t1", "conversation": {
        "speaker_a": "A", "speaker_b": "B",
        "session_1_date_time": "1:56 pm on 8 May, 2023",
        "session_1": [{"speaker": "A", "dia_id": "D1:1", "text": "I adopted a cat."}]},
        "qa": [{"question": "What did A adopt?", "answer": "a cat", "evidence": ["D1:1"], "category": 1}]}]
    path = tmp_path / "tiny.json"
    path.write_text(json.dumps(data))
    [sample] = load(path)
    assert sample.sessions[0].when.hour == 13 and sample.sessions[0].turns[0].dia_id == "D1:1"
    assert parse_date("10:05 am on 1 January, 2024").minute == 5


def test_cli_demo_runs(capsys):
    assert cli_main(["demo"]) == 0
    out = capsys.readouterr().out
    assert "User lives in Pune. (until" in out and "I don't know" in out
