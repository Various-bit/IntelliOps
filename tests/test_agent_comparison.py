"""No network or real API key is needed to exercise the comparison."""

import gzip
import json
from datetime import datetime
from types import SimpleNamespace

import pytest

from agent.llm import get_llm
from eval import agents
from eval.compare import ComparisonError, comparison_rows
from rag.index import chunks_for
from schemas import Citation, Incident, KnowledgeFinding

CASE = Incident(
    id="skab_valve1_0",
    device_id="pump",
    time_start=datetime(2026, 1, 1),
    time_end=datetime(2026, 1, 2),
    metadata={"source_file": "valve1/0.csv"},
)


def test_compressed_html_produces_the_same_primary_source_chunks(tmp_path):
    source = tmp_path / "source.html"
    html = b"<html><body><p>Pressure dropped in the inlet.</p></body></html>"
    source.write_bytes(html)
    original = list(chunks_for(source))
    source.write_bytes(gzip.compress(html))
    assert original and list(chunks_for(source)) == original


def test_single_uses_selected_tools_without_sending_labels(monkeypatch):
    replies = [
        {"query": "pump pressure", "channels": ["Pressure"]},
        {
            "root_cause": "unknown",
            "confidence": 0.1,
            "claims": [{"text": "Low pressure", "citation_ids": ["doc:1"], "evidence_refs": ["Pressure:mean_shift"]}],
        },
    ]
    calls = []

    def transport(payload):
        calls.append(payload)
        data = payload["messages"][1]["content"]
        assert "valve1" not in data and "ground_truth" not in data and "anomaly_labels" not in data
        if len(calls) == 2:
            assert json.loads(data)["measurements"] == {"Pressure:mean_shift": -3.0}
            assert json.loads(data)["excerpts"] == {"doc:1": "Loss of pressure."}
        return {"choices": [{"message": {"content": json.dumps(replies.pop(0))}}]}

    def search(incident, collection):
        assert incident.description == "pump pressure"
        return KnowledgeFinding(
            incident_id=incident.id,
            citations=[Citation(chunk_id="doc:1", source_id="doc", source_title="doc", text="Loss of pressure.")],
        )

    series = {"source_file": "valve1/0.csv", "metrics": {"Pressure": [4, 4, 1, 1, 1, 1], "Current": [1] * 6}}
    monkeypatch.setattr(agents, "get_series", lambda *args, **kwargs: series)
    monkeypatch.setattr(agents, "search", search)
    model = get_llm("single_agent", transport=transport)
    state = agents.single_agent(CASE, "Pressure fell.", model, None)
    assert len(state["diagnosis"].usage) == len(calls) == 2
    assert state["diagnosis"].verification is None


def test_parallel_cases_have_independent_usage():
    assert get_llm("supervisor", cache=False) is not get_llm("supervisor", cache=False)


def test_resume_runs_only_missing_case(tmp_path, monkeypatch):
    cases = [
        {
            "case_id": x,
            "truth": "unknown",
            "source": {"dataset": "SKAB", "file": "a.csv"},
            "incident": CASE.model_copy(update={"id": x}),
        }
        for x in ["first", "second"]
    ]
    settings = SimpleNamespace(
        data_dir=tmp_path, eval_cases_dir=tmp_path, llm_api_key="test", llm_budget_usd=1.0, llm_model="test"
    )
    monkeypatch.setattr(agents, "load_settings", lambda: settings)
    monkeypatch.setattr(agents, "get_collection", lambda: SimpleNamespace(get=lambda **kw: {"ids": ["doc:1"]}))
    monkeypatch.setattr(agents, "load_cases", lambda _: cases)
    calls = []

    def run(incident, *args):
        calls.append(incident.id)
        if len(calls) == 2:
            raise ValueError("model error")
        return {
            "diagnosis": {
                "incident_id": incident.id,
                "root_cause": "unknown",
                "confidence": 0.2,
                "explanation": "test",
            },
            "telemetry": None,
            "knowledge": None,
        }

    monkeypatch.setattr(agents, "run_case", run)
    out = tmp_path / "report.json"
    assert agents.benchmark("single_agent", 1, False, out) == 1
    assert not out.exists()
    settings.llm_model = "other"
    with pytest.raises(ValueError, match="Checkpoint"):
        agents.benchmark("single_agent", 1, True, out)
    settings.llm_model = "test"
    assert agents.benchmark("single_agent", 1, True, out) == 0
    assert calls == ["first", "second", "second"]
    assert json.loads(out.read_text())["cases_with_diagnosis"] == 2


def report(mode):
    return {
        "mode": mode,
        "model": "same",
        "cases_total": 1,
        "cases_with_diagnosis": 1,
        "cases_with_error": 0,
        "cases_without_diagnosis": 0,
        "cases": [{"case_id": "a", "ground_truth": "unknown", "diagnosis": {"usage": [{"model": "same"}]}}],
        "metrics": {
            "root_cause": {"f1_macro": 0.25},
            "cost_per_diagnosis": {"mean_usd_per_diagnosis": 0.01},
            "faithfulness": {"score": 0.5},
        },
    }


def test_three_way_comparison_checks_case_labels_and_each_usage_record():
    baseline, single, multi = map(report, ("naive_rag", "single_agent", "multi_agent"))
    rows = comparison_rows(baseline, multi, single)
    assert [row["mode"] for row in rows] == ["naive_rag", "single_agent", "multi_agent"]
    for row in rows:
        assert (row["macro_f1_observed"], row["faithfulness_proxy"], row["cost_usd_per_diagnosis"]) == (0.25, 0.5, 0.01)
    single["cases"][0]["ground_truth"] = "power"
    with pytest.raises(ComparisonError, match="Ground truth"):
        comparison_rows(baseline, multi, single)
    single["cases"][0]["ground_truth"] = "unknown"
    multi["cases"][0]["diagnosis"]["usage"].append({"model": "other"})
    with pytest.raises(ComparisonError, match="model"):
        comparison_rows(baseline, multi, single)
