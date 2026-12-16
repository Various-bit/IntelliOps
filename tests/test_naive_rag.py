"""Offline deterministic tests. Never call a provider or an actual RAG service."""

import csv
import json
from datetime import datetime
from pathlib import Path

import pytest

from agent.llm import LLMWrapper
from eval.compare import ComparisonError, comparison_rows
from eval.compare import main as compare_main
from eval.naive_rag import (
    BaselineError,
    NaiveRag,
    load_sensor_summary,
    read_notes,
    search_once,
)
from eval.naive_rag import main as naive_main
from eval.run import evaluate, incident_for_agent, load_cases


def offline_model(answer):
    def transport(payload):
        (message,) = payload["messages"]
        assert message["role"] == "user"
        return {
            "choices": [{"message": {"content": answer(message["content"])}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 50},
        }

    return LLMWrapper("naive_rag", model="test-model", transport=transport)


def fixture_project(tmp_path: Path) -> tuple[Path, Path, Path]:
    data = tmp_path / "data"
    csv_path = data / "valve1" / "0.csv"
    csv_path.parent.mkdir(parents=True)
    with csv_path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, delimiter=";")
        writer.writerow(["datetime", "Pressure", "Volume Flow RateRMS", "Accelerometer1RMS", "anomaly", "changepoint"])
        for sec in range(20):
            t = datetime(2020, 1, 1, 12, 0, sec)
            writer.writerow(
                [
                    t.isoformat(sep=" "),
                    2.0 if sec < 10 else 0.5,
                    80.0 if sec < 10 else 20.0,
                    0.1 if sec < 10 else 0.2,
                    0 if sec < 10 else 1,
                    1 if sec == 10 else 0,
                ]
            )
    folder = tmp_path / "cases"
    folder.mkdir()
    (folder / "example.json").write_text(
        json.dumps(
            {
                "case_id": "skab_valve1_0",
                "incident": {
                    "id": "skab_valve1_0",
                    "device_id": "pump",
                    "time_start": "2020-01-01T12:00:10",
                    "time_end": "2020-01-01T12:00:19",
                    "description": "",
                },
                "source": {"dataset": "SKAB", "file": "valve1/0.csv"},
                "ground_truth": {"root_cause": "equipment_fault", "gt_source": "SKAB inlet valve closure"},
                "evidence_docs": [],
                "annotators": {"primary": "Ivan", "second": "Egor"},
            }
        ),
        encoding="utf-8",
    )
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "pump-manual.md").write_text(
        "# Pump manual\nLow flow and pressure after the pump can indicate restricted inlet flow.\n",
        encoding="utf-8",
    )
    (notes / "vibration.md").write_text(
        "# Vibration monitor\nRotor imbalance can increase vibration.", encoding="utf-8"
    )
    return folder, data, notes


def test_one_search_one_llm_per_case_without_leaking_labels(tmp_path):
    cases_dir, data_dir, notes_dir = fixture_project(tmp_path)
    cases = load_cases(cases_dir)
    calls = []

    def fake_llm(prompt):
        calls.append(prompt)
        assert "skab_valve1_0" not in prompt
        assert "valve1/0.csv" not in prompt
        assert "SKAB inlet valve closure" not in prompt
        assert "anomaly" not in prompt.lower()
        assert "changepoint" not in prompt.lower()
        return json.dumps(
            {
                "root_cause": "equipment_fault",
                "confidence": 0.8,
                "explanation": "Flow restriction possible.",
                "claims": [{"text": "Low flow can indicate a restriction", "source_ids": ["pump-manual"]}],
            }
        )

    runner = NaiveRag(data_dir, read_notes(notes_dir), offline_model(fake_llm))
    report = evaluate(cases, runner=runner, mode="naive_rag")
    assert runner.search_calls == runner.model_calls == 1
    assert len(calls) == 1
    assert report["cases_with_diagnosis"] == 1
    assert report["metrics"]["root_cause"]["f1_macro"] == 1
    assert report["metrics"]["faithfulness"]["score"] == 1
    assert report["metrics"]["cost_per_diagnosis"]["mean_usd_per_diagnosis"] == 0.00025
    assert report["cases"][0]["diagnosis"]["usage"][0]["input_tokens"] == 100


def test_cached_model_usage_is_counted_once_per_case(tmp_path):
    folder, data, notes = fixture_project(tmp_path)
    incident = incident_for_agent(load_cases(folder)[0])
    model = offline_model(lambda _: '{"root_cause":"unknown","confidence":0.1,"explanation":"unclear"}')
    runner = NaiveRag(data, read_notes(notes), model)
    runner(incident)
    second = runner(incident.model_copy(update={"id": "second"}))
    assert len(model.usage) == 2
    assert second["diagnosis"].usage == model.usage[1:]


def test_sensor_summary_is_real_and_ignores_label_columns(tmp_path):
    cases_dir, data_dir, _ = fixture_project(tmp_path)
    incident = incident_for_agent(load_cases(cases_dir)[0])
    summary, query = load_sensor_summary(incident, data_dir)
    assert "before=80" in summary
    assert "during=20" in summary
    assert "flow" in query
    assert "anomaly" not in summary
    assert "valve1" not in query


def test_search_returns_existing_notes_only(tmp_path):
    _, _, notes_dir = fixture_project(tmp_path)
    notes = read_notes(notes_dir)
    hits = search_once(notes, "pump restricted flow pressure", top_k=1)
    assert len(hits) == 1
    assert hits[0].source_id == "pump-manual"


def test_missing_source_data_is_not_replaced_with_guess(tmp_path):
    cases_dir, _, notes_dir = fixture_project(tmp_path)
    incident = incident_for_agent(load_cases(cases_dir)[0])
    runner = NaiveRag(tmp_path / "wrong_dir", read_notes(notes_dir), offline_model(lambda _: None))
    with pytest.raises(BaselineError, match="Missing telemetry CSV"):
        runner(incident)
    assert runner.model_calls == 0


def test_invalid_llm_json_fails_without_retry(tmp_path):
    cases_dir, data_dir, notes_dir = fixture_project(tmp_path)
    incident = incident_for_agent(load_cases(cases_dir)[0])
    calls = []

    def broken(prompt):
        calls.append(prompt)
        return "not JSON"

    runner = NaiveRag(data_dir, read_notes(notes_dir), offline_model(broken))
    with pytest.raises(BaselineError, match="Model did not return JSON"):
        runner(incident)
    assert len(calls) == 1
    assert runner.model_calls == 1


def test_unrecognized_source_id_is_not_falsely_supported(tmp_path):
    cases_dir, data_dir, notes_dir = fixture_project(tmp_path)

    def fake_llm(_):
        return json.dumps(
            {
                "root_cause": "unknown",
                "confidence": 0.2,
                "explanation": "Unknown",
                "claims": [{"text": "Made-up claim", "source_ids": ["invented-doc"]}],
            }
        )

    report = evaluate(
        load_cases(cases_dir),
        runner=NaiveRag(data_dir, read_notes(notes_dir), offline_model(fake_llm)),
        mode="naive_rag",
    )
    assert report["metrics"]["faithfulness"]["score"] == 0


def test_check_mode_has_no_llm_and_does_not_create_report(tmp_path, capsys):
    cases_dir, data_dir, notes_dir = fixture_project(tmp_path)
    output = tmp_path / "out.json"
    assert (
        naive_main(
            [
                "--check",
                "--cases-dir",
                str(cases_dir),
                "--skab-data",
                str(data_dir),
                "--notes-dir",
                str(notes_dir),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    assert "No LLM calls" in capsys.readouterr().out
    assert not output.exists()


def test_provider_failure_preserves_previous_report_and_redacts_response(tmp_path, monkeypatch):
    cases, data, notes = fixture_project(tmp_path)
    original = json.loads((cases / "example.json").read_text())
    original["case_id"] = original["incident"]["id"] = "second"
    (cases / "second.json").write_text(json.dumps(original))
    output = tmp_path / "out.json"
    output.write_text("previous successful run")

    def unavailable(payload):
        raise RuntimeError("private response body")

    model = LLMWrapper("naive_rag", api_key="test-key", transport=unavailable)
    monkeypatch.setattr("agent.llm.get_llm", lambda role: model)
    assert (
        naive_main(
            [
                "--cases-dir",
                str(cases),
                "--skab-data",
                str(data),
                "--notes-dir",
                str(notes),
                "--output",
                str(output),
            ]
        )
        == 1
    )
    assert output.read_text() == "previous successful run"
    partial = (tmp_path / "out.partial.json").read_text()
    assert "private response body" not in partial
    report = json.loads(partial)
    assert report["baseline"]["model_calls"] == 1
    assert report["cases_with_error"] == 2
    assert comparison_rows(report, None)[0]["run_status"] == "incomplete"


def sample_report(mode: str, case_id="one"):
    return {
        "mode": mode,
        "cases_total": 1,
        "cases_with_diagnosis": 1,
        "cases_without_diagnosis": 0,
        "cases_with_error": 0,
        "cases": [{"case_id": case_id}],
        "metrics": {
            "root_cause": {"accuracy": 1, "f1_macro": 1, "f1_macro_all_classes": 1 / 6},
            "cost_per_diagnosis": {"mean_usd_per_diagnosis": None},
            "faithfulness": {"score": None},
        },
    }


def test_comparison_marks_stub_unusable():
    rows = comparison_rows(sample_report("naive_rag"), sample_report("stub_graph"))
    assert rows[0]["run_status"] == "complete"
    assert rows[1]["run_status"] == "STUB_NOT_COMPARABLE"
    assert rows[1]["macro_f1_observed"] is None


def test_comparison_rejects_different_sets():
    with pytest.raises(ComparisonError, match="different case IDs"):
        comparison_rows(sample_report("naive_rag"), sample_report("custom_runner", "other"))


def test_comparison_writes_csv_without_fake_agent_result(tmp_path):
    baseline = tmp_path / "baseline.json"
    output = tmp_path / "results.csv"
    baseline.write_text(json.dumps(sample_report("naive_rag")), encoding="utf-8")
    assert compare_main(["--baseline", str(baseline), "--output", str(output)]) == 0
    text = output.read_text(encoding="utf-8")
    assert "not_run" in text
    assert "naive_rag" in text
