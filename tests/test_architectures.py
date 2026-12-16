import json
from datetime import datetime

import pytest

from agent.llm import LLMWrapper
from eval.architectures import run_architecture
from schemas import Citation, Incident, KnowledgeFinding, TelemetryFinding


@pytest.mark.parametrize("architecture,calls", [("naive", 1), ("single", 2), ("multi", 3)])
def test_comparison_llm_protocol_and_usage(monkeypatch, architecture, calls):
    incident = Incident(
        id="valve1_sensitive", device_id="pump", time_start=datetime(2026, 1, 1), time_end=datetime(2026, 1, 2)
    )
    telemetry = TelemetryFinding(incident_id=incident.id, anomaly_detected=True)
    knowledge = KnowledgeFinding(
        incident_id="incident",
        citations=[Citation(chunk_id="a", source_id="a", source_title="A", page=1, text="Pressure fell.")],
    )
    monkeypatch.setattr(
        "eval.architectures.prepare",
        lambda inc: (
            inc.model_copy(update={"id": "incident", "metadata": {}, "description": "Pressure fell"}),
            telemetry,
        ),
    )
    monkeypatch.setattr("eval.architectures.get_collection", lambda: None)
    monkeypatch.setattr("eval.architectures.search", lambda *args, **kwargs: knowledge)

    def transport(payload):
        prompt = payload["messages"][0]["content"]
        user = payload["messages"][1]["content"]
        assert incident.id not in user
        if prompt.startswith("Write"):
            content = "pressure"
        elif prompt.startswith("Check"):
            content = '{"unsupported_claims":[],"cause_supported":true}'
        else:
            content = json.dumps(
                {
                    "incident_id": "incident",
                    "root_cause": "unknown",
                    "confidence": 0,
                    "verification": {"verified": True},
                    "retries": 9,
                    "explanation": "Pressure fell.",
                    "claims": [{"text": "Pressure fell.", "citation_ids": ["a"]}],
                }
            )
        return {"choices": [{"message": {"content": content}}], "usage": {"prompt_tokens": 10, "completion_tokens": 10}}

    model = LLMWrapper("comparison", transport=transport)
    result = run_architecture(incident, architecture=architecture, backend="llm", llm=model)
    assert result["diagnosis"].incident_id == incident.id
    assert len(result["diagnosis"].usage) == calls
    assert len(model.usage) == calls
    assert result["diagnosis"].retries == 0
    if architecture != "multi":
        assert result["diagnosis"].verification is None


def test_llm_revision_is_bounded_and_usage_is_accumulated(monkeypatch):
    incident = Incident(id="i", device_id="pump", time_start=datetime(2026, 1, 1), time_end=datetime(2026, 1, 2))
    telemetry = TelemetryFinding(incident_id="i", anomaly_detected=True)
    knowledge = KnowledgeFinding(
        incident_id="incident",
        citations=[Citation(chunk_id="a", source_id="a", source_title="A", text="Pressure fell.")],
    )
    monkeypatch.setattr(
        "eval.architectures.prepare",
        lambda inc: (
            inc.model_copy(update={"id": "incident", "metadata": {}, "description": "Pressure fell"}),
            telemetry,
        ),
    )
    monkeypatch.setattr("eval.architectures.get_collection", lambda: None)
    monkeypatch.setattr("eval.architectures.search", lambda *args, **kwargs: knowledge)

    def transport(payload):
        prompt = payload["messages"][0]["content"]
        if prompt.startswith("Write"):
            content = "pressure"
        elif prompt.startswith("Check"):
            content = '{"unsupported_claims":[0],"cause_supported":false}'
        else:
            content = json.dumps(
                {
                    "incident_id": "incident",
                    "root_cause": "equipment_fault",
                    "confidence": 0.5,
                    "explanation": "Unsupported",
                    "claims": [{"text": "Rotor broke", "citation_ids": ["a"]}],
                }
            )
        return {"choices": [{"message": {"content": content}}], "usage": {"prompt_tokens": 10, "completion_tokens": 10}}

    model = LLMWrapper("comparison", transport=transport)
    result = run_architecture(incident, architecture="multi", backend="llm", llm=model)
    assert result["diagnosis"].retries == 1
    assert not result["diagnosis"].verification.verified
    assert len(result["diagnosis"].usage) == 5


def test_resume_skips_completed_cases_and_retries_failures(monkeypatch, tmp_path):
    from unittest.mock import Mock

    from eval.batch import collect

    monkeypatch.setattr("agent.knowledge.analyst.get_collection", Mock())
    cases = [
        {
            "case_id": key,
            "incident": Incident(
                id=key, device_id="pump", time_start=datetime(2026, 1, 1), time_end=datetime(2026, 1, 2)
            ),
            "source": {"file": "a.csv", "dataset": "SKAB"},
        }
        for key in ("first", "second")
    ]
    runner = Mock(side_effect=[{"value": 1}, ValueError("private"), {"value": 2}])
    monkeypatch.setattr("eval.batch.run_architecture", runner)
    assert collect(cases, "naive", tmp_path, 1) == {"first": {"value": 1}, "second": None}
    assert "private" not in (tmp_path / "naive-second.json").read_text()
    assert collect(cases, "naive", tmp_path, 1) == {"first": {"value": 1}, "second": {"value": 2}}
    assert runner.call_count == 3
