"""Offline checks for #29, including the real verifier and the supervisor retry loop."""

import json
from datetime import datetime
from functools import partial

import pytest

from agent.llm import LLMWrapper
from agent.supervisor.diagnosis import supervisor_node
from agent.supervisor.graph import build_real_graph
from agent.verifier import verifier_node, verify_diagnosis
from schemas import Citation, Claim, Diagnosis, Evidence, Incident, KnowledgeFinding, TelemetryFinding

INCIDENT = Incident(id="i", device_id="pump", time_start=datetime(2026, 1, 1), time_end=datetime(2026, 1, 2))
SOURCE = Citation(
    chunk_id="manual:7", source_id="manual", source_title="Manual", text="Low flow can indicate blockage."
)
DOCUMENTS = KnowledgeFinding(incident_id="i", citations=[SOURCE])
FACTS = TelemetryFinding(
    incident_id="i", anomaly_detected=True, evidence=[Evidence(series="flow", stat="mean_shift", value=-3.0)]
)
QUOTE = Claim(text="Low flow may indicate blockage.", citation_ids=["manual:7"])
READING = Claim(text="Flow shifted by -3.", evidence_refs=["flow:mean_shift"])


def draft(*claims):
    return Diagnosis(
        incident_id="i",
        explanation=" ".join(c.text for c in claims),
        root_cause="equipment_fault",
        confidence=0.8,
        claims=list(claims),
    )


def test_unique_local_refs_only():
    diagnosis = draft(
        QUOTE,
        READING,
        Claim(text="Uncited"),
        Claim(text="Mixed", citation_ids=["manual:7", "fake"]),
        Claim(text="Wrong stat", evidence_refs=["flow:max"]),
        Claim(text=" ", citation_ids=["manual:7"]),
    )
    verdict = verify_diagnosis(diagnosis, DOCUMENTS, FACTS)
    assert not verdict.verified
    assert verdict.unsupported_claims == [2, 3, 4, 5]
    assert verify_diagnosis(draft(QUOTE, READING), DOCUMENTS, FACTS).verified
    assert not verify_diagnosis(draft(QUOTE)).verified
    assert not verify_diagnosis(draft()).verified
    assert not verify_diagnosis(draft(QUOTE), DOCUMENTS.model_copy(update={"incident_id": "different"})).verified
    assert not verify_diagnosis(draft(QUOTE), DOCUMENTS.model_copy(update={"citations": [SOURCE, SOURCE]})).verified


def test_invalid_refs_never_reach_model_and_valid_ids_do_not_guarantee_support():
    def judge(payload):
        items = json.loads(payload["messages"][-1]["content"])
        assert set(items) == {"1", "2"}
        assert items["1"]["measurements"] == {"flow:mean_shift": -3.0}
        assert items["1"]["excerpts"] == {}
        assert items["2"]["excerpts"] == {"manual:7": SOURCE.text}
        assert items["2"]["measurements"] == {}
        return {"choices": [{"message": {"content": '{"1":true, "2":false}'}}]}

    diagnosis = draft(Claim(text="Uncited"), READING, Claim(text="No blockage is possible.", citation_ids=["manual:7"]))
    verdict = verify_diagnosis(diagnosis, DOCUMENTS, FACTS, model=LLMWrapper("verifier", transport=judge))
    assert verdict.unsupported_claims == [0, 2]


@pytest.mark.parametrize("reply", ["{}", '{"0":"false"}', '{"3":true}', "[]", "invalid"])
def test_bad_judgment_never_passes(reply):
    model = LLMWrapper("verifier", transport=lambda _: {"choices": [{"message": {"content": reply}}]})
    with pytest.raises(ValueError):
        verify_diagnosis(draft(QUOTE), DOCUMENTS, model=model)


def test_real_graph_drops_unsupported_text_and_counts_both_checks():
    answers = iter(['{"0":true,"1":false}', '{"0":true}'])
    verifier = LLMWrapper("verifier", transport=lambda _: {"choices": [{"message": {"content": next(answers)}}]})
    graph = build_real_graph(
        {
            "supervisor": partial(supervisor_node, assemble=lambda _: draft(READING, QUOTE)),
            "knowledge": lambda _: {"knowledge": DOCUMENTS},
            "telemetry": lambda _: {"telemetry": FACTS},
            "verifier": partial(verifier_node, model=verifier),
        }
    )
    result = graph.invoke({"incident": INCIDENT})["diagnosis"]
    assert result.verification.verified
    assert result.claims == [READING]
    assert QUOTE.text not in result.explanation
    assert result.retries == 1
    assert len(result.usage) == len(verifier.usage) == 2


def test_real_graph_never_verifies_an_empty_rework():
    graph = build_real_graph(
        {
            "supervisor": partial(supervisor_node, assemble=lambda _: draft(QUOTE)),
            "knowledge": lambda _: {"knowledge": KnowledgeFinding(incident_id="i")},
            "telemetry": lambda _: {"telemetry": FACTS},
        }
    )
    result = graph.invoke({"incident": INCIDENT})["diagnosis"]
    assert result.retries == 1 and not result.verification.verified
    assert result.root_cause.value == "unknown" and result.confidence == 0
    assert result.claims == []


def test_supervisor_exception_does_not_repeat_model_calls():
    calls = []

    def fail(_):
        calls.append(True)
        raise ValueError("invalid answer")

    state = build_real_graph({"supervisor": fail}).invoke({"incident": INCIDENT})
    assert "supervisor" in state["worker_errors"]
    assert len(calls) == 1
