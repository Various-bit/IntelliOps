"""Тесты цикла возврата Verifier → Supervisor (#15). Без сети, LLM и ключей."""
from __future__ import annotations

from datetime import datetime

from agent.supervisor.diagnosis import MAX_RETRIES, rework_after_verification, supervisor_node
from agent.supervisor.graph import build_graph, run_local
from schemas import Claim, Diagnosis, Evidence, Incident, RootCause, TelemetryFinding, Verification

INCIDENT = Incident(id="i1", device_id="d1", time_start=datetime(2026, 1, 1), time_end=datetime(2026, 1, 2))


def telemetry_with_evidence(state):
    return {
        "telemetry": TelemetryFinding(
            incident_id=state["incident"].id,
            anomaly_detected=True,
            summary="Отклонения в двух каналах.",
            evidence=[
                Evidence(series="pressure", stat="mean_shift", value=3.0, note="рост давления"),
                Evidence(series="flow", stat="mean_shift", value=-2.0, note="падение расхода"),
            ],
        )
    }


def real_supervisor_graph(verifier):
    return build_graph({"supervisor": supervisor_node, "telemetry": telemetry_with_evidence, "verifier": verifier})


def test_flagged_claims_are_dropped_and_diagnosis_reverified():
    """Гипотеза возвращается на доработку: неопровергнутые Verifier'ом утверждения уходят."""
    seen_claims: list[int] = []

    def verifier(state):
        diagnosis: Diagnosis = state["diagnosis"]
        seen_claims.append(len(diagnosis.claims))
        if len(seen_claims) == 1:
            return {"diagnosis": diagnosis.model_copy(
                update={"verification": Verification(verified=False, unsupported_claims=[0], comment="нет опоры")}
            )}
        return {"diagnosis": diagnosis.model_copy(update={"verification": Verification(verified=True)})}

    result = real_supervisor_graph(verifier).invoke({"incident": INCIDENT})
    diagnosis: Diagnosis = result["diagnosis"]

    assert seen_claims == [3, 2]  # первая проверка с тремя утверждениями, вторая — без опровергнутого
    assert diagnosis.retries == 1
    assert diagnosis.verification.verified is True
    assert len(diagnosis.claims) == 2
    assert not any(claim.text.startswith("Отклонение канала pressure") for claim in diagnosis.claims)
    assert "исключены неподтверждённые утверждения (1)" in diagnosis.explanation


def test_return_loop_is_bounded_and_keeps_last_diagnosis():
    """Отказ без указания утверждений тоже возвращается на повторную проверку, но не бесконечно."""
    calls: list[int] = []

    def always_rejecting(state):
        calls.append(1)
        diagnosis: Diagnosis = state["diagnosis"]
        return {"diagnosis": diagnosis.model_copy(update={"verification": Verification(verified=False)})}

    diagnosis = run_local(INCIDENT, {"verifier": always_rejecting})

    assert diagnosis is not None
    assert diagnosis.verification is not None and diagnosis.verification.verified is False
    assert diagnosis.retries == MAX_RETRIES
    assert len(calls) == MAX_RETRIES + 1  # первый вердикт + один возврат


def test_stub_supervisor_follows_the_same_contract():
    """Заглушка Supervisor в графе не расходится с реальным узлом по обработке возврата."""

    def reject(state):
        diagnosis: Diagnosis = state["diagnosis"]
        return {"diagnosis": diagnosis.model_copy(update={"verification": Verification(verified=False)})}

    diagnosis = run_local(INCIDENT, {"verifier": reject}, max_steps=20)
    assert diagnosis is not None
    assert diagnosis.retries == MAX_RETRIES
    assert diagnosis.verification.verified is False


def test_rework_helper_contract():
    draft = Diagnosis(
        incident_id="i1",
        root_cause=RootCause.EQUIPMENT_FAULT,
        explanation="demo",
        confidence=0.7,
        claims=[Claim(text="a"), Claim(text="b")],
        verification=Verification(verified=False, unsupported_claims=[1]),
    )

    update = rework_after_verification(draft, 0)
    assert update["retries"] == 1
    reworked: Diagnosis = update["diagnosis"]
    assert [claim.text for claim in reworked.claims] == ["a"]
    assert reworked.verification is None
    assert reworked.retries == 1

    assert rework_after_verification(draft, MAX_RETRIES) == {}
    verified = draft.model_copy(update={"verification": Verification(verified=True)})
    assert rework_after_verification(verified, 0) is None
    assert rework_after_verification(draft.model_copy(update={"verification": None}), 0) is None
