"""Run three architectures on the same cases and write comparable JSON reports."""

import argparse
import json
from functools import partial
from pathlib import Path

from eval.architectures import run_architecture
from eval.run import REPO_ROOT, evaluate, load_cases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("rules", "llm"), default="rules")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--offline", action="store_true", help="Only score existing LLM checkpoints")
    args = parser.parse_args()
    if args.offline and args.backend != "llm":
        parser.error("--offline requires --backend llm")
    if args.workers < 1:
        parser.error("--workers must be positive")
    if args.output_dir is None:
        name = "llm-comparison" if args.backend == "llm" else "comparison"
        args.output_dir = REPO_ROOT / "eval/reports" / name
    model_metadata = None
    if args.backend == "llm":
        from agent.config import load_settings
        from agent.llm import FALLBACK_PRICING, PRICING_PER_1M

        settings = load_settings()
        model_metadata = {
            "model": settings.llm_model,
            "pricing_basis": "project_table" if settings.llm_model in PRICING_PER_1M else "fallback_estimate",
            "usd_per_million_input_output": PRICING_PER_1M.get(settings.llm_model, FALLBACK_PRICING),
            "cost_note": "Calculated from token usage and project prices; not provider billing.",
        }
        if not args.offline and not settings.llm_api_key:
            parser.error("LLM_API_KEY is required for a live model comparison. Put it in .env or the environment.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cases = load_cases(REPO_ROOT / "eval/cases")
    summary = []
    successful = {}
    reports = {}
    for architecture in ("naive", "single", "multi"):
        predictions = None
        if args.backend == "llm":
            from eval.batch import collect

            folder = args.output_dir / "checkpoints"
            if args.offline:
                predictions = {}
                for case in cases:
                    ident = case["case_id"]
                    path = folder / f"{architecture}-{ident}.json"
                    if not path.exists():
                        parser.error(f"Missing checkpoint: {path.name}")
                    record = json.loads(path.read_text())
                    if record["model"] != settings.llm_model:
                        parser.error("Checkpoint model differs from configured model")
                    predictions[ident] = record.get("result")
            else:
                predictions = collect(cases, architecture, folder, args.workers)
        report = evaluate(
            predictions=predictions,
            cases=cases,
            runner=partial(run_architecture, architecture=architecture, backend=args.backend),
            mode=f"{args.backend}_{architecture}",
        )
        if predictions is not None:
            for row in report["cases"]:
                if predictions[row["case_id"]] is None:
                    path = args.output_dir / "checkpoints" / f"{architecture}-{row['case_id']}.json"
                    row.update(status="error", error=json.loads(path.read_text())["error"])
                    report["cases_with_error"] += 1
                    report["cases_without_diagnosis"] -= 1
            # Score references identically for all architectures, independently of the model verdict.
            from eval.metrics import aggregate_faithfulness, faithfulness_for_case
            from eval.run import parse_result

            items = []
            for row in report["cases"]:
                if row["status"] != "ok":
                    continue
                ident = row["case_id"]
                state = parse_result(predictions[ident], ident)
                diagnosis = state["diagnosis"].model_copy(update={"verification": None})
                item = faithfulness_for_case(diagnosis, state["knowledge"], state["telemetry"])
                row["reference_check"] = item
                items.append(item)
            report["metrics"]["reference_only"] = aggregate_faithfulness(items)
        successful[architecture] = {row["case_id"] for row in report["cases"] if row["status"] == "ok"}
        reports[architecture] = report
        report["backend"] = args.backend
        report["model_metadata"] = model_metadata
        report["limitations"] = (
            "Rules diagnostic control: naive and single share the same assembly; no LLM comparison."
            if args.backend == "rules"
            else "Same configured LLM, corpus and cases; input class distribution is limited."
        )
        (args.output_dir / f"{architecture}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2))
        summary.append(
            {
                "architecture": architecture,
                "backend": args.backend,
                "model_metadata": model_metadata,
                "errors": report["cases_with_error"],
                "metrics": report["metrics"],
            }
        )
        print(architecture, report["cases_with_diagnosis"], "diagnoses,", report["cases_with_error"], "errors")
    if args.backend == "llm":
        from eval.metrics import cost_metrics, root_cause_metrics
        from schemas import Diagnosis

        common = set.intersection(*successful.values())
        paired = {"case_ids": sorted(common), "model_metadata": model_metadata, "results": {}}
        for name, report in reports.items():
            rows = [r for r in report["cases"] if r["case_id"] in common]
            diagnoses = [Diagnosis.model_validate(r["diagnosis"]) for r in rows]
            paired["results"][name] = {
                "root_cause": root_cause_metrics([(r["ground_truth"], r["predicted_root_cause"]) for r in rows]),
                "faithfulness": aggregate_faithfulness([r["reference_check"] for r in rows]),
                "cost": cost_metrics(diagnoses, mode=report["mode"]),
                "retries": sum(d.retries for d in diagnoses),
                "unknown": sum(d.root_cause.value == "unknown" for d in diagnoses),
            }
        (args.output_dir / "paired.json").write_text(json.dumps(paired, indent=2))
    (args.output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    if any(row["errors"] or row["metrics"]["root_cause"]["count"] != len(cases) for row in summary):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
