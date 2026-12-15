"""Write a readable architecture comparison from actual IntelliOps eval JSON reports."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

from eval.run import REPO_ROOT


class ComparisonError(ValueError):
    """Non-comparable or invalid evaluation reports."""


def read_report(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "metrics" not in data or "cases" not in data:
        raise ComparisonError(f"Not an evaluator report: {path}")
    return data


def comparison_rows(baseline: dict[str, Any], multi_agent: dict[str, Any] | None) -> list[dict[str, Any]]:
    if baseline.get("mode") != "naive_rag":
        raise ComparisonError("Baseline must be an actual naive_rag report")
    source_ids = {item["case_id"] for item in baseline["cases"]}
    rows = []
    for architecture, report in (("Naive RAG", baseline), ("Multi-agent", multi_agent)):
        if report is None:
            rows.append({"architecture": architecture, "run_status": "not_run"})
            continue
        ids = {item["case_id"] for item in report["cases"]}
        if not ids or len(ids) != len(report["cases"]) or len(ids) != report["cases_total"]:
            raise ComparisonError(f"{architecture}: missing or duplicate cases")
        if source_ids != ids:
            raise ComparisonError("Runs use different case IDs; cannot compare fairly")
        stub = report.get("mode") == "stub_graph"
        complete = (
            report["cases_with_error"] == 0
            and report["cases_without_diagnosis"] == 0
            and report["cases_with_diagnosis"] == report["cases_total"]
        )
        row = {
            "architecture": architecture,
            "model": report.get("baseline", {}).get("model"),
            "mode": report.get("mode", "unknown"),
            "cases": report["cases_total"],
            "diagnoses": report["cases_with_diagnosis"],
            "run_status": "complete" if complete else "incomplete",
        }
        if stub:
            row["run_status"] = "STUB_NOT_COMPARABLE"
        metrics = report["metrics"] if complete and not stub else {}
        root = metrics.get("root_cause", {})
        cost = metrics.get("cost_per_diagnosis", {})
        row.update(
            accuracy=root.get("accuracy"),
            macro_f1_observed=root.get("f1_macro"),
            macro_f1_all_six=root.get("f1_macro_all_classes"),
            cost_usd_per_diagnosis=cost.get("mean_usd_per_diagnosis"),
            pricing=cost.get("pricing"),
            faithfulness_proxy=metrics.get("faithfulness", {}).get("score"),
        )
        rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, default=REPO_ROOT / "eval/reports/naive_rag.json")
    parser.add_argument("--multi-agent", type=Path)
    parser.add_argument("--output", type=Path, default=REPO_ROOT / "eval/reports/comparison.csv")
    args = parser.parse_args(argv)
    try:
        rows = comparison_rows(read_report(args.baseline), read_report(args.multi_agent) if args.multi_agent else None)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"Comparison error: {exc}", file=sys.stderr)
        return 2
    print(f"Comparison table: {args.output}")
    for row in rows:
        print(f"{row['architecture']}: {row['run_status']}, F1={row.get('macro_f1_observed')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
