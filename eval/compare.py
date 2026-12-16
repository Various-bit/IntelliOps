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
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "eval/reports/comparison")
    args = parser.parse_args()
    if args.backend == "llm":
        from agent.config import load_settings

        if not load_settings().llm_api_key:
            parser.error("LLM_API_KEY is required for a live model comparison. Put it in .env or the environment.")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cases = load_cases(REPO_ROOT / "eval/cases")
    summary = []
    for architecture in ("naive", "single", "multi"):
        report = evaluate(
            cases,
            runner=partial(run_architecture, architecture=architecture, backend=args.backend),
            mode=f"{args.backend}_{architecture}",
        )
        report["backend"] = args.backend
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
                "errors": report["cases_with_error"],
                "metrics": report["metrics"],
            }
        )
        print(architecture, report["cases_with_diagnosis"], "diagnoses,", report["cases_with_error"], "errors")
    (args.output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    if any(row["errors"] for row in summary):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
