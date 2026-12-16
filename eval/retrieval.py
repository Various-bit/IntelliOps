"""Compare chunk sizes and source reranking on labeled incident windows."""

import argparse
import json
from pathlib import Path

from chromadb import PersistentClient

from agent.config import load_settings
from agent.telemetry.analyst import analyze_incident
from eval.run import REPO_ROOT, incident_for_agent, load_cases
from rag.index import COLLECTION_NAME, build_index

MANUALS = {"grundfos-cr-manual", "grundfos-cr-data", "ifm-vnb001", "ifm-pn7094"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "eval/reports/retrieval")
    parser.add_argument("--sizes", type=int, nargs="+", default=[100, 150, 200])
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_cases = {p.stem: json.loads(p.read_text()) for p in (REPO_ROOT / "eval/cases").glob("*.json")}
    prepared = []
    for case in load_cases(REPO_ROOT / "eval/cases"):
        incident = incident_for_agent(case)
        telemetry = analyze_incident(incident, allow_synthetic=False)
        query = " ".join([incident.description, *(e.series for e in telemetry.evidence)]).strip()
        expected = {x["source_id"] for x in raw_cases[case["case_id"]].get("evidence_docs", [])}
        if expected and query:
            prepared.append((case["case_id"], query, expected))
    if not prepared:
        raise ValueError("No cases with measured symptoms and reference sources")
    summary = []
    for size in args.sizes:
        index_dir = args.output_dir / f"chroma-{size}"
        files, chunks = build_index(
            load_settings().corpus_dir / "originals", index_dir, chunk_words=size, overlap_words=15
        )
        collection = PersistentClient(path=str(index_dir)).get_collection(COLLECTION_NAME)
        rows = {"distance": [], "manual_first": []}
        for ident, query, expected in prepared:
            result = collection.query(query_texts=[query], n_results=12, where={"source_kind": "original"})
            candidates = list(zip(result["metadatas"][0], result["distances"][0]))
            for policy, records in rows.items():
                ranked = (
                    candidates
                    if policy == "distance"
                    else sorted(candidates, key=lambda x: (x[0]["source_id"] not in MANUALS, x[1]))
                )
                retrieved = [meta["source_id"] for meta, _ in ranked[:3]]
                records.append(
                    {
                        "case_id": ident,
                        "expected": sorted(expected),
                        "retrieved": retrieved,
                        "hit": bool(expected.intersection(retrieved)),
                        "recall": len(expected.intersection(retrieved)) / len(expected),
                    }
                )
        for policy, cases in rows.items():
            summary.append(
                {
                    "chunk_words": size,
                    "overlap_words": 15,
                    "policy": policy,
                    "documents": files,
                    "chunks": chunks,
                    "cases": len(cases),
                    "hit_at_3": sum(c["hit"] for c in cases) / len(cases),
                    "source_recall_at_3": sum(c["recall"] for c in cases) / len(cases),
                }
            )
            (args.output_dir / f"{size}-{policy}.json").write_text(json.dumps(cases, indent=2))
        print(size, chunks, "chunks", flush=True)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
