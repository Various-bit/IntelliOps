"""Resumable model experiment. Use a fresh directory when changing inputs or code."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Lock

from agent.config import load_settings
from agent.llm import LLMWrapper
from eval.architectures import run_architecture
from eval.run import incident_for_agent


def collect(cases, architecture, folder: Path, workers):
    settings = load_settings()
    folder.mkdir(parents=True, exist_ok=True)
    from agent.knowledge.analyst import get_collection

    # Initialize the shared Chroma client and embedding model before worker threads.
    collection = get_collection()
    collection.query(query_texts=["pressure"], n_results=1)
    lock = Lock()
    spent = sum(json.loads(p.read_text())["cost"] for p in folder.glob("*.json"))

    class Client(LLMWrapper):
        def __call__(self, messages):
            nonlocal spent
            with lock:
                if spent >= settings.llm_budget_usd:
                    raise RuntimeError("Experiment budget reached")
                answer = super().__call__(messages)
                spent += self.usage[-1].cost_usd
            return answer

    def process(case):
        ident = case["case_id"]
        if Path(ident).name != ident:
            raise ValueError("Invalid case identifier")
        path = folder / f"{architecture}-{ident}.json"
        old = json.loads(path.read_text()) if path.exists() else {}
        if old and old["model"] != settings.llm_model:
            raise ValueError("Use a fresh output directory for another model")
        if "result" in old:
            return ident, old["result"]
        client = Client(
            "comparison",
            model=settings.llm_model,
            api_key=settings.llm_api_key,
            base_url=settings.llm_base_url,
            budget_usd=settings.llm_budget_usd,
        )
        record = {"model": settings.llm_model}
        try:
            state = run_architecture(incident_for_agent(case), architecture=architecture, backend="llm", llm=client)
            record["result"] = {
                k: v.model_dump(mode="json") if hasattr(v, "model_dump") else v for k, v in state.items()
            }
        except Exception as exc:  # noqa: BLE001 - isolate case failures without logging provider secrets
            record["error"] = type(exc).__name__
        record["cost"] = old.get("cost", 0) + client.spent_usd
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False))
        tmp.replace(path)
        print(architecture, ident, record.get("error", "saved"), flush=True)
        return ident, record.get("result")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return dict(pool.map(process, cases))
