from __future__ import annotations
import json, time
from pathlib import Path

class BenchmarkRunner:
    def __init__(self, rag, cases):
        self.rag, self.cases = rag, cases

    def run(self):
        records = []
        for case in self.cases:
            started = time.perf_counter()
            try:
                result = self.rag.ask(case["question"])
                error = None
            except Exception as exc:
                result, error = None, f"{type(exc).__name__}: {exc}"
            record = {
                "id": case.get("id"),
                "category": case.get("category"),
                "question": case["question"],
                "expected_verse_ids": case.get("expected_verse_ids", []),
                "answer": result.get("answer") if result else None,
                "query": result.get("query") if result else None,
                "plan": result.get("plan") if result else None,
                "execution": result.get("execution") if result else None,
                "judgment": result.get("judgment") if result else None,
                "attempts": result.get("attempts") if result else None,
                "retrieved_verse_ids": self._verse_ids(result),
                "latency_ms": round((time.perf_counter()-started)*1000, 2),
                "error": error
            }
            records.append(record)
        return records

    @staticmethod
    def _verse_ids(result):
        ids = []
        if not result:
            return ids
        def visit(v):
            if isinstance(v, dict):
                if v.get("verse") is not None:
                    x = str(v["verse"])
                    if x not in ids: ids.append(x)
                for child in v.values(): visit(child)
            elif isinstance(v, list):
                for child in v: visit(child)
        visit(result.get("execution", {}))
        return ids

    @staticmethod
    def save_jsonl(records, path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            for r in records:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

def load_cases(path):
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)
