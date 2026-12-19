
from __future__ import annotations

import json
import time
from pathlib import Path
from dataclasses import asdict, is_dataclass
import traceback


def json_serializer(obj):
    """Convert custom Python objects into JSON-compatible values."""

    if is_dataclass(obj):
        return asdict(obj)

    if hasattr(obj, "to_dict"):
        return obj.to_dict()

    if isinstance(obj, Path):
        return str(obj)

    if isinstance(obj, (set, tuple)):
        return list(obj)

    if hasattr(obj, "__dict__"):
        return obj.__dict__

    raise TypeError(
        f"Object of type {type(obj).__name__} is not JSON serializable"
    )


class BenchmarkRunner:

    def __init__(self, rag, cases):
        self.rag = rag
        self.cases = cases

    def run(self):
        records = []

        for index, case in enumerate(self.cases, start=1):

            question = case["question"]

            print(
                f"\n[{index}/{len(self.cases)}] "
                f"Starting: {question}",
                flush=True
            )

            started = time.perf_counter()

            try:
                result = self.rag.ask(question)
                error = None

            except Exception as exc:
                traceback.print_exc()
                result = None
                error = f"{type(exc).__name__}: {exc}"

                print(f"ERROR: {error}", flush=True)

            latency = round(
                (time.perf_counter() - started) * 1000,
                2
            )

            record = {
                "id": case.get("id"),
                "category": case.get("category"),
                "question": question,
                "expected_verse_ids": case.get(
                    "expected_verse_ids", []
                ),
                "answer": result.get("answer") if result else None,
                "query": result.get("query") if result else None,
                "plan": result.get("plan") if result else None,
                "execution": result.get("execution") if result else None,
                "judgment": result.get("judgment") if result else None,
                "attempts": result.get("attempts") if result else None,
                "retrieved_verse_ids": self._verse_ids(result),
                "latency_ms": latency,
                "error": error
            }

            records.append(record)

            print(
                f"[{index}/{len(self.cases)}] "
                f"Completed in {latency / 1000:.2f} seconds",
                flush=True
            )

        return records

    @staticmethod
    def _verse_ids(result):
        ids = []

        if not result:
            return ids

        def visit(value):
            if isinstance(value, dict):

                if value.get("verse") is not None:
                    verse_id = str(value["verse"])

                    if verse_id not in ids:
                        ids.append(verse_id)

                for child in value.values():
                    visit(child)

            elif isinstance(value, list):
                for child in value:
                    visit(child)

        visit(result.get("execution", {}))

        return ids

    @staticmethod
    def save_jsonl(records, path):

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        with path.open("w", encoding="utf-8") as f:

            for record in records:
                f.write(
                    json.dumps(
                        record,
                        ensure_ascii=False,
                        default=json_serializer
                    ) + "\n"
                )


def load_cases(path):

    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)
