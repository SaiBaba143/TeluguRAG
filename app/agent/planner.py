"""LLM-based generic planner for the Agentic RAG pipeline."""
from __future__ import annotations
import json
from dataclasses import dataclass, asdict
from typing import Any
import requests

try:
    from .config import LLM_SERVER_URL
except ImportError:
    try:
        from app.config import LLM_SERVER_URL
    except ImportError:
        LLM_SERVER_URL = "http://127.0.0.1:8080"

@dataclass
class SearchTask:
    objective: str
    query: str
    scope: str = "corpus"
    evidence_type: str = "semantic"
    dependencies: tuple[str, ...] = ()

@dataclass
class ExecutionPlan:
    task_type: str
    goal: str
    information_needed: tuple[str, ...]
    search_tasks: tuple[SearchTask, ...]
    operations: tuple[str, ...]
    source_scope: str = "corpus"
    requires_calculation: bool = False
    requires_comparison: bool = False
    requires_aggregation: bool = False
    answer_requirements: tuple[str, ...] = ()
    stop_condition: str = "Stop when sufficient evidence has been collected to answer without unsupported claims."

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["search_tasks"] = [asdict(x) for x in self.search_tasks]
        return d

class PlannerError(RuntimeError):
    pass

class Planner:
    SYSTEM_PROMPT = r'''You are the planning component of a general-purpose Agentic RAG system.

Do NOT answer the user's question. Create an execution plan for another component that will retrieve evidence, use tools, reason over evidence, and produce the final answer.

The corpus can contain unrelated books, scriptures, commentaries, technical documents, historical texts, tables, and other document types.

Rules:
1. Do not assume a source unless the user specifies it or the question provides enough information to identify it.
2. Never invent facts, sources, citations, passages, or locations.
3. Treat retrieval as iterative when several pieces of evidence are needed.
4. Identify dependencies between search tasks.
5. Distinguish lookup, multi-hop reasoning, comparison, synthesis, calculation, aggregation, source discovery, and mixed tasks.
6. For deep questions, state what must be known before answering.
7. Search queries should express concepts to retrieve, not fabricated quotations.
8. Prefer primary/source evidence when the question asks what a source says. Use commentary/secondary evidence when interpretation is needed.
9. If evidence is insufficient, the executor should search again rather than hallucinate.
10. Keep the plan generic; do not create rules for exact question wording.

Return ONLY valid JSON with this schema:
{
  "task_type": "simple_lookup | multi_hop | comparison | synthesis | calculation | aggregation | source_discovery | mixed",
  "goal": "string",
  "information_needed": ["string"],
  "search_tasks": [{
    "objective": "string",
    "query": "string",
    "scope": "corpus | discovered_source | specified_source",
    "evidence_type": "semantic | lexical | structural | primary_source | commentary | mixed",
    "dependencies": ["search task objective or empty"]
  }],
  "operations": ["retrieve", "retrieve_iteratively", "compare", "calculate", "aggregate", "chronological_order", "group_evidence", "verify", "synthesize"],
  "source_scope": "corpus | specified_source | discovered_sources | mixed",
  "requires_calculation": true,
  "requires_comparison": true,
  "requires_aggregation": false,
  "answer_requirements": ["string"],
  "stop_condition": "string"
}
Use only necessary operations.'''

    def __init__(self, server_url: str = LLM_SERVER_URL, timeout: int = 120,
                 temperature: float = 0.0, max_tokens: int = 1200):
        self.server_url = server_url.rstrip("/")
        self.timeout = timeout
        self.temperature = temperature
        self.max_tokens = max_tokens

    def _call_llm(self, question: str) -> str:
        prompt = self.SYSTEM_PROMPT + "\n\nUSER QUESTION:\n" + question.strip() + "\n\nJSON PLAN:\n"
        try:
            r = requests.post(f"{self.server_url}/completion", json={
                "prompt": prompt, "temperature": self.temperature,
                "n_predict": self.max_tokens
            }, timeout=self.timeout)
            r.raise_for_status()
        except requests.RequestException as exc:
            raise PlannerError(f"LLM planner request failed: {exc}") from exc
        text = r.json().get("content", "").strip()
        if not text:
            raise PlannerError("LLM returned an empty planner response.")
        return text

    @staticmethod
    def _extract_json(text: str) -> dict[str, Any]:
        cleaned = text.strip()
        if cleaned.startswith("```"):
            lines = cleaned.splitlines()[1:]
            if lines and lines[-1].strip().startswith("```"):
                lines = lines[:-1]
            cleaned = "\n".join(lines).strip()
        try:
            obj = json.loads(cleaned)
        except json.JSONDecodeError:
            a, b = cleaned.find("{"), cleaned.rfind("}")
            if a < 0 or b <= a:
                raise PlannerError("Planner did not return valid JSON.")
            try:
                obj = json.loads(cleaned[a:b+1])
            except json.JSONDecodeError as exc:
                raise PlannerError("Planner returned malformed JSON.") from exc
        if not isinstance(obj, dict):
            raise PlannerError("Planner JSON must be an object.")
        return obj

    @staticmethod
    def _tuple(value: Any) -> tuple[str, ...]:
        if value is None: return ()
        if isinstance(value, str): return (value,)
        if isinstance(value, list): return tuple(str(x) for x in value)
        raise PlannerError(f"Expected list/string, got {type(value).__name__}")

    def _build(self, p: dict[str, Any]) -> ExecutionPlan:
        required = ["task_type", "goal", "information_needed", "search_tasks", "operations", "source_scope"]
        missing = [x for x in required if x not in p]
        if missing: raise PlannerError(f"Planner response is missing fields: {missing}")
        allowed = {"simple_lookup","multi_hop","comparison","synthesis","calculation","aggregation","source_discovery","mixed"}
        if p["task_type"] not in allowed: raise PlannerError(f"Unknown task_type: {p['task_type']}")
        tasks = []
        for item in p["search_tasks"]:
            if not isinstance(item, dict) or not item.get("objective") or not item.get("query"):
                raise PlannerError("Every search task needs objective and query.")
            tasks.append(SearchTask(
                objective=str(item["objective"]), query=str(item["query"]),
                scope=str(item.get("scope", "corpus")),
                evidence_type=str(item.get("evidence_type", "semantic")),
                dependencies=self._tuple(item.get("dependencies", []))))
        return ExecutionPlan(
            task_type=str(p["task_type"]), goal=str(p["goal"]),
            information_needed=self._tuple(p["information_needed"]),
            search_tasks=tuple(tasks), operations=self._tuple(p["operations"]),
            source_scope=str(p["source_scope"]),
            requires_calculation=bool(p.get("requires_calculation", False)),
            requires_comparison=bool(p.get("requires_comparison", False)),
            requires_aggregation=bool(p.get("requires_aggregation", False)),
            answer_requirements=self._tuple(p.get("answer_requirements", [])),
            stop_condition=str(p.get("stop_condition", "Stop when sufficient evidence is collected.")))

    def plan(self, question: str) -> ExecutionPlan:
        if not question or not question.strip(): raise ValueError("Question cannot be empty.")
        return self._build(self._extract_json(self._call_llm(question)))

if __name__ == "__main__":
    planner = Planner()
    try:
        print(json.dumps(planner.plan(input("Question: ")).to_dict(), ensure_ascii=False, indent=2))
    except Exception as exc:
        print(f"Planner error: {exc}")
