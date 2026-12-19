"""LLM-based planner for semantic, structural, and multi-hop RAG retrieval."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any

try:
    from app.llm import LLM
except ImportError:
    try:
        from ..llm import LLM
    except ImportError:
        from llm import LLM


@dataclass
class SearchTask:
    objective: str
    query: str
    scope: str = "corpus"
    evidence_type: str = "semantic"
    dependencies: tuple[str, ...] = ()
    task_type: str = "semantic_search"
    grantha: str | None = None
    chapter: str | None = None
    verse: str | None = None
    verse_range: str | None = None
    requested_fields: tuple[str, ...] = ()
    top_k: int = 20
    hops: tuple[dict[str, Any], ...] = ()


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
    stop_condition: str = (
        "Stop when sufficient evidence has been collected "
        "to answer without unsupported claims."
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PlannerError(RuntimeError):
    pass


class Planner:
    SYSTEM_PROMPT = r'''You are the planning component of a general-purpose Agentic RAG system.

Do NOT answer the user's question. Return ONLY valid JSON. Plan retrieval tasks for the executor.

The corpus may contain scriptures, books, commentaries, technical documents, and other sources.
Never invent sources, metadata, quotations, or evidence. Prefer primary source evidence when asked what a source says.

Choose the retrieval route for EACH search task:
- "semantic_search": conceptual or natural-language retrieval.
- "structured_lookup": use only when exact metadata is known or can be extracted from the question. Include applicable grantha, chapter, verse or verse_range, and requested_fields.
- "multi_hop": use for dependent retrieval where later hops need earlier evidence. Put the ordered hop tasks in "hops". Each hop must have task_type (semantic_search or structured_lookup), query, and optional structural fields. A later hop may use query_template containing {hop_context}.

Return this JSON schema:
{
  "task_type": "simple_lookup | multi_hop | comparison | synthesis | calculation | aggregation | source_discovery | mixed",
  "goal": "string",
  "information_needed": ["string"],
  "search_tasks": [{
    "objective": "string",
    "query": "string",
    "task_type": "semantic_search | structured_lookup | multi_hop",
    "scope": "corpus | discovered_source | specified_source",
    "evidence_type": "semantic | lexical | structural | primary_source | commentary | mixed",
    "dependencies": ["search task objective"],
    "grantha": null,
    "chapter": null,
    "verse": null,
    "verse_range": null,
    "requested_fields": [],
    "top_k": 20,
    "hops": []
  }],
  "operations": ["retrieve", "retrieve_iteratively", "compare", "calculate", "aggregate", "verify", "synthesize"],
  "source_scope": "corpus | specified_source | discovered_sources | mixed",
  "requires_calculation": false,
  "requires_comparison": false,
  "requires_aggregation": false,
  "answer_requirements": ["string"],
  "stop_condition": "string"
}
Use only necessary operations and tasks. For a multi-hop task, use one search task with an ordered non-empty hops array. Do not put multiple independent hops into separate dependent tasks unless appropriate.'''

    def __init__(self, llm: LLM | None = None, temperature: float = 0.0,
                 max_tokens: int = 1400):
        self.llm = llm if llm is not None else LLM()
        self.temperature = temperature
        self.max_tokens = max_tokens

    def _call_llm(self, question: str) -> str:
        prompt = self.SYSTEM_PROMPT + "\n\nUSER QUESTION:\n" + question.strip() + "\n\nJSON PLAN:\n"
        try:
            response = self.llm.generate(
                prompt, temperature=self.temperature, max_tokens=self.max_tokens
            )
        except Exception as exc:
            raise PlannerError(f"LLM planner request failed: {exc}") from exc
        if not response or not str(response).strip():
            raise PlannerError("LLM returned an empty planner response.")
        return str(response).strip()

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
            start, end = cleaned.find("{"), cleaned.rfind("}")
            if start < 0 or end <= start:
                raise PlannerError("Planner did not return valid JSON.")
            try:
                obj = json.loads(cleaned[start:end + 1])
            except json.JSONDecodeError as exc:
                raise PlannerError("Planner returned malformed JSON.") from exc
        if not isinstance(obj, dict):
            raise PlannerError("Planner JSON must be an object.")
        return obj

    @staticmethod
    def _tuple(value: Any) -> tuple[str, ...]:
        if value is None:
            return ()
        if isinstance(value, str):
            return (value,)
        if isinstance(value, (list, tuple)):
            return tuple(str(x) for x in value)
        raise PlannerError(f"Expected list/string, got {type(value).__name__}")

    def _build(self, p: dict[str, Any]) -> ExecutionPlan:
        required = ("task_type", "goal", "information_needed", "search_tasks", "operations", "source_scope")
        missing = [key for key in required if key not in p]
        if missing:
            raise PlannerError(f"Planner response is missing fields: {missing}")

        allowed_plan_types = {
            "simple_lookup", "multi_hop", "comparison", "synthesis",
            "calculation", "aggregation", "source_discovery", "mixed",
        }
        if p["task_type"] not in allowed_plan_types:
            raise PlannerError(f"Unknown task_type: {p['task_type']}")
        if not isinstance(p["search_tasks"], list):
            raise PlannerError("search_tasks must be a list.")

        tasks: list[SearchTask] = []
        allowed_task_types = {"semantic_search", "structured_lookup", "multi_hop"}
        for item in p["search_tasks"]:
            if not isinstance(item, dict) or not item.get("objective") or not item.get("query"):
                raise PlannerError("Every search task needs objective and query.")

            hops = item.get("hops") or []
            if not isinstance(hops, list) or any(not isinstance(hop, dict) for hop in hops):
                raise PlannerError("hops must be a list of objects.")

            task_type = item.get("task_type")
            if not task_type:
                if hops:
                    task_type = "multi_hop"
                elif item.get("evidence_type") == "structural" or any(
                    item.get(k) is not None for k in ("grantha", "chapter", "verse", "verse_range")
                ):
                    task_type = "structured_lookup"
                else:
                    task_type = "semantic_search"
            if task_type not in allowed_task_types:
                raise PlannerError(f"Unknown search task_type: {task_type}")
            if task_type == "multi_hop" and not hops:
                raise PlannerError("A multi_hop task must contain a non-empty hops list.")

            tasks.append(SearchTask(
                objective=str(item["objective"]),
                query=str(item["query"]),
                scope=str(item.get("scope", "corpus")),
                evidence_type=str(item.get("evidence_type", "semantic")),
                dependencies=self._tuple(item.get("dependencies", [])),
                task_type=task_type,
                grantha=item.get("grantha"),
                chapter=item.get("chapter"),
                verse=item.get("verse"),
                verse_range=item.get("verse_range"),
                requested_fields=self._tuple(item.get("requested_fields", [])),
                top_k=int(item.get("top_k", 20)),
                hops=tuple(hops),
            ))

        return ExecutionPlan(
            task_type=str(p["task_type"]),
            goal=str(p["goal"]),
            information_needed=self._tuple(p["information_needed"]),
            search_tasks=tuple(tasks),
            operations=self._tuple(p["operations"]),
            source_scope=str(p["source_scope"]),
            requires_calculation=bool(p.get("requires_calculation", False)),
            requires_comparison=bool(p.get("requires_comparison", False)),
            requires_aggregation=bool(p.get("requires_aggregation", False)),
            answer_requirements=self._tuple(p.get("answer_requirements", [])),
            stop_condition=str(p.get("stop_condition", "Stop when sufficient evidence is collected.")),
        )

    def plan(self, question: str) -> ExecutionPlan:
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")
        return self._build(self._extract_json(self._call_llm(question)))
