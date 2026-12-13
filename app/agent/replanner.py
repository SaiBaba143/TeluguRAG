"""
Generic Replanner for Agentic RAG.

Fix:
The previous version called Planner._validate_and_build(), which is a private
implementation detail and may not exist in the installed planner.py.

This version is independent of Planner internals. It imports the public
ExecutionPlan/SearchTask data structures and validates the replanner JSON
locally.
"""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any

import requests

try:
    from .config import LLM_SERVER_URL
except ImportError:
    try:
        from config import LLM_SERVER_URL
    except ImportError:
        LLM_SERVER_URL = "http://127.0.0.1:8080"

try:
    from .planner import ExecutionPlan, SearchTask
except ImportError:
    from planner import ExecutionPlan, SearchTask


class ReplannerError(RuntimeError):
    pass


class Replanner:
    SYSTEM_PROMPT = r"""
You are the replanning component of a general-purpose Agentic RAG system.

The agent previously created a plan, executed retrieval tasks, and evaluated
the collected evidence. The evidence is insufficient or requires verification.

Create the NEXT execution plan only.

Do NOT answer the user's question.

Use:
- original question
- previous plan
- accumulated evidence
- evidence-judge reason
- missing information
- suggested follow-up searches

Rules:
1. Do not repeat information already adequately covered.
2. Search specifically for material missing from the current evidence.
3. If existing evidence is weak, formulate a better generic search.
4. If verification is required, create a verification task.
5. Do not invent sources, passages, facts, or document locations.
6. Do not assume a particular book unless supported by the question, plan,
   or evidence.
7. Keep new search tasks purposeful and limited.
8. Preserve dependencies between tasks when required.
9. The final answer will be produced by another component.

Return ONLY valid JSON:

{
  "task_type": "simple_lookup | multi_hop | comparison | synthesis | calculation | aggregation | source_discovery | mixed",
  "goal": "string",
  "information_needed": ["string"],
  "search_tasks": [
    {
      "objective": "string",
      "query": "string",
      "scope": "corpus | discovered_source | specified_source",
      "evidence_type": "semantic | lexical | structural | primary_source | commentary | mixed",
      "dependencies": []
    }
  ],
  "operations": [],
  "source_scope": "corpus | specified_source | discovered_sources | mixed",
  "requires_calculation": false,
  "requires_comparison": false,
  "requires_aggregation": false,
  "answer_requirements": [],
  "stop_condition": "string"
}
"""

    ALLOWED_TASK_TYPES = {
        "simple_lookup",
        "multi_hop",
        "comparison",
        "synthesis",
        "calculation",
        "aggregation",
        "source_discovery",
        "mixed",
    }

    def __init__(
        self,
        server_url: str = LLM_SERVER_URL,
        timeout: int = 120,
        temperature: float = 0.0,
        max_tokens: int = 1200,
    ):
        self.server_url = server_url.rstrip("/")
        self.timeout = timeout
        self.temperature = temperature
        self.max_tokens = max_tokens

    @staticmethod
    def _as_dict(value: Any) -> dict:
        if hasattr(value, "to_dict"):
            return value.to_dict()
        if hasattr(value, "__dict__"):
            return value.__dict__
        if isinstance(value, dict):
            return value
        raise ReplannerError("Expected object/dict.")

    @staticmethod
    def _as_tuple(value: Any) -> tuple[str, ...]:
        if value is None:
            return ()
        if isinstance(value, str):
            return (value,)
        if isinstance(value, (list, tuple)):
            return tuple(str(x) for x in value)
        raise ReplannerError("Expected list/string.")

    @staticmethod
    def _parse_json(text: str) -> dict:
        text = text.strip()

        if text.startswith("```"):
            lines = text.splitlines()[1:]
            if lines and lines[-1].strip().startswith("```"):
                lines = lines[:-1]
            text = "\n".join(lines).strip()

        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            start = text.find("{")
            end = text.rfind("}")
            if start < 0 or end <= start:
                raise ReplannerError("Replanner returned invalid JSON.")

            try:
                data = json.loads(text[start:end + 1])
            except json.JSONDecodeError as exc:
                raise ReplannerError(
                    "Replanner returned malformed JSON."
                ) from exc

        if not isinstance(data, dict):
            raise ReplannerError("Replanner JSON must be an object.")

        return data

    def _build_execution_plan(self, data: dict) -> ExecutionPlan:
        """
        Convert planner JSON to ExecutionPlan.

        This deliberately lives here instead of calling a private method on
        Planner. Planner and Replanner are independent LLM stages but share
        the same output schema.
        """

        required = (
            "task_type",
            "goal",
            "information_needed",
            "search_tasks",
            "operations",
            "source_scope",
        )

        missing = [key for key in required if key not in data]
        if missing:
            raise ReplannerError(
                f"Replanner output missing fields: {missing}"
            )

        task_type = str(data["task_type"])
        if task_type not in self.ALLOWED_TASK_TYPES:
            raise ReplannerError(
                f"Unknown task_type: {task_type}"
            )

        raw_tasks = data["search_tasks"]
        if not isinstance(raw_tasks, list):
            raise ReplannerError("search_tasks must be a list.")

        tasks = []

        for item in raw_tasks:
            if not isinstance(item, dict):
                raise ReplannerError(
                    "Every search task must be an object."
                )

            objective = item.get("objective")
            query = item.get("query")

            if not objective or not query:
                raise ReplannerError(
                    "Every search task requires objective and query."
                )

            tasks.append(
                SearchTask(
                    objective=str(objective),
                    query=str(query),
                    scope=str(item.get("scope", "corpus")),
                    evidence_type=str(
                        item.get("evidence_type", "semantic")
                    ),
                    dependencies=self._as_tuple(
                        item.get("dependencies", [])
                    ),
                )
            )

        return ExecutionPlan(
            task_type=task_type,
            goal=str(data["goal"]),
            information_needed=self._as_tuple(
                data["information_needed"]
            ),
            search_tasks=tuple(tasks),
            operations=self._as_tuple(data["operations"]),
            source_scope=str(data["source_scope"]),
            requires_calculation=bool(
                data.get("requires_calculation", False)
            ),
            requires_comparison=bool(
                data.get("requires_comparison", False)
            ),
            requires_aggregation=bool(
                data.get("requires_aggregation", False)
            ),
            answer_requirements=self._as_tuple(
                data.get("answer_requirements", [])
            ),
            stop_condition=str(
                data.get(
                    "stop_condition",
                    "Stop when sufficient evidence is available."
                )
            ),
        )

    def _build_prompt(
        self,
        question: str,
        previous_plan: Any,
        evidence: list[Any],
        judge_decision: Any,
    ) -> str:

        plan = self._as_dict(previous_plan)
        judge = self._as_dict(judge_decision)

        evidence_data = []

        for item in evidence:
            item = self._as_dict(item)

            evidence_data.append({
                "evidence_id": item.get("evidence_id"),
                "source": item.get("source"),
                "metadata": item.get("metadata", {}),
                "score": item.get("score"),
                "text": item.get("text", ""),
            })

        return (
            self.SYSTEM_PROMPT
            + "\n\nORIGINAL QUESTION:\n"
            + question
            + "\n\nPREVIOUS PLAN:\n"
            + json.dumps(
                plan,
                ensure_ascii=False,
                indent=2,
            )
            + "\n\nCOLLECTED EVIDENCE:\n"
            + json.dumps(
                evidence_data,
                ensure_ascii=False,
                indent=2,
            )
            + "\n\nEVIDENCE JUDGE:\n"
            + json.dumps(
                judge,
                ensure_ascii=False,
                indent=2,
            )
            + "\n\nNEXT PLAN JSON:\n"
        )

    def replan(
        self,
        question: str,
        previous_plan: Any,
        evidence: list[Any],
        judge_decision: Any,
    ) -> ExecutionPlan:

        if not question.strip():
            raise ValueError("Question cannot be empty.")

        prompt = self._build_prompt(
            question,
            previous_plan,
            evidence,
            judge_decision,
        )

        try:
            response = requests.post(
                f"{self.server_url}/completion",
                json={
                    "prompt": prompt,
                    "temperature": self.temperature,
                    "n_predict": self.max_tokens,
                },
                timeout=self.timeout,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise ReplannerError(
                f"LLM replanner request failed: {exc}"
            ) from exc

        raw = response.json().get("content", "")

        if not raw:
            raise ReplannerError(
                "Replanner returned an empty response."
            )

        data = self._parse_json(raw)

        return self._build_execution_plan(data)
