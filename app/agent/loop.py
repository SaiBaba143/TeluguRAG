"""
Bounded Agentic RAG control loop — Step 4.

This module connects:
    Planner -> Executor -> EvidenceJudge -> Replanner -> Executor ...

It intentionally does not provide actual retrieval tools yet.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

try:
    from .planner import Planner
    from .executor import AgentExecutor, AgentState
    from .judge import EvidenceJudge, EvidenceDecision
    from .replanner import Replanner
    from .tools import ToolRegistry
except ImportError:
    from planner import Planner
    from executor import AgentExecutor, AgentState
    from judge import EvidenceJudge, EvidenceDecision
    from replanner import Replanner
    from tools import ToolRegistry


@dataclass
class AgentRun:
    question: str
    states: list[AgentState] = field(default_factory=list)
    decisions: list[EvidenceDecision] = field(default_factory=list)

    @property
    def final_evidence(self):
        seen = set()
        result = []
        for state in self.states:
            for item in state.all_evidence:
                if item.evidence_id not in seen:
                    result.append(item)
                    seen.add(item.evidence_id)
        return result


class AgentLoop:
    def __init__(
        self,
        registry: ToolRegistry,
        planner: Planner,
        judge: EvidenceJudge,
        replanner: Replanner,
        max_iterations: int = 3,
    ):
        if max_iterations < 1:
            raise ValueError("max_iterations must be >= 1")

        self.registry = registry
        self.planner = planner
        self.judge = judge
        self.replanner = replanner
        self.executor = AgentExecutor(registry)
        self.max_iterations = max_iterations

    def run(self, question: str) -> AgentRun:
        run = AgentRun(question=question)

        plan = self.planner.plan(question)

        for iteration in range(self.max_iterations):
            state = self.executor.execute(question, plan)
            run.states.append(state)

            decision = self.judge.judge(
                question,
                plan,
                run.final_evidence,
            )
            run.decisions.append(decision)

            if decision.sufficient:
                return run

            if iteration == self.max_iterations - 1:
                # Do not silently answer with insufficient evidence.
                return run

            plan = self.replanner.replan(
                question,
                plan,
                run.final_evidence,
                decision,
            )

        return run
