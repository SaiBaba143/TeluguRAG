"""
Regression test for the original error:

AttributeError:
'Planner' object has no attribute '_validate_and_build'

This test uses a fake Planner-like environment and verifies that Replanner
does not need Planner._validate_and_build().
"""

from replanner import Replanner


class DummySearchTask:
    def __init__(
        self,
        objective,
        query,
        scope="corpus",
        evidence_type="semantic",
        dependencies=(),
    ):
        self.objective = objective
        self.query = query
        self.scope = scope
        self.evidence_type = evidence_type
        self.dependencies = dependencies


class DummyExecutionPlan:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


def main():
    # Monkey-patch the imported schema classes so this test is independent
    # of the exact planner implementation installed by the user.
    import replanner

    replanner.SearchTask = DummySearchTask
    replanner.ExecutionPlan = DummyExecutionPlan

    r = Replanner()

    raw = {
        "task_type": "multi_hop",
        "goal": "Find missing evidence.",
        "information_needed": ["B"],
        "search_tasks": [{
            "objective": "Find B",
            "query": "concept B",
            "scope": "corpus",
            "evidence_type": "semantic",
            "dependencies": [],
        }],
        "operations": ["retrieve", "synthesize"],
        "source_scope": "corpus",
        "requires_calculation": False,
        "requires_comparison": False,
        "requires_aggregation": False,
        "answer_requirements": ["Ground answer in evidence"],
        "stop_condition": "Sufficient evidence is available.",
    }

    plan = r._build_execution_plan(raw)

    assert plan.task_type == "multi_hop"
    assert len(plan.search_tasks) == 1
    assert plan.search_tasks[0].query == "concept B"

    # Most importantly: no Planner object and no private method are involved.
    print("PASS: replanner no longer depends on Planner._validate_and_build")
    print("PASS: replanner JSON -> ExecutionPlan conversion")


if __name__ == "__main__":
    main()
