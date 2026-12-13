class MultiHopPlanBuilder:
    """
    Builds generic multi-hop tasks from a structured query.

    The builder does not know individual questions. The Planner/LLM is
    expected to describe the evidence dependencies in `hops`.
    """

    def build(self, query):
        hops = query.get("hops", [])

        if not hops:
            raise ValueError(
                "A multi-hop query requires an explicit generic hop plan."
            )

        return {
            "task_type": "multi_hop",
            "reason": "Multiple evidence pieces are required.",
            "hops": hops,
        }
