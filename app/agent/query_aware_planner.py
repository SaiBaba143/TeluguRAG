import inspect


class QueryAwarePlanner:
    """Uses deterministic plans for structural requests and the existing
    planner only when a question genuinely needs multi-step planning."""

    def __init__(self, planner):
        self.planner = planner

    def plan(self, question, query=None):
        query = query or {}
        if (query.get("intent") == "structural_lookup"
                and query.get("chapter")
                and (query.get("verse") or query.get("verse_range"))):
            from app.agent.planner import ExecutionPlan, SearchTask

            task = SearchTask(
                objective="Retrieve the requested source passage and requested fields.",
                query=" ".join(query.get("search_terms") or [question]),
                scope="specified_source" if query.get("grantha") else "corpus",
                evidence_type="structural",
                task_type="structured_lookup",
                grantha=query.get("grantha"),
                chapter=str(query["chapter"]),
                verse=str(query["verse"]) if query.get("verse") else None,
                verse_range=query.get("verse_range"),
                requested_fields=tuple(query.get("requested_fields") or ["shloka", "translation"]),
                top_k=20,
            )
            return ExecutionPlan(
                task_type="simple_lookup",
                goal="Retrieve the requested source passage.",
                information_needed=tuple(query.get("requested_fields") or ["shloka", "translation"]),
                search_tasks=(task,),
                operations=("retrieve", "format"),
                source_scope="specified_source" if query.get("grantha") else "corpus",
                answer_requirements=("Use retrieved evidence only.",),
            )

        method = self.planner.plan
        try:
            params = inspect.signature(method).parameters
        except (TypeError, ValueError):
            params = {}
        if len(params) >= 2:
            return method(question, query)
        return method(question + "\n\nStructured query information:\n" + str(query))
