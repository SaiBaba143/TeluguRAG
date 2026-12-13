from structural_retriever import StructuralRetriever


class SearchExecutor:
    """
    Executes planner tasks.

    - semantic_search -> existing Retriever + Reranker
    - structured_lookup -> StructuralRetriever + ContextBuilder

    The existing Retriever is intentionally unchanged.
    """

    def __init__(self, retriever, reranker, context_builder):
        self.retriever = retriever
        self.reranker = reranker
        self.context_builder = context_builder
        self.structural_retriever = StructuralRetriever(
            context_builder.all_chunks
        )

    def execute_task(self, task, retrieval_top_k=15, rerank_top_k=5):
        task_type = task.get("task_type", "semantic_search")
        query = task.get("query", "")

        if task_type == "structured_lookup":
            return self._execute_structured(task)

        # Generic semantic path remains exactly the old path.
        results = self.retriever.search(
            query,
            top_k=retrieval_top_k,
        )

        reranked = self.reranker.rerank(
            query,
            results,
            top_k=rerank_top_k,
        )

        expanded = self.context_builder.expand(reranked)

        return {
            "task_type": task_type,
            "query": query,
            "results": expanded,
        }

    def _execute_structured(self, task):
        results = self.structural_retriever.search(
            grantha=task.get("grantha"),
            chapter=task.get("chapter"),
            verse=task.get("verse"),
            verse_range=task.get("verse_range"),
            requested_fields=task.get("requested_fields"),
            top_k=task.get("top_k", 20),
        )

        expanded = self.context_builder.expand(results)

        return {
            "task_type": "structured_lookup",
            "query": task.get("query", ""),
            "results": expanded,
        }

    def execute_plan(self, plan, retrieval_top_k=15, rerank_top_k=5):
        task_results = []

        for task in getattr(plan, "search_tasks", plan.get("tasks", [])):
            task_results.append(
                self.execute_task(
                    task,
                    retrieval_top_k=retrieval_top_k,
                    rerank_top_k=rerank_top_k,
                )
            )

        combined = self.context_builder.merge_task_results(task_results)

        return {
            "task_type": plan.get("task_type")
                if isinstance(plan, dict)
                else getattr(plan, "task_type", None),
            "reason": plan.get("reason")
                if isinstance(plan, dict)
                else getattr(plan, "reason", None),
            "tasks": task_results,
            "context": combined,
        }
