class SearchExecutor:
    """Routes semantic, structural, and multi-hop planner tasks."""
    def __init__(self, retriever, reranker, context_builder,
                 structural_retriever=None, multihop_executor=None):
        self.retriever = retriever
        self.reranker = reranker
        self.context_builder = context_builder
        self.structural_retriever = structural_retriever
        self.multihop_executor = multihop_executor

    def execute_task(self, task, retrieval_top_k=15, rerank_top_k=5):
        kind = self._get(task, "task_type", "semantic_search")
        if kind == "structured_lookup":
            return self._structured(task)
        if kind == "multi_hop":
            if self.multihop_executor is None:
                raise RuntimeError("MultiHopExecutor is not configured")
            return self.multihop_executor.execute(
                self._get(task, "hops", []),
                retrieval_top_k=retrieval_top_k,
                rerank_top_k=rerank_top_k,
            )
        return self._semantic(task, retrieval_top_k, rerank_top_k)

    def _semantic(self, task, retrieval_top_k, rerank_top_k):
        query = self._get(task, "query", "")
        results = self.retriever.search(query, top_k=retrieval_top_k)
        ranked = self.reranker.rerank(query, results, top_k=rerank_top_k)
        return {"task_type": "semantic_search", "query": query,
                "results": self.context_builder.expand(ranked)}

    def _structured(self, task):
        if self.structural_retriever is None:
            raise RuntimeError("StructuralRetriever is not configured")
        results = self.structural_retriever.search(
            grantha=self._get(task, "grantha"),
            chapter=self._get(task, "chapter"),
            verse=self._get(task, "verse"),
            verse_range=self._get(task, "verse_range"),
            requested_fields=self._get(task, "requested_fields", []),
            top_k=self._get(task, "top_k", 20),
        )
        return {"task_type": "structured_lookup",
                "query": self._get(task, "query", ""),
                "results": self.context_builder.expand(results)}

    def execute_plan(self, plan, retrieval_top_k=15, rerank_top_k=5):
        tasks = plan.get("tasks", []) if isinstance(plan, dict) else getattr(plan, "search_tasks", [])
        task_results = [
            self.execute_task(t, retrieval_top_k, rerank_top_k) for t in tasks
        ]
        return {
            "task_type": self._get(plan, "task_type"),
            "reason": self._get(plan, "reason"),
            "tasks": task_results,
            "context": self.context_builder.merge_task_results(task_results),
        }

    @staticmethod
    def _get(obj, key, default=None):
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)
