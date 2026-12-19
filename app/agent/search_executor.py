"""Routes planner tasks through semantic, structural, and multi-hop retrieval."""


class SearchExecutor:
    def __init__(self, retriever, reranker, context_builder,
                 structural_retriever=None, multihop_executor=None, metadata_router=None):
        self.retriever = retriever
        self.reranker = reranker
        self.context_builder = context_builder
        self.structural_retriever = structural_retriever
        self.multihop_executor = multihop_executor
        self.metadata_router = metadata_router

    def execute_task(self, task, retrieval_top_k=15, rerank_top_k=5):
        kind = self._get(task, "task_type")
        if not kind:
            evidence_type = self._get(task, "evidence_type", "semantic")
            kind = "structured_lookup" if evidence_type == "structural" else "semantic_search"

        if kind == "structured_lookup":
            return self._structured(task)
        if kind == "multi_hop":
            if self.multihop_executor is None:
                raise RuntimeError("MultiHopExecutor is not configured")
            result = self.multihop_executor.execute(
                self._get(task, "hops", []),
                retrieval_top_k=retrieval_top_k,
                rerank_top_k=rerank_top_k,
            )
            chunks = result.get("context", [])
            # ContextBuilder.merge_task_results consumes the 'expanded' key.
            return {
                "task_type": "multi_hop",
                "query": self._get(task, "query", ""),
                "hops": result.get("hops", []),
                "results": chunks,
                "expanded": chunks,
            }
        if kind != "semantic_search":
            raise ValueError(f"Unsupported search task_type: {kind}")
        return self._semantic(task, retrieval_top_k, rerank_top_k)

    def _semantic(self, task, retrieval_top_k, rerank_top_k):
        query = self._get(task, "query", "")
        if self.metadata_router:
            route = self.metadata_router.route(query)
            results = self.retriever.search(
                query, top_k=retrieval_top_k, metadata_filters=route.get("filters")
            )
        else:
            route = {"filters": None, "matches": [], "enabled": False}
            results = self.retriever.search(query, top_k=retrieval_top_k)
        ranked = self.reranker.rerank(query, results, top_k=rerank_top_k)
        expanded = self.context_builder.expand(ranked)
        return {
            "task_type": "semantic_search",
            "query": query,
            "results": expanded,
            "expanded": expanded,
            "metadata_route": route,
        }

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
        expanded = self.context_builder.expand(results)
        return {
            "task_type": "structured_lookup",
            "query": self._get(task, "query", ""),
            "results": expanded,
            "expanded": expanded,
        }

    def execute_plan(self, plan, retrieval_top_k=15, rerank_top_k=5):
        if isinstance(plan, dict):
            tasks = plan.get("search_tasks", plan.get("tasks", []))
        else:
            tasks = getattr(plan, "search_tasks", getattr(plan, "tasks", []))

        task_results = [
            self.execute_task(task, retrieval_top_k, rerank_top_k)
            for task in tasks
        ]
        combined = self.context_builder.merge_task_results(task_results)
        return {
            "task_type": self._get(plan, "task_type"),
            "reason": self._get(plan, "reason", self._get(plan, "goal")),
            "tasks": task_results,
            "context": combined,
        }

    @staticmethod
    def _get(obj, key, default=None):
        if isinstance(obj, dict):
            return obj.get(key, default)
        return getattr(obj, key, default)
