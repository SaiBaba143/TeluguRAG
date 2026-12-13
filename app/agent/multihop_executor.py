class MultiHopExecutor:
    """
    Executes a sequence of generic evidence-search hops.

    Each hop can use:
      - structured_lookup
      - semantic_search

    Later hops may refer to evidence discovered by earlier hops through
    the `hop_context` supplied to the query template.
    """

    def __init__(self, search_executor):
        self.search_executor = search_executor

    def execute(self, hops, retrieval_top_k=15, rerank_top_k=5):
        hop_results = []
        accumulated = []

        for index, hop in enumerate(hops, 1):
            task = self._materialize_task(hop, accumulated)

            result = self.search_executor.execute_task(
                task,
                retrieval_top_k=retrieval_top_k,
                rerank_top_k=rerank_top_k,
            )

            chunks = result.get("results", [])
            hop_results.append({
                "hop": index,
                "task": task,
                "result": result,
            })
            accumulated.extend(chunks)

        return {
            "hops": hop_results,
            "context": self._dedupe(accumulated),
        }

    @staticmethod
    def _materialize_task(hop, accumulated):
        task = dict(hop)

        template = task.get("query_template")
        if template:
            previous = MultiHopExecutor._summarize(accumulated)
            task["query"] = template.format(hop_context=previous)

        task.pop("query_template", None)
        return task

    @staticmethod
    def _summarize(chunks):
        pieces = []

        for chunk in chunks:
            pieces.append(
                "[verse={verse}, speaker={speaker}, type={kind}] {text}".format(
                    verse=chunk.get("verse", ""),
                    speaker=chunk.get("speaker", ""),
                    kind=chunk.get("chunk_type", ""),
                    text=chunk.get("text", "").strip(),
                )
            )

        return "\n".join(pieces)

    @staticmethod
    def _dedupe(chunks):
        output = []
        seen = set()

        for chunk in chunks:
            key = chunk.get("chunk_id")

            if key is None:
                key = (
                    chunk.get("verse"),
                    chunk.get("chunk_type"),
                    chunk.get("text", ""),
                )

            if key not in seen:
                seen.add(key)
                output.append(chunk)

        return output
