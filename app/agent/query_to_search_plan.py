class QueryToSearchPlan:
    """
    Converts the Query Understanding output into a generic search-plan
    description.

    This is intentionally not a Retriever. It tells the existing Planner
    what evidence should be searched for.
    """

    def build(self, query):
        tasks = []

        structural = any([
            query.get("grantha"),
            query.get("chapter"),
            query.get("verse"),
            query.get("verse_range"),
            query.get("requested_fields"),
        ])

        if structural:
            parts = []

            if query.get("grantha"):
                parts.append(query["grantha"])
            if query.get("chapter"):
                parts.append(f"chapter {query['chapter']}")
            if query.get("verse"):
                parts.append(f"verse {query['verse']}")
            if query.get("verse_range"):
                parts.append(f"verses {query['verse_range']}")

            for field in query.get("requested_fields", []):
                parts.append(field)

            tasks.append({
                "task_type": "structured_lookup",
                "query": " ".join(parts),
                "grantha": query.get("grantha"),
                "chapter": query.get("chapter"),
                "verse": query.get("verse"),
                "verse_range": query.get("verse_range"),
                "requested_fields": query.get("requested_fields", []),
            })

        if query.get("entities") or query.get("relations"):
            tasks.append({
                "task_type": "entity_relation",
                "query": " ".join(
                    query.get("entities", [])
                    + query.get("relations", [])
                ),
                "entities": query.get("entities", []),
                "relations": query.get("relations", []),
            })

        if not tasks or query.get("intent") in {"semantic_qa", "multi_hop"}:
            tasks.append({
                "task_type": "semantic_search",
                "query": query["original_question"],
            })

        return {
            "intent": query.get("intent", "unknown"),
            "tasks": tasks,
            "constraints": query.get("constraints", []),
        }
