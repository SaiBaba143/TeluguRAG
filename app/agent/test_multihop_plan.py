from multihop_plan import MultiHopPlanBuilder


def main():
    query = {
        "intent": "multi_hop",
        "hops": [
            {
                "task_type": "structured_lookup",
                "query": "verse 1.1",
                "grantha": "భగవద్గీత",
                "chapter": "1",
                "verse": "1.1",
                "requested_fields": ["speaker"],
            },
            {
                "task_type": "semantic_search",
                "query_template": "What happened after: {hop_context}",
            },
        ],
    }

    plan = MultiHopPlanBuilder().build(query)

    assert plan["task_type"] == "multi_hop"
    assert len(plan["hops"]) == 2

    print("PASS: multi-hop plan")


if __name__ == "__main__":
    main()
