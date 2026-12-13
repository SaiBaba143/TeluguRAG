from query_aware_planner import QueryAwarePlanner


class TwoArgPlanner:
    def plan(self, question, query):
        return {"question": question, "query": query}


class OneArgPlanner:
    def plan(self, question):
        return {"question": question}


def main():
    query = {
        "intent": "structural_lookup",
        "grantha": "భగవద్గీత",
        "chapter": "1",
        "verse": "1.1",
        "requested_fields": ["speaker"],
    }

    result = QueryAwarePlanner(TwoArgPlanner()).plan(
        "భగవద్గీత మొదటి శ్లోకంలో ఎవరు మాట్లాడుతున్నారు?",
        query,
    )
    assert result["query"] == query

    result = QueryAwarePlanner(OneArgPlanner()).plan(
        "భగవద్గీత మొదటి శ్లోకంలో ఎవరు మాట్లాడుతున్నారు?",
        query,
    )
    assert "STRUCTURED QUERY UNDERSTANDING" in result["question"]
    assert "1.1" in result["question"]

    print("PASS: query-aware planner adapter")


if __name__ == "__main__":
    main()
