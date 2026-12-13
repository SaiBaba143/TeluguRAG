from query_to_search_plan import QueryToSearchPlan


def main():
    query = {
        "original_question": "భగవద్గీత మొదటి శ్లోకంలో ఎవరు మాట్లాడుతున్నారు?",
        "intent": "structural_lookup",
        "grantha": "భగవద్గీత",
        "chapter": "1",
        "verse": "1.1",
        "verse_range": None,
        "entities": [],
        "requested_fields": ["speaker"],
        "relations": [],
        "constraints": [],
    }

    plan = QueryToSearchPlan().build(query)

    assert plan["tasks"][0]["task_type"] == "structured_lookup"
    assert plan["tasks"][0]["verse"] == "1.1"
    assert "speaker" in plan["tasks"][0]["requested_fields"]

    print("PASS: query -> generic search plan")


if __name__ == "__main__":
    main()
