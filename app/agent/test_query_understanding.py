from query_understanding import QueryUnderstanding


class FakeLLM:
    def __init__(self, response):
        self.response = response

    def generate(self, prompt, **kwargs):
        return self.response


def main():
    response = """{
      "original_question": "ignored",
      "intent": "structural_lookup",
      "grantha": "భగవద్గీత",
      "chapter": "1",
      "chapter_title": null,
      "verse": "1.1",
      "verse_range": null,
      "entities": [],
      "requested_fields": ["speaker"],
      "relations": [],
      "temporal_or_sequence_reference": "మొదటి శ్లోకం",
      "search_terms": ["భగవద్గీత", "1.1"],
      "constraints": []
    }"""

    qu = QueryUnderstanding(FakeLLM(response))
    result = qu.analyze("భగవద్గీత మొదటి శ్లోకంలో ఎవరు మాట్లాడుతున్నారు?")

    assert result["intent"] == "structural_lookup"
    assert result["grantha"] == "భగవద్గీత"
    assert result["chapter"] == "1"
    assert result["verse"] == "1.1"
    assert result["requested_fields"] == ["speaker"]

    print("PASS: query understanding")


if __name__ == "__main__":
    main()
