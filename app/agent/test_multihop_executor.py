from multihop_executor import MultiHopExecutor


class FakeSearchExecutor:
    def execute_task(self, task, **kwargs):
        if task["query"] == "first evidence":
            return {
                "results": [{
                    "chunk_id": "a",
                    "verse": "1.1",
                    "speaker": "ధృతరాష్ట్ర",
                    "chunk_type": "translation",
                    "text": "మొదటి evidence"
                }]
            }

        assert "మొదటి evidence" in task["query"]
        return {
            "results": [{
                "chunk_id": "b",
                "verse": "1.2",
                "speaker": "సంజయ",
                "chunk_type": "translation",
                "text": "రెండవ evidence"
            }]
        }


def main():
    executor = MultiHopExecutor(FakeSearchExecutor())

    result = executor.execute([
        {"task_type": "semantic_search", "query": "first evidence"},
        {
            "task_type": "semantic_search",
            "query_template": "Using previous evidence: {hop_context}",
        },
    ])

    assert len(result["hops"]) == 2
    assert len(result["context"]) == 2
    assert result["hops"][1]["task"]["query"].find("మొదటి evidence") >= 0

    print("PASS: multi-hop evidence chaining")


if __name__ == "__main__":
    main()
