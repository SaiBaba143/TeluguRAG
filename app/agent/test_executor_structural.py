from executor import SearchExecutor


class FakeRetriever:
    def search(self, *args, **kwargs):
        raise AssertionError("semantic Retriever should not be called")


class FakeReranker:
    def rerank(self, *args, **kwargs):
        raise AssertionError("Reranker should not be called")


class FakeContextBuilder:
    def __init__(self):
        self.all_chunks = [
            {
                "chunk_id": "1.1_translation",
                "grantha": "భగవద్గీత",
                "chapter": "1",
                "verse": "1.1",
                "chunk_type": "translation",
                "speaker": "ధృతరాష్ట్ర",
                "text": "ధృతరాష్ట్రుడు సంజయుడిని అడిగాడు."
            },
            {
                "chunk_id": "1.1_shloka",
                "grantha": "భగవద్గీత",
                "chapter": "1",
                "verse": "1.1",
                "chunk_type": "shloka",
                "speaker": "ధృతరాష్ట్ర",
                "text": "శ్లోకం"
            },
        ]

    def expand(self, chunks):
        return chunks

    def merge_task_results(self, task_results):
        out = []
        seen = set()
        for task in task_results:
            for chunk in task["results"]:
                cid = chunk.get("chunk_id")
                if cid not in seen:
                    seen.add(cid)
                    out.append(chunk)
        return out


def main():
    executor = SearchExecutor(
        FakeRetriever(),
        FakeReranker(),
        FakeContextBuilder(),
    )

    plan = {
        "task_type": "structural_lookup",
        "tasks": [{
            "task_type": "structured_lookup",
            "query": "భగవద్గీత chapter 1 verse 1.1 speaker",
            "grantha": "భగవద్గీత",
            "chapter": "1",
            "verse": "1.1",
            "requested_fields": ["speaker"],
        }],
    }

    result = executor.execute_plan(plan)

    assert result["context"]
    assert result["context"][0]["verse"] == "1.1"

    print("PASS: Executor routes structural lookup without semantic Retriever")


if __name__ == "__main__":
    main()
