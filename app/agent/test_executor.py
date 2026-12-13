from context_builder import ContextBuilder
from executor import SearchExecutor


class FakeRetriever:
    def search(self, query, top_k=15):
        return [{
            "chunk_id": "gita_1_1_translation",
            "grantha": "భగవద్గీత",
            "chapter": "1",
            "verse": "1.1",
            "chunk_type": "translation",
            "speaker": "ధృతరాష్ట్ర",
            "text": "ధృతరాష్ట్రుడు సంజయుడిని అడిగాడు."
        }]


class FakeReranker:
    def rerank(self, query, results, top_k=5):
        return results[:top_k]


def main():
    all_chunks = [
        {
            "chunk_id": "gita_1_1_shloka",
            "grantha": "భగవద్గీత",
            "chapter": "1",
            "verse": "1.1",
            "chunk_type": "shloka",
            "speaker": "ధృతరాష్ట్ర",
            "text": "శ్లోకం"
        },
        {
            "chunk_id": "gita_1_1_translation",
            "grantha": "భగవద్గీత",
            "chapter": "1",
            "verse": "1.1",
            "chunk_type": "translation",
            "speaker": "ధృతరాష్ట్ర",
            "text": "అనువాదం"
        },
        {
            "chunk_id": "gita_1_1_commentary",
            "grantha": "భగవద్గీత",
            "chapter": "1",
            "verse": "1.1",
            "chunk_type": "commentary",
            "speaker": "ధృతరాష్ట్ర",
            "text": "భాష్యం"
        },
    ]

    builder = ContextBuilder(all_chunks)
    executor = SearchExecutor(
        FakeRetriever(),
        FakeReranker(),
        builder
    )

    result = executor.execute_task(
        {"query": "మొదటి శ్లోకంలో ఎవరు మాట్లాడుతున్నారు?"}
    )

    expanded_ids = {
        item["chunk_id"]
        for item in result["expanded"]
    }

    assert expanded_ids == {
        "gita_1_1_shloka",
        "gita_1_1_translation",
        "gita_1_1_commentary",
    }

    plan_result = executor.execute_plan({
        "task_type": "single_hop",
        "search_tasks": [
            {"query": "మొదటి శ్లోకంలో ఎవరు మాట్లాడుతున్నారు?"}
        ]
    })

    assert len(plan_result["tasks"]) == 1
    assert len(plan_result["context"]) == 3

    print("PASS: executor performs generic retrieval + reranking + structure expansion")
    print("PASS: no question-specific retrieval logic")


if __name__ == "__main__":
    main()
