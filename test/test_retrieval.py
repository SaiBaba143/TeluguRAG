from app.retrieval import Retriever


def print_results(query, top_k=5):
    print("\n" + "=" * 80)
    print(f"QUERY: {query}")
    print("=" * 80)

    retriever = Retriever()

    results = retriever.search(query, top_k=top_k)

    for rank, result in enumerate(results, start=1):
        print("\n" + "-" * 80)
        print(f"RANK       : {rank}")
        print(f"DENSE/BM25 : {result.get('score')}")
        print(f"RRF SCORE  : {result.get('rrf_score')}")
        print(f"CHUNK ID   : {result.get('chunk_id')}")

        # Structured Gita metadata
        print(f"CHAPTER    : {result.get('chapter')}")
        print(f"VERSE      : {result.get('verse')}")
        print(f"CHUNK TYPE : {result.get('chunk_type')}")
        print(f"SPEAKER    : {result.get('speaker')}")

        print("\nTEXT:")
        print(result["text"])


if __name__ == "__main__":

    queries = [
        "భగవద్గీత మొదటి శ్లోకంలో ఎవరు మాట్లాడుతున్నారు?",
        "ధృతరాష్ట్రుడు సంజయుడిని ఏమి అడిగాడు?",
        "కురుక్షేత్రంలో సమకూడిన తరువాత ఏమి జరిగింది?",
    ]

    for query in queries:
        print_results(query, top_k=5)