from app.retrieval import Retriever

retriever = Retriever()

query = "దొంగ దొంగతనం చేయడానికి ఎవరి ఇంటికి వెళ్ళాడు?"

results = retriever.search(query)

print("\nQUERY:", query)
print("\nRESULTS:\n")

for i, result in enumerate(results, 1):
    print(f"--- Result {i} ---")
    print(f"Score: {result['score']:.4f}")
    print(f"Source: {result['source']}")
    print(f"Chunk ID: {result['chunk_id']}")
    print(result["text"][:500])
    print()
