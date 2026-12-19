from app.retrieval import Retriever
from app.llm import LLM
from app.reranker import Reranker
from app.hierarchical_metadata import HierarchicalMetadataRouter


class RAG:

    def __init__(self):
        self.retriever = Retriever()
        self.reranker = Reranker()
        self.llm = LLM()
        self.metadata_router = HierarchicalMetadataRouter(
            "storage/hierarchical_metadata.json",
            embedding_model=self.retriever.embedding_model,
        )

    def ask(self, question):

        # 1. Hybrid retrieval
        metadata_route = self.metadata_router.route(question)
        results = self.retriever.search(
            question, top_k=15, metadata_filters=metadata_route.get("filters")
        )

        # 2. Rerank
        results = self.reranker.rerank(question, results,top_k=5)

        print("\n--- TOP RERANKED CHUNKS ---")
        for i, result in enumerate(results, 1):
            print(
                f"[{i}] {result['source']} | "
                f"chunk {result['chunk_id']} | "
                f"score {result.get('rerank_score', 0):.4f}"
            )


        print("\n--- EXPANDED CONTEXT CHUNKS ---")
        for result in results:
            print(
                f"{result['source']} | "
                f"chunk {result['chunk_id']}"
            )

        # 4. Build context
        context = "\n\n".join(
            result["text"]
            for result in results
        )

        # 5. RAG prompt
        prompt = f"""క్రింది సమాచారాన్ని మాత్రమే ఉపయోగించి ప్రశ్నకు సమాధానం ఇవ్వండి.

నియమాలు:
1. మీ స్వంత జ్ఞానాన్ని ఉపయోగించవద్దు.
2. సమాచారంలో లేని విషయాలను ఊహించవద్దు.
3. సమాధానం సమాచారంలో లేకపోతే ఖచ్చితంగా "సమాచారంలో సమాధానం లేదు" అని చెప్పండి.
4. సమాధానాన్ని స్పష్టమైన, సహజమైన తెలుగులో ఇవ్వండి.
5. కథలో సంఘటనల క్రమాన్ని పరిగణనలోకి తీసుకోండి.

సమాచారం:
{context}

ప్రశ్న:
{question}

సమాధానం:
"""

        answer = self.llm.generate(prompt)

        return {
            "question": question,
            "answer": answer,
            "sources": results,
            "metadata_route": metadata_route,
        }
