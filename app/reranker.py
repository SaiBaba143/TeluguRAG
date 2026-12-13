from sentence_transformers import CrossEncoder
from app.config import RERANKER_MODEL, RERANK_TOP_K


class Reranker:

    def __init__(self):
        print(f"Loading reranker: {RERANKER_MODEL}")
        self.model = CrossEncoder(RERANKER_MODEL)

    def rerank(self, query, results, top_k=RERANK_TOP_K):

        pairs = [
            [query, result["text"]]
            for result in results
        ]

        scores = self.model.predict(pairs)

        for result, score in zip(results, scores):
            result["rerank_score"] = float(score)

        ranked_results = sorted(
            results,
            key=lambda x: x["rerank_score"],
            reverse=True
        )

        return ranked_results[:top_k]
