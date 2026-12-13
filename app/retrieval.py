import json
import faiss
from rank_bm25 import BM25Okapi

from app.embeddings import EmbeddingModel
from app.config import TOP_K


class Retriever:

    def __init__(
        self,
        index_path="storage/faiss.index",
        chunks_path="storage/chunks.json"
    ):
        print("Loading FAISS index...")
        self.index = faiss.read_index(index_path)

        print("Loading chunk metadata...")
        with open(chunks_path, "r", encoding="utf-8") as f:
            self.chunks = json.load(f)

        if self.index.ntotal != len(self.chunks):
            raise ValueError(
                f"FAISS/chunks mismatch: "
                f"FAISS contains {self.index.ntotal} vectors, "
                f"but chunks.json contains {len(self.chunks)} chunks."
            )

        self.embedding_model = EmbeddingModel()

        # BM25 index
        print("Building BM25 index...")
        self.tokenized_chunks = [
            chunk["text"].split()
            for chunk in self.chunks
        ]

        self.bm25 = BM25Okapi(self.tokenized_chunks)
    
    def dense_search(self, query, top_k=TOP_K):
        """Semantic search using BGE-M3 + FAISS."""

        query_embedding = self.embedding_model.embed_query(query)

        scores, indices = self.index.search(
            query_embedding,
            top_k
        )

        results = []

        for score, idx in zip(scores[0], indices[0]):
            if idx != -1:
                results.append({
                    "index": int(idx),
                    "score": float(score),
                    "source": self.chunks[idx].get("source"),
                    "chunk_id": self.chunks[idx].get("chunk_id"),
                    "grantha": self.chunks[idx].get("grantha"),
                    "chapter": self.chunks[idx].get("chapter"),
                    "verse": self.chunks[idx].get("verse"),
                    "chunk_type": self.chunks[idx].get("chunk_type"),
                    "speaker": self.chunks[idx].get("speaker"),
                    "start_page": self.chunks[idx].get("start_page"),
                    "text": self.chunks[idx]["text"]
                })

        return results

    def keyword_search(self, query, top_k=TOP_K):
        """Keyword search using BM25."""

        tokenized_query = query.split()
        if not tokenized_query:
            return []

        scores = self.bm25.get_scores(tokenized_query)

        top_indices = sorted(
            range(len(scores)),
            key=lambda i: scores[i],
            reverse=True
        )[:top_k]

        results = []

        for idx in top_indices:
            results.append({
                "index": int(idx),
                "score": float(scores[idx]),
                "source": self.chunks[idx].get("source"),
                "chunk_id": self.chunks[idx].get("chunk_id"),
                "grantha": self.chunks[idx].get("grantha"),
                "chapter": self.chunks[idx].get("chapter"),
                "verse": self.chunks[idx].get("verse"),
                "chunk_type": self.chunks[idx].get("chunk_type"),
                "speaker": self.chunks[idx].get("speaker"),
                "start_page": self.chunks[idx].get("start_page"),
                "text": self.chunks[idx]["text"]
            })

        return results

    def detect_intent(self, query):
        """
        Detect simple question intent for metadata-aware ranking.
        """

        speaker_patterns = [
            "ఎవరు మాట్లాడుతున్నారు",
            "ఎవరు మాట్లాడారు",
            "ఎవరు పలికారు",
            "ఎవరు పలికెను",
            "ఎవరు చెప్పారు",
            "ఎవరు చెప్పాడు",
            "వక్త ఎవరు",
        ]

        if any(pattern in query for pattern in speaker_patterns):
            return "speaker"

        return "general"

    def search(self, query, top_k=15):
        """
        Hybrid search using:
        1. Dense search
        2. BM25
        3. Reciprocal Rank Fusion
        4. Metadata-aware reranking
        """

        dense_results = self.dense_search(query, top_k)
        keyword_results = self.keyword_search(query, top_k)

        rrf_scores = {}
        chunk_data = {}

        k = 60

        # --------------------------------------------------
        # Dense results
        # --------------------------------------------------

        for rank, result in enumerate(dense_results, start=1):
            idx = result["index"]

            rrf_scores[idx] = (
                rrf_scores.get(idx, 0)
                + 1 / (k + rank)
            )

            chunk_data[idx] = result

        # --------------------------------------------------
        # BM25 results
        # --------------------------------------------------

        for rank, result in enumerate(keyword_results, start=1):
            idx = result["index"]

            rrf_scores[idx] = (
                rrf_scores.get(idx, 0)
                + 1 / (k + rank)
            )

            chunk_data[idx] = result

        # --------------------------------------------------
        # Metadata-aware ranking
        # --------------------------------------------------

        intent = self.detect_intent(query)

        final_scores = {}

        for idx, rrf_score in rrf_scores.items():

            result = chunk_data[idx]

            score = rrf_score

            # Speaker questions should prefer
            # shloka chunks containing speaker metadata.
            if intent == "speaker":

                if result.get("chunk_type") == "shloka":
                    score += 0.02

                if result.get("speaker"):
                    score += 0.03

            final_scores[idx] = score

        # --------------------------------------------------
        # Final ranking
        # --------------------------------------------------

        ranked_indices = sorted(
            final_scores,
            key=lambda idx: final_scores[idx],
            reverse=True
        )

        results = []

        for idx in ranked_indices[:top_k]:

            result = chunk_data[idx].copy()

            result["rrf_score"] = rrf_scores[idx]
            result["final_score"] = final_scores[idx]
            result["intent"] = intent

            results.append(result)

        return results
