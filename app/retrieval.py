import json
import faiss
import numpy as np
from collections import defaultdict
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

        # Per-chapter candidate maps and BM25 indexes allow true scoped search.
        self.scope_indices = defaultdict(list)
        for idx, chunk in enumerate(self.chunks):
            key = (str(chunk.get("grantha") or "").strip().lower(),
                   str(chunk.get("chapter") or "").strip().lower())
            self.scope_indices[key].append(idx)
        self.scope_bm25 = {
            key: BM25Okapi([self.tokenized_chunks[i] for i in indices])
            for key, indices in self.scope_indices.items() if indices
        }

    def _result_item(self, idx, score):
        chunk = self.chunks[int(idx)]
        return {
            "index": int(idx), "score": float(score),
            "source": chunk.get("source"), "chunk_id": chunk.get("chunk_id"),
            "grantha": chunk.get("grantha"), "chapter": chunk.get("chapter"),
            "verse": chunk.get("verse"), "chunk_type": chunk.get("chunk_type"),
            "speaker": chunk.get("speaker"), "start_page": chunk.get("start_page"),
            "text": chunk["text"],
        }

    def dense_search(self, query, top_k=TOP_K, candidate_indices=None):
        """Semantic search using FAISS, optionally restricted to chapter IDs."""
        query_embedding = self.embedding_model.embed_query(query)[0]
        if candidate_indices is None:
            scores, indices = self.index.search(
                query_embedding.reshape(1, -1), min(top_k, len(self.chunks))
            )
            return [self._result_item(idx, score)
                    for score, idx in zip(scores[0], indices[0]) if idx != -1]

        if not candidate_indices:
            return []
        # The persisted index is IndexFlatIP, so reconstructing selected vectors
        # avoids a corpus-wide FAISS search while reusing the existing index.
        vectors = np.vstack([self.index.reconstruct(int(i)) for i in candidate_indices])
        scores = vectors @ query_embedding
        take = min(top_k, len(candidate_indices))
        local = np.argpartition(scores, -take)[-take:] if take < len(scores) else np.arange(len(scores))
        local = local[np.argsort(scores[local])[::-1]]
        return [self._result_item(candidate_indices[int(i)], scores[int(i)]) for i in local]

    def keyword_search(self, query, top_k=TOP_K, scope_keys=None):
        """BM25 search, optionally evaluating only selected chapter indexes."""
        tokenized_query = query.split()
        if not tokenized_query:
            return []

        scored = []
        if scope_keys is None:
            scores = self.bm25.get_scores(tokenized_query)
            scored = [(i, float(score)) for i, score in enumerate(scores)]
        else:
            for key in scope_keys:
                indices = self.scope_indices.get(key, [])
                bm25 = self.scope_bm25.get(key)
                if not indices or bm25 is None:
                    continue
                scores = bm25.get_scores(tokenized_query)
                scored.extend((indices[i], float(score)) for i, score in enumerate(scores))

        scored.sort(key=lambda item: item[1], reverse=True)
        return [self._result_item(idx, score) for idx, score in scored[:top_k]]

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

    def search(self, query, top_k=15, metadata_filters=None):
        """
        Hybrid search using:
        1. Dense search
        2. BM25
        3. Reciprocal Rank Fusion
        4. Metadata-aware reranking
        """

        # Route to likely Grantha/chapter pairs using cached hierarchical metadata.
        # Scoped searches evaluate only vectors and BM25 documents from those chapters.
        scope_keys = None
        candidate_indices = None
        if metadata_filters:
            scope_keys = [
                (str(x.get("grantha") or "").strip().lower(),
                 str(x.get("chapter") or "").strip().lower())
                for x in metadata_filters
            ]
            candidate_indices = sorted({
                idx for key in scope_keys for idx in self.scope_indices.get(key, [])
            })
            if not candidate_indices:
                scope_keys = None
                candidate_indices = None

        try:
            dense_results = self.dense_search(query, top_k, candidate_indices=candidate_indices)
        except (AttributeError, RuntimeError, TypeError):
            # Compatibility fallback for FAISS index types without reconstruction.
            dense_results = self.dense_search(query, top_k)
            scope_keys = None
        keyword_results = self.keyword_search(query, top_k, scope_keys=scope_keys)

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
