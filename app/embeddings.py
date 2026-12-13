from sentence_transformers import SentenceTransformer
import numpy as np
from app.config import EMBEDDING_MODEL


class EmbeddingModel:

    def __init__(self):
        print(f"Loading embedding model: {EMBEDDING_MODEL}")
        self.model = SentenceTransformer(EMBEDDING_MODEL)

    def embed_documents(self, texts):
        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=True
        )
        return np.array(embeddings, dtype="float32")

    def embed_query(self, text):
        embedding = self.model.encode(
            [text],
            normalize_embeddings=True
        )
        return np.array(embedding, dtype="float32")
