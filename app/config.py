# Embedding model
EMBEDDING_MODEL = "BAAI/bge-m3"
#Re-Ranker
RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"

RETRIEVAL_TOP_K = 15
RERANK_TOP_K = 5

# LLM server
LLM_SERVER_URL = "http://127.0.0.1:8080"

import os

LLM_PROVIDER = "groq"

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
GROQ_MODEL = os.getenv(
    "GROQ_MODEL",
    "openai/gpt-oss-120b"
)

# Retrieval settings
TOP_K = 5

# Chunking settings
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
