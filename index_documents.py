import faiss
import json
import os
from pathlib import Path

from app.ingestion import load_txt_documents
from app.chunking import chunk_documents
from app.embeddings import EmbeddingModel
from app.config import CHUNK_SIZE, CHUNK_OVERLAP
from app.hierarchical_metadata import build_hierarchical_metadata


# --------------------------------------------------
# Paths
# --------------------------------------------------

RAW_DATA_PATH = Path("data/raw")
PROCESSED_DATA_PATH = Path("data/processed")
STORAGE_PATH = Path("storage")

STORAGE_PATH.mkdir(exist_ok=True)


# --------------------------------------------------
# Structured documents
# --------------------------------------------------
# These documents are already parsed into
# structure-aware chunks and therefore MUST NOT
# also go through the generic chunker.

STRUCTURED_SOURCE_FILES = {
    "Telugu-Bhagavad-gita-His-Divine-Grace-AC-Bhaktivedanta-Swami-Prabhupada.ocr.txt",
    "Telugu-Bhagavad-gita-His-Divine-Grace-AC-Bhaktivedanta-Swami-Prabhupada.ocr(1).txt",
}


# --------------------------------------------------
# Load structured chunks
# --------------------------------------------------

def load_structured_chunks():
    path = PROCESSED_DATA_PATH / "gita_rag_chunks.json"

    if not path.exists():
        print(f"   No structured chunk file found: {path}")
        return []

    with open(path, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    print(f"   Structured chunks loaded: {len(chunks)}")

    return chunks


# --------------------------------------------------
# Load general documents
# --------------------------------------------------

print("1. Loading documents...")

all_documents = load_txt_documents(str(RAW_DATA_PATH))

print(f"   Documents found: {len(all_documents)}")


# Remove documents which already have a
# structure-aware representation.
general_documents = []

for document in all_documents:

    source = Path(
        document.get("source", "")
    ).name

    if source in STRUCTURED_SOURCE_FILES:
        print(f"   Skipping structured source: {source}")
        continue

    general_documents.append(document)


print(f"   General documents: {len(general_documents)}")


# --------------------------------------------------
# Chunk general documents
# --------------------------------------------------

print("\n2. Chunking general documents...")

general_chunks = chunk_documents(
    general_documents,
    chunk_size=CHUNK_SIZE,
    overlap=CHUNK_OVERLAP
)

print(f"   General chunks created: {len(general_chunks)}")


# --------------------------------------------------
# Load structured chunks
# --------------------------------------------------

print("\n3. Loading structured Grantha chunks...")

structured_chunks = load_structured_chunks()


# --------------------------------------------------
# Combine chunks
# --------------------------------------------------

chunks = general_chunks + structured_chunks

print(f"\n   Total chunks to index: {len(chunks)}")


# --------------------------------------------------
# Safety validation
# --------------------------------------------------

if not chunks:
    raise ValueError(
        "No chunks found. Nothing to index."
    )


# --------------------------------------------------
# Create embeddings
# --------------------------------------------------

print("\n4. Creating embeddings...")

embedding_model = EmbeddingModel()

texts = [
    chunk["text"]
    for chunk in chunks
]

embeddings = embedding_model.embed_documents(texts)


# --------------------------------------------------
# Create FAISS index
# --------------------------------------------------

print("\n5. Creating FAISS index...")

dimension = embeddings.shape[1]

index = faiss.IndexFlatIP(dimension)

index.add(embeddings)


# --------------------------------------------------
# Validate FAISS / metadata alignment
# --------------------------------------------------

if index.ntotal != len(chunks):
    raise ValueError(
        f"FAISS/chunks mismatch before saving: "
        f"FAISS contains {index.ntotal} vectors, "
        f"but there are {len(chunks)} chunks."
    )


# --------------------------------------------------
# Save index and metadata
# --------------------------------------------------

print("\n6. Saving index and metadata...")

faiss.write_index(
    index,
    str(STORAGE_PATH / "faiss.index")
)

with open(
    STORAGE_PATH / "chunks.json",
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        chunks,
        f,
        ensure_ascii=False,
        indent=2
    )

# --------------------------------------------------
# Build cached Grantha/chapter retrieval metadata
# --------------------------------------------------

print("\n7. Building hierarchical Grantha/chapter metadata...")
metadata_llm = None
if os.getenv("BUILD_HIERARCHICAL_METADATA_WITH_LLM", "1").lower() not in {"0", "false", "no"}:
    try:
        from dotenv import load_dotenv
        load_dotenv()
        if os.getenv("GROQ_API_KEY"):
            from app.llm import LLM
            metadata_llm = LLM()
    except Exception as exc:
        print(f"[Metadata] LLM unavailable; using extractive summaries: {exc}")

build_hierarchical_metadata(
    chunks,
    STORAGE_PATH / "hierarchical_metadata.json",
    llm=metadata_llm,
)

# --------------------------------------------------
# Final report
# --------------------------------------------------

print("\n" + "=" * 60)
print("INDEXING COMPLETE")
print("=" * 60)

print(f"General documents : {len(general_documents)}")
print(f"General chunks    : {len(general_chunks)}")
print(f"Structured chunks : {len(structured_chunks)}")
print(f"Total chunks      : {len(chunks)}")
print(f"FAISS vectors     : {index.ntotal}")
print(f"Embedding dim     : {dimension}")

print("\nSaved:")
print("  storage/faiss.index")
print("  storage/chunks.json")
print("  storage/hierarchical_metadata.json")