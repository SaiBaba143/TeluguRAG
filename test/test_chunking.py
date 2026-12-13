from app.ingestion import load_txt_documents
from app.chunking import chunk_documents

documents = load_txt_documents("data/raw")

chunks = chunk_documents(
    documents,
    chunk_size=500,
    overlap=100
)

print(f"\nTotal chunks: {len(chunks)}\n")

for chunk in chunks:
    print(f"Source: {chunk['source']} | Chunk: {chunk['chunk_id']}")
    print(chunk["text"][:150])
    print("-" * 50)
