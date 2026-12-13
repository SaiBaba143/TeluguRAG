from app.ingestion import load_txt_documents
from app.chunking import chunk_documents

documents = load_txt_documents("data/raw")

for doc in documents:
    print(f"\n{doc['source']}")
    print(f"Characters: {len(doc['text'])}")

    chunks = chunk_documents(
        [doc],
        chunk_size=500,
        overlap=100
    )

    print(f"Chunks: {len(chunks)}")
