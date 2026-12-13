import json
from pathlib import Path

from app.structured_chunking import create_structured_chunks


INPUT_FILE = "data/processed/structured_gita.json"
OUTPUT_FILE = "data/processed/gita_rag_chunks.json"


def main():

    print("Loading structured Gita data...")

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        verses = json.load(f)

    print(f"Verses found: {len(verses)}")

    print("Creating RAG chunks...")

    chunks = create_structured_chunks(
        verses,
        commentary_max_chars=1200
    )

    print(f"RAG chunks created: {len(chunks)}")

    Path(OUTPUT_FILE).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as f:
        json.dump(
            chunks,
            f,
            ensure_ascii=False,
            indent=2
        )

    print(f"\nSaved to: {OUTPUT_FILE}")

    print("\n--- SAMPLE CHUNKS ---")

    for chunk in chunks[:5]:

        print("\n" + "=" * 80)

        print("ID:", chunk["chunk_id"])
        print("TYPE:", chunk["chunk_type"])

        print("\nTEXT:")
        print(chunk["text"][:500])


if __name__ == "__main__":
    main()