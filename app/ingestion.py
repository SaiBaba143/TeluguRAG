from pathlib import Path


def load_txt_documents(folder_path):
    """
    Load all .txt files from a folder.

    Returns documents with basic metadata.
    """

    documents = []

    folder = Path(folder_path)

    for file_path in folder.glob("*.txt"):
        try:
            text = file_path.read_text(encoding="utf-8")

            if text.strip():

                documents.append({
                    "source": file_path.name,
                    "text": text,

                    # Basic metadata
                    "document_type": "general",
                    "grantha": file_path.stem,
                    "chapter": None,
                    "section": None
                })

        except Exception as e:
            print(f"Error reading {file_path.name}: {e}")

    return documents


if __name__ == "__main__":
    documents = load_txt_documents("data/raw")

    print(f"Loaded {len(documents)} documents")

    for doc in documents:
        print(f"\nSource: {doc['source']}")
        print(f"Grantha: {doc['grantha']}")
        print(doc["text"][:200])
