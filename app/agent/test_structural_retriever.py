from structural_retriever import StructuralRetriever


CHUNKS = [
    {
        "chunk_id": "1.1_shloka",
        "grantha": "భగవద్గీత",
        "chapter": "1",
        "verse": "1.1",
        "chunk_type": "shloka",
        "speaker": "ధృతరాష్ట్ర",
        "text": "శ్లోకం 1.1",
    },
    {
        "chunk_id": "1.1_translation",
        "grantha": "భగవద్గీత",
        "chapter": "1",
        "verse": "1.1",
        "chunk_type": "translation",
        "speaker": "ధృతరాష్ట్ర",
        "text": "అనువాదం 1.1",
    },
    {
        "chunk_id": "1.2_shloka",
        "grantha": "భగవద్గీత",
        "chapter": "1",
        "verse": "1.2",
        "chunk_type": "shloka",
        "speaker": "సంజయ",
        "text": "శ్లోకం 1.2",
    },
]


def main():
    r = StructuralRetriever(CHUNKS)

    result = r.search(
        grantha="భగవద్గీత",
        chapter="1",
        verse="1.1",
        requested_fields=["speaker"],
    )

    assert result
    assert result[0]["verse"] == "1.1"
    assert result[0]["speaker"] == "ధృతరాష్ట్ర"

    result = r.search(
        grantha="భగవద్గీత",
        chapter="1",
        verse_range="1.1-1.2",
    )

    assert len(result) == 3

    print("PASS: structural metadata retrieval")


if __name__ == "__main__":
    main()
