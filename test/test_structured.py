from app.structured_ingestion import parse_structured_document


sections = parse_structured_document(
    "data/raw/test_structured.txt"
)

print(f"\nSections found: {len(sections)}\n")

for i, section in enumerate(sections, 1):
    print("=" * 60)
    print(f"SECTION {i}")
    print("=" * 60)

    print("Grantha :", section["grantha"])
    print("Chapter :", section["chapter"])
    print("Section :", section["section"])
    print("Text    :", section["text"])
    print()
