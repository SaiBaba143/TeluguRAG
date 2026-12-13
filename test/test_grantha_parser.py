import sys
from pathlib import Path

# Add project root
sys.path.append(
    str(Path(__file__).resolve().parent.parent)
)

from app.grantha_parser import (
    parse_grantha_file,
    save_records
)


INPUT_FILE = (
    "data/raw/"
    "Telugu-Bhagavad-gita-His-Divine-Grace-"
    "AC-Bhaktivedanta-Swami-Prabhupada.ocr.txt"
)

OUTPUT_FILE = (
    "storage/"
    "gita_structured.json"
)


records = parse_grantha_file(INPUT_FILE)

print("\nTOTAL RECORDS:", len(records))


for i, record in enumerate(records[:5]):

    print("\n" + "=" * 80)

    print("RECORD:", i)

    print("CHAPTER:", record["chapter"])

    print("VERSE:", record["verse"])

    print("SPEAKER:", record["speaker"])

    print("\nSHLOKA:")
    print(record["shloka"][:300])

    print("\nTRANSLATION:")
    print(record["translation"][:300])

    print("\nCOMMENTARY:")
    print(record["commentary"][:500])


save_records(
    records,
    OUTPUT_FILE
)

print(
    f"\nSaved structured data -> {OUTPUT_FILE}"
)