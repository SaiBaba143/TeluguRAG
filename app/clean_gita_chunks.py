import json
import re
from pathlib import Path


INPUT_FILE = Path("data/processed/gita_rag_chunks.json")
OUTPUT_FILE = Path("data/processed/gita_rag_chunks_clean.json")


# Known running headers / OCR artifacts.
REMOVE_EXACT_LINES = {
    "భగవద్గీత యథాతథము",
    "ప్రథమాధ్యాయము",
}


def clean_text(text):
    lines = text.splitlines()
    cleaned = []

    for line in lines:
        line = line.strip()

        if not line:
            continue

        # Remove known running headers.
        if line in REMOVE_EXACT_LINES:
            continue

        # Remove OCR page markers if they survived.
        if re.fullmatch(r"=+\[?\s*PAGE\s+\d+/\d+\s*\]?=+", line, re.IGNORECASE):
            continue

        # Remove simple page marker variants.
        if re.fullmatch(r"PAGE\s+\d+\s*/\s*\d+", line, re.IGNORECASE):
            continue

        cleaned.append(line)

    return "\n".join(cleaned)


def main():
    print("Loading structured chunks...")

    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        chunks = json.load(f)

    print(f"Input chunks: {len(chunks)}")

    cleaned_chunks = []

    for chunk in chunks:
        new_chunk = chunk.copy()

        original_text = new_chunk.get("text", "")
        cleaned_text_value = clean_text(original_text)

        new_chunk["text"] = cleaned_text_value

        # Keep original for auditing.
        new_chunk["raw_text"] = original_text

        cleaned_chunks.append(new_chunk)

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        json.dump(
            cleaned_chunks,
            f,
            ensure_ascii=False,
            indent=2
        )

    print(f"Cleaned chunks: {len(cleaned_chunks)}")
    print(f"Saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()