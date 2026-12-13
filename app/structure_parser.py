"""
Compatibility layer for the Bhagavad Gita structure parser.

The canonical parser is grantha_parser.py. Keeping this module as a thin
wrapper prevents the two parsers from developing different speaker rules.
"""

from grantha_parser import (
    VERSE_RE,
    CHAPTER_RE,
    TRANSLATION_MARKERS,
    COMMENTARY_MARKERS,
    SPEAKER_RE,
    clean_line,
    detect_marker,
    extract_page_number,
    extract_speaker,
    normalize_verse_number,
    parse_grantha_file,
    save_records,
)


def split_pages(text):
    """Split OCR text while preserving page numbers."""
    import re

    pattern = re.compile(r"=+\[\s*PAGE\s+(\d+).*?\]=+", re.IGNORECASE)
    parts = pattern.split(text)

    pages = []
    for i in range(1, len(parts), 2):
        pages.append({
            "page": int(parts[i]),
            "text": parts[i + 1],
        })
    return pages


def parse_verse_blocks(pages):
    """
    Compatibility helper.

    Reconstructs the paged OCR text and uses the canonical parser logic.
    """
    import tempfile
    from pathlib import Path

    text_parts = []
    for page in pages:
        text_parts.append(
            f"==========[ PAGE {page['page']}/020 ]=========="
        )
        text_parts.append(page["text"])

    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        suffix=".txt",
        delete=False,
    ) as f:
        f.write("\n".join(text_parts))
        temp_path = f.name

    try:
        return parse_grantha_file(temp_path)
    finally:
        Path(temp_path).unlink(missing_ok=True)


def process_file(input_file, output_file):
    records = parse_grantha_file(input_file)
    save_records(records, output_file)
    print(f"Verses detected: {len(records)}")
    print(f"Saved structured data: {output_file}")
    return records


if __name__ == "__main__":
    import argparse
    INPUT_FILE = (
        "data/raw/Telugu-Bhagavad-gita-His-Divine-Grace-AC-Bhaktivedanta-Swami-Prabhupada.ocr.txt"
    )

    OUTPUT_FILE = (
        "data/processed/structured_gita.json"
    )
    parser = argparse.ArgumentParser()
    parser.add_argument("input_file", nargs="?", default=INPUT_FILE)
    parser.add_argument("output_file", nargs="?", default=OUTPUT_FILE)
    args = parser.parse_args()

    process_file(args.input_file, args.output_file)
