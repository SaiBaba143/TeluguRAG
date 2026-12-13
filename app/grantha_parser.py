import re
import json
from pathlib import Path

PAGE_RE = re.compile(r"=+\[\s*PAGE\s+(\d+)/(\d+)\s*\]=+", re.IGNORECASE)

# Supports 1.1, 1.16-18, and OCR form 1.32 35
VERSE_RE = re.compile(
    r"^\s*(\d{1,2})\.(\d{1,3})(?:\s*[-–]\s*(\d{1,3})|\s+(\d{1,3}))?\s*$"
)

CHAPTER_RE = re.compile(r"^(.*అధ్యాయము.*)$")

TRANSLATION_MARKERS = ["అనువాదము", "తాత్పర్యము", "భావము"]
COMMENTARY_MARKERS = ["భాష్యము", "వ్యాఖ్య", "వ్యాఖ్యానం"]

# A speaker marker must be a complete line ending in "ఉవాచ".
# This intentionally does NOT match ordinary shloka text such as:
# "ఉవాచ పార్థ పశ్యైతాన్ ..."
SPEAKER_RE = re.compile(r"^\s*(.+?)\s+ఉవాచ\s*$")

KNOWN_SPEAKERS = {
    "ధృతరాష్ట్ర": "ధృతరాష్ట్ర",
    "సంజయ": "సంజయ",
    "అర్జున": "అర్జున",
    "భగవాన": "భగవాన్",
    "శ్రీకృష్ణ": "శ్రీకృష్ణ",
    "కృష్ణ": "కృష్ణ",
}

def clean_line(line: str) -> str:
    return re.sub(r"\s+", " ", line).strip()

def detect_marker(line, markers):
    return clean_line(line) in markers

def extract_page_number(line):
    match = PAGE_RE.search(line)
    return int(match.group(1)) if match else None

def extract_speaker(line):
    """
    Convert:
        ధృతరాష్ట్ర ఉవాచ -> ధృతరాష్ట్ర
        సంజయ ఉవాచ      -> సంజయ
        అర్జున ఉవాచ     -> అర్జున

    Only a complete speaker line is accepted.
    """
    match = SPEAKER_RE.match(clean_line(line))
    if not match:
        return None

    name = clean_line(match.group(1))

    # Keep the exact speaker name where possible, while normalizing
    # known OCR/source forms.
    return KNOWN_SPEAKERS.get(name, name)

def normalize_verse_number(match):
    chapter = match.group(1)
    first = match.group(2)
    last_hyphen = match.group(3)
    last_space = match.group(4)

    last = last_hyphen or last_space
    if last:
        return f"{chapter}.{first}-{last}"
    return f"{chapter}.{first}"

def parse_grantha_file(file_path: str):
    """
    Parse OCR Telugu Bhagavad Gita text into verse records.

    Speaker rule:
      * An explicit line like "ధృతరాష్ట్ర ఉవాచ" sets the speaker
        to "ధృతరాష్ట్ర".
      * The speaker continues for subsequent verses until another
        explicit speaker line appears.
      * "ఉవాచ" occurring inside a shloka is NOT treated as a speaker.
    """
    file_path = Path(file_path)
    text = file_path.read_text(encoding="utf-8", errors="ignore")
    lines = text.splitlines()

    records = []
    current_page = None
    current_chapter = None
    current_chapter_title = None
    current_record = None
    current_section = None
    current_speaker = None

    def flush_record():
        nonlocal current_record
        if current_record is None:
            return

        for key in ("shloka", "translation", "commentary"):
            if isinstance(current_record.get(key), list):
                current_record[key] = " ".join(current_record[key]).strip()

        if current_record.get("verse") or current_record.get("shloka"):
            records.append(current_record)

        current_record = None

    i = 0
    while i < len(lines):
        line = clean_line(lines[i])
        i += 1

        if not line:
            continue

        page_num = extract_page_number(line)
        if page_num is not None:
            current_page = page_num
            continue

        if CHAPTER_RE.match(line):
            if current_record is None:
                current_chapter = line
            continue

        verse_match = VERSE_RE.match(line)
        if verse_match:
            flush_record()

            verse_number = normalize_verse_number(verse_match)

            current_record = {
                "source": file_path.name,
                "grantha": "భగవద్గీత",
                "chapter": verse_match.group(1),
                "chapter_title": current_chapter_title,
                "verse": verse_number,
                "speaker": current_speaker,
                "shloka": [],
                "translation": [],
                "commentary": [],
                "start_page": current_page,
                "document_type": "scripture",
            }

            current_section = "shloka"
            continue

        # Explicit speaker changes the current speaker for this and
        # all following verses until another explicit speaker appears.
        detected_speaker = extract_speaker(line)
        if detected_speaker:
            current_speaker = detected_speaker

            if current_record is not None:
                current_record["speaker"] = current_speaker
                # Do not put "X ఉవాచ" into the shloka body.
                if current_section == "shloka":
                    continue
            else:
                continue

        if current_record is None:
            if (
                current_chapter is not None
                and current_chapter_title is None
                and len(line) > 5
                and "భగవద్గీత" not in line
                and "ప్రథమాధ్యాయము" not in line
                and "ద్వితీయాధ్యాయము" not in line
            ):
                current_chapter_title = line
            continue

        if detect_marker(line, TRANSLATION_MARKERS):
            current_section = "translation"
            continue

        if detect_marker(line, COMMENTARY_MARKERS):
            current_section = "commentary"
            continue

        if current_section == "shloka":
            current_record["shloka"].append(line)
        elif current_section == "translation":
            current_record["translation"].append(line)
        elif current_section == "commentary":
            current_record["commentary"].append(line)

    flush_record()
    return records

def save_records(records, output_path):
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(records, f, ensure_ascii=False, indent=2)

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("input_file")
    parser.add_argument("output_file")
    args = parser.parse_args()

    records = parse_grantha_file(args.input_file)
    save_records(records, args.output_file)
    print(f"Saved {len(records)} verse records to {args.output_file}")
