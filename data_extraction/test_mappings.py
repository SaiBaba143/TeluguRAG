import fitz  # PyMuPDF
import pytesseract
from PIL import Image
import json
import os
import io
import re

# ---------------- CONFIGURATION ---------------- #
PDF_PATH = r"D:/Baba/Projects/AI/RAG files/Telugu-Bhagavad-gita-His-Divine-Grace-AC-Bhaktivedanta-Swami-Prabhupada.pdf"
OUTPUT_TXT = "gita_telugu_extracted.txt"
MAP_FILE = "anu_font_mappings.json"
CALIBRATION_PAGE_INDEX = 1  # 0-based: Page 2 of the PDF

# Point directly to Tesseract binary if not in system PATH:
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
# ----------------------------------------------- #


def clean_font_name(font_str):
    """Strip PDF subset prefix (e.g., 'ABCDEE+Natyamayuri' -> 'Natyamayuri')."""
    return font_str.split("+")[-1] if "+" in font_str else font_str


def get_page_spans(page):
    """Extract ordered text spans along with their font families."""
    spans = []
    blocks = page.get_text("dict", flags=fitz.TEXTFLAGS_SEARCH)["blocks"]
    for b in blocks:
        if "lines" not in b:
            continue
        for line in b["lines"]:
            for span in line["spans"]:
                font = clean_font_name(span["font"])
                text = span["text"].strip()
                if text:
                    spans.append((font, text))
    return spans


def get_ocr_page_text(page):
    """Render page at 300 DPI and run OCR to generate ground truth for calibration."""
    zoom = 300 / 72
    pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
    img = Image.open(io.BytesIO(pix.tobytes("png")))
    return pytesseract.image_to_string(img, lang="tel+san+eng", config="--oem 1 --psm 3")


def auto_calibrate_mappings(doc, page_idx=CALIBRATION_PAGE_INDEX):
    """
    Correlates raw PDF tokens with OCR output to build font mapping rules automatically.
    """
    print(f"\n[1/3] Calibrating font mapping on Page {page_idx + 1}...")
    page = doc[page_idx]
    spans = get_page_spans(page)

    # Run OCR on only this calibration page
    ocr_raw = get_ocr_page_text(page)
    ocr_tokens = [t.strip() for t in re.findall(r"\S+", ocr_raw) if t.strip()]

    mappings = {}
    ocr_idx = 0

    for font, raw_text in spans:
        if "Calibri" in font or "Arial" in font:
            continue

        if font not in mappings:
            mappings[font] = {}

        raw_words = re.findall(r"\S+", raw_text)
        for r_word in raw_words:
            if ocr_idx < len(ocr_tokens):
                target_word = ocr_tokens[ocr_idx]
                if r_word != target_word:
                    mappings[font][r_word] = target_word
                ocr_idx += 1

    # Base ligature overrides known for Anu Script fonts
    for font in mappings:
        mappings[font].setdefault("޵ठ", "ద్గీ")
        mappings[font].setdefault("యޢతథ࠭", "యథాతథము")
        mappings[font].setdefault("ޢ", "తా")
        mappings[font].setdefault("࠭", "ము")

    with open(MAP_FILE, "w", encoding="utf-8") as f:
        json.dump(mappings, f, ensure_ascii=False, indent=2)

    print(f"✓ Calibration complete. Mappings saved to {MAP_FILE}")
    return mappings


def decode_spans(spans, mappings):
    """Apply font-specific replacement dictionary to raw spans."""
    output = []
    for font, text in spans:
        if "Calibri" in font or "Arial" in font:
            output.append(text)
            continue

        font_map = mappings.get(font, {})
        converted = text

        # Sort keys longest-first so complex ligatures replace before single glyph fragments
        for bad_code in sorted(font_map.keys(), key=len, reverse=True):
            if bad_code in converted:
                converted = converted.replace(bad_code, font_map[bad_code])

        output.append(converted)
    return " ".join(output)


def run_pipeline():
    if not os.path.exists(PDF_PATH):
        raise FileNotFoundError(f"PDF file not found at: {PDF_PATH}")

    doc = fitz.open(PDF_PATH)
    total_pages = len(doc)
    print(f"Loaded PDF with {total_pages} pages.")

    # Load existing mappings or run calibration once
    if os.path.exists(MAP_FILE):
        print(f"\n[1/3] Loading existing mappings from {MAP_FILE}...")
        with open(MAP_FILE, "r", encoding="utf-8") as f:
            mappings = json.load(f)
    else:
        mappings = auto_calibrate_mappings(doc, page_idx=CALIBRATION_PAGE_INDEX)

    print(f"\n[2/3] Extracting and decoding all {total_pages} pages...")
    with open(OUTPUT_TXT, "w", encoding="utf-8") as out:
        for idx in range(total_pages):
            page = doc[idx]
            spans = get_page_spans(page)
            decoded_text = decode_spans(spans, mappings)

            out.write(f"--- PAGE {idx + 1} ---\n")
            out.write(decoded_text)
            out.write("\n\n")

            if (idx + 1) % 50 == 0 or (idx + 1) == total_pages:
                print(f"Processed {idx + 1}/{total_pages} pages")

    print(f"\n[3/3] Done! Clean text saved to: {OUTPUT_TXT}")


if __name__ == "__main__":
    run_pipeline()
