"""
Telugu PDF -> OCR -> RAG-ready chunks
Windows version
"""

import sys
import json
import re
from pathlib import Path

import fitz
import pytesseract
from PIL import Image


# =========================================================
# WINDOWS TESSERACT CONFIGURATION
# =========================================================

TESSERACT_CMD = r"C:\Program Files\Tesseract-OCR\tesseract.exe"
TESSDATA_DIR = r"C:\Program Files\Tesseract-OCR\tessdata"

pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD


# =========================================================
# STRUCTURAL MARKERS
# =========================================================

VERSE_NUM_RE = re.compile(
    r"^\s*\d+\s*[\.\-]\s*\d*\s*$"
)

SECTION_LABELS = [
    "అనువాదము",
    "భాష్యము",
    "భావము",
    "తాత్పర్యం",
    "వ్యాఖ్య",
]

SECTION_RE = re.compile(
    r"^\s*(" + "|".join(SECTION_LABELS) + r")\s*$"
)


# =========================================================
# CHECK TESSERACT
# =========================================================

def check_tesseract():

    exe = Path(TESSERACT_CMD)
    data = Path(TESSDATA_DIR) / "tel.traineddata"

    print("\n--- TESSERACT CHECK ---")
    print("Tesseract EXE:", TESSERACT_CMD)
    print("EXE exists:", exe.exists())

    print("Telugu data:", data)
    print("Telugu data exists:", data.exists())

    if not exe.exists():
        raise FileNotFoundError(
            f"Tesseract executable not found:\n{TESSERACT_CMD}"
        )

    if not data.exists():
        raise FileNotFoundError(
            f"Telugu traineddata not found:\n{data}"
        )

    print("Tesseract configuration OK\n")


# =========================================================
# PDF -> IMAGES
# =========================================================

def rasterize_pdf(pdf_path, dpi=200):

    doc = fitz.open(pdf_path)

    zoom = dpi / 72
    matrix = fitz.Matrix(zoom, zoom)

    for i, page in enumerate(doc):

        pix = page.get_pixmap(
            matrix=matrix,
            alpha=False
        )

        img = Image.frombytes(
            "RGB",
            [pix.width, pix.height],
            pix.samples
        )

        yield i + 1, img

    doc.close()


# =========================================================
# OCR
# =========================================================

def ocr_page(img):

    # IMPORTANT:
    # Do NOT use quotes around the Windows path here.
    # Pass tessdata directory directly.

    #config = r'--tessdata-dir "C:\Program Files\Tesseract-OCR\tessdata" --psm 3'

    return pytesseract.image_to_string(
        img,
        lang="tel",
        config="--psm 6"
    )



# =========================================================
# STRUCTURE-AWARE CHUNKING
# =========================================================

def structure_aware_chunks(page_texts, source):

    chunks = []

    current_lines = []
    current_start_page = None
    current_tag = "narrative"

    def flush():

        nonlocal current_lines
        nonlocal current_start_page
        nonlocal current_tag

        text = "\n".join(current_lines).strip()

        if text:

            chunks.append({
                "source": source,
                "start_page": current_start_page,
                "section_type": current_tag,
                "text": text
            })

        current_lines = []


    for page_num, page_text in page_texts:

        for line in page_text.splitlines():

            stripped = line.strip()

            if not stripped:
                continue


            # Verse boundary
            if VERSE_NUM_RE.match(stripped):

                flush()

                current_start_page = page_num
                current_tag = f"verse_{stripped}"

                current_lines = [stripped]

                continue


            # Section boundary
            if SECTION_RE.match(stripped):

                flush()

                current_start_page = page_num
                current_tag = stripped

                current_lines = [stripped]

                continue


            if current_start_page is None:
                current_start_page = page_num


            current_lines.append(stripped)


            # Safety chunk size
            current_text = "\n".join(current_lines)

            if (
                current_tag == "narrative"
                and len(current_text) > 1200
            ):

                flush()

                current_start_page = page_num
                current_tag = "narrative"


    flush()

    return chunks


# =========================================================
# PROCESS PDF
# =========================================================

def process_pdf(
    pdf_path,
    out_path,
    dpi=300,
    max_pages=None
):

    check_tesseract()

    source = Path(pdf_path).name

    page_texts = []

    print("Starting OCR...\n")

    for page_num, img in rasterize_pdf(
        pdf_path,
        dpi=dpi
    ):

        if (
            max_pages is not None
            and page_num > max_pages
        ):
            break


        text = ocr_page(img)

        page_texts.append(
            (page_num, text)
        )

        print(
            f"OCR completed: page {page_num}"
        )


    print("\nCreating chunks...")

    chunks = structure_aware_chunks(
        page_texts,
        source
    )


    with open(
        out_path,
        "w",
        encoding="utf-8"
    ) as f:

        for chunk in chunks:

            f.write(
                json.dumps(
                    chunk,
                    ensure_ascii=False
                )
                + "\n"
            )


    print("\nDONE")
    print(
        f"Pages processed: {len(page_texts)}"
    )
    print(
        f"Chunks created: {len(chunks)}"
    )
    print(
        f"Output: {out_path}"
    )


# =========================================================
# MAIN
# =========================================================

if __name__ == "__main__":

    if len(sys.argv) < 3:

        print(
            "Usage:\n"
            "python telugu_pdf_ingest.py "
            "input.pdf output.jsonl [max_pages]"
        )

        sys.exit(1)


    pdf_in = sys.argv[1]

    jsonl_out = sys.argv[2]

    limit = (
        int(sys.argv[3])
        if len(sys.argv) > 3
        else None
    )


    process_pdf(
        pdf_in,
        jsonl_out,
        max_pages=limit
    )
