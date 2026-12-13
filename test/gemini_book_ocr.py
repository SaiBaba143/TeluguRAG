import os
import time
import fitz  # PyMuPDF
from pathlib import Path
from google import genai
from google.genai import types


# ==================================================
# CONFIG
# ==================================================

PDF_FILE = (
    "input.pdf"
)

OUTPUT_FILE = "bhagavad_gita_ocr.md"

START_PAGE = 8

# Set to None for complete book
MAX_PAGES = 25

DPI = 200

MODEL_NAME = "gemini-3.6-flash"

# Delay between API calls
DELAY_SECONDS = 2


# ==================================================
# GEMINI CLIENT
# ==================================================

api_key=os.environ["GEMINI_API_KEY"]
client = genai.Client(api_key=api_key)


# ==================================================
# PDF PAGE -> IMAGE
# ==================================================

def get_page_image(doc, page_number, dpi=200):
    """
    page_number is human-readable:
    1 = first page
    """

    page = doc.load_page(page_number - 1)

    pix = page.get_pixmap(
        dpi=dpi,
        alpha=False
    )

    return pix.tobytes("png")


# ==================================================
# PROMPT
# ==================================================

OCR_PROMPT = """
You are performing strict OCR on a Telugu religious/philosophical book page.

Your task is to transcribe the page accurately into structured Markdown.

IMPORTANT RULES:

1. Extract ALL visible text.
2. Do NOT summarize.
3. Do NOT translate.
4. Do NOT explain.
5. Do NOT add your own commentary.
6. Do NOT modernize or rewrite the author's Telugu.
7. Preserve the natural reading order.
8. Preserve Sanskrit/Telugu verses exactly as visible.
9. Carefully preserve verse numbers such as:
   1.1
   1.2
   2.13
   18.66

10. Identify document structure and use Markdown appropriately:

   # Chapter title

   ## Section title

   ### Verse number

   **Speaker name**

   Verse text

   ## అనువాదము

   Translation

   ## భాష్యము

   Commentary

11. Preserve paragraph boundaries.

12. Preserve page headers if they contain meaningful information,
but do not repeat decorative elements unnecessarily.

13. If the page continues text from the previous page,
continue naturally without inventing a new heading.

14. Do not hallucinate missing text.
If something is genuinely unreadable, use [unclear].

15. Output ONLY the OCR result.
Do not say "Here is the OCR" or add explanations.

Be especially careful with Telugu conjunct characters,
Sanskrit names, verse numbers, headings, and section boundaries.
"""


# ==================================================
# OCR ONE PAGE
# ==================================================

def ocr_page(image_bytes, page_number):

    print(f"  Sending page {page_number} to Gemini...")

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=[
            types.Part.from_bytes(
                data=image_bytes,
                mime_type="image/png"
            ),
            OCR_PROMPT
        ]
    )

    if not response.text:
        raise RuntimeError(
            f"Empty response received for page {page_number}"
        )

    return response.text


# ==================================================
# GET ALREADY COMPLETED PAGES
# ==================================================

def get_completed_pages(output_file):

    completed = set()

    if not Path(output_file).exists():
        return completed

    with open(output_file, "r", encoding="utf-8") as f:
        content = f.read()

    # We store each page with:
    # <!-- PAGE: 1 -->
    import re

    matches = re.findall(
        r"<!-- PAGE:\s*(\d+)\s*-->",
        content
    )

    for page in matches:
        completed.add(int(page))

    return completed


# ==================================================
# PROCESS COMPLETE BOOK
# ==================================================

def process_book():

    if not os.path.exists(PDF_FILE):
        raise FileNotFoundError(
            f"PDF not found:\n{PDF_FILE}"
        )

    print("\n==========================================")
    print(" TELUGU BOOK OCR - GEMINI")
    print("==========================================\n")

    doc = fitz.open(PDF_FILE)

    total_pages = len(doc)

    if MAX_PAGES:
        end_page = min(
            START_PAGE + MAX_PAGES - 1,
            total_pages
        )
    else:
        end_page = total_pages

    print(f"PDF: {PDF_FILE}")
    print(f"Total pages in PDF: {total_pages}")
    print(f"Processing pages: {START_PAGE} to {end_page}")
    print()

    # Resume support
    completed_pages = get_completed_pages(OUTPUT_FILE)

    if completed_pages:
        print(
            f"Found existing output. "
            f"{len(completed_pages)} pages already completed."
        )

    # Open output in append mode
    with open(
        OUTPUT_FILE,
        "a",
        encoding="utf-8"
    ) as output:

        for page_number in range(
            START_PAGE,
            end_page + 1
        ):

            # Skip already processed pages
            if page_number in completed_pages:
                print(
                    f"[SKIP] Page {page_number} already completed"
                )
                continue

            print(
                f"\n[{page_number}/{end_page}] "
                f"Processing page..."
            )

            try:

                image_bytes = get_page_image(
                    doc,
                    page_number,
                    DPI
                )

                result = ocr_page(
                    image_bytes,
                    page_number
                )

                # Page marker for resume capability
                output.write(
                    f"\n\n<!-- PAGE: {page_number} -->\n\n"
                )

                output.write(result.strip())

                output.write("\n\n")

                # IMPORTANT:
                # Save immediately after every page
                output.flush()

                print(
                    f"[DONE] Page {page_number}"
                )

                time.sleep(DELAY_SECONDS)

            except Exception as e:

                print(
                    f"\n[ERROR] Page {page_number}: {e}"
                )

                print(
                    "Stopping safely. "
                    "You can run the script again to resume."
                )

                doc.close()
                return

    doc.close()

    print("\n==========================================")
    print(" COMPLETE")
    print("==========================================")
    print(f"Output saved to: {OUTPUT_FILE}")


# ==================================================
# MAIN
# ==================================================

if __name__ == "__main__":
    process_book()
