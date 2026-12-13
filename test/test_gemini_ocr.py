import os
import fitz  # PyMuPDF
from google import genai
from google.genai import types


# --------------------------------------------------
# CONFIG
# --------------------------------------------------

PDF_FILE = "input.pdf"

# Human page number (1 = first PDF page)
PAGE_NUMBER = 2

OUTPUT_FILE = "gemini_ocr_output.md"


# --------------------------------------------------
# GEMINI CLIENT
# --------------------------------------------------

# Make sure GEMINI_API_KEY is set in environment variables
api_key=os.environ["GEMINI_API_KEY"]
client = genai.Client(api_key=api_key)



# --------------------------------------------------
# PDF PAGE -> IMAGE
# --------------------------------------------------

def pdf_page_to_image(pdf_path, page_number, dpi=200):
    """
    Convert one PDF page into PNG bytes.

    page_number is HUMAN numbering:
    1 = first page
    2 = second page
    """

    doc = fitz.open(pdf_path)

    # PyMuPDF uses zero-based indexing
    page = doc.load_page(page_number - 1)

    pix = page.get_pixmap(
        dpi=dpi,
        alpha=False
    )

    img_bytes = pix.tobytes("png")

    doc.close()

    return img_bytes


# --------------------------------------------------
# GEMINI OCR
# --------------------------------------------------

def extract_page_to_markdown(pdf_path, page_number):

    print(f"Converting page {page_number} to image...")

    img_bytes = pdf_page_to_image(
        pdf_path,
        page_number,
        dpi=200
    )

    prompt = """
You are performing OCR on a Telugu book page.

Perform STRICT visual transcription of the page.

IMPORTANT RULES:

1. Extract ALL visible Telugu text.
2. Do NOT summarize.
3. Do NOT translate.
4. Do NOT explain.
5. Do NOT correct or rewrite the author's text.
6. Preserve the natural reading order of the page.
7. Carefully detect structural elements such as:
   - Page headers
   - Chapter titles
   - Section titles
   - Verse numbers
   - Speaker names
   - Shlokas
   - అనువాదము
   - భాష్యము

8. Preserve verse numbers exactly. For example:
   1.1
   1.2
   2.13

9. Use Markdown structure where visually appropriate.

Example structure:

# Chapter Title

## Section Title

### 1.1

**Speaker Name**

Verse text

## అనువాదము

Translation text

## భాష్యము

Commentary text

10. Ignore decorative graphics only if they contain no textual meaning.

11. Do not hallucinate missing text. If a word is genuinely unreadable,
use [unclear] rather than guessing.

Return ONLY the OCR result in Markdown.
"""

    print("Sending page to Gemini...")

    response = client.models.generate_content(
        model="gemini-3.6-flash",
        contents=[
            types.Part.from_bytes(
                data=img_bytes,
                mime_type="image/png"
            ),
            prompt
        ]
    )

    return response.text


# --------------------------------------------------
# MAIN
# --------------------------------------------------

if __name__ == "__main__":

    if not os.path.exists(PDF_FILE):
        print(f"ERROR: PDF not found: {PDF_FILE}")
        raise SystemExit(1)

    print("\n--- GEMINI TELUGU OCR TEST ---\n")

    result = extract_page_to_markdown(
        PDF_FILE,
        PAGE_NUMBER
    )

    print("\n--- OCR RESULT ---\n")
    print(result)

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as f:
        f.write(result)

    print(f"\nSaved output to: {OUTPUT_FILE}")
