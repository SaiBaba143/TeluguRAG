import os
import fitz
from google.cloud import vision


# ==================================================
# CONFIG
# ==================================================

PDF_FILE = "input.pdf"

# Human-readable page number
# 1 = first page in PDF
PAGE_NUMBER = 2

DPI = 200

OUTPUT_FILE = "cloud_vision_ocr_output.txt"


# ==================================================
# PDF PAGE -> IMAGE
# ==================================================

def pdf_page_to_image(pdf_path, page_number, dpi=200):
    """
    Convert a PDF page to PNG bytes.

    page_number:
        1 = first PDF page
        2 = second PDF page
    """

    doc = fitz.open(pdf_path)

    # PyMuPDF uses 0-based indexing
    page = doc.load_page(page_number - 1)

    pix = page.get_pixmap(
        dpi=dpi,
        alpha=False
    )

    content = pix.tobytes("png")

    doc.close()

    return content


# ==================================================
# GOOGLE CLOUD VISION OCR
# ==================================================

def extract_telugu_cloud_vision(pdf_path, page_number):

    print(f"Converting PDF page {page_number} to image...")

    content = pdf_page_to_image(
        pdf_path,
        page_number,
        DPI
    )

    print("Initializing Google Cloud Vision...")

    client = vision.ImageAnnotatorClient()

    image = vision.Image(
        content=content
    )

    # Telugu language hint
    image_context = vision.ImageContext(
        language_hints=["te"]
    )

    print("Sending image to Google Cloud Vision OCR...")

    response = client.document_text_detection(
        image=image,
        image_context=image_context
    )

    # Check for API errors
    if response.error.message:
        raise RuntimeError(
            f"Google Vision API Error: "
            f"{response.error.message}"
        )

    return response.full_text_annotation.text


# ==================================================
# MAIN
# ==================================================

if __name__ == "__main__":

    if not os.path.exists(PDF_FILE):
        print(f"ERROR: PDF not found:\n{PDF_FILE}")
        raise SystemExit(1)

    print("\n====================================")
    print(" GOOGLE CLOUD VISION - TELUGU OCR")
    print("====================================\n")

    result = extract_telugu_cloud_vision(
        PDF_FILE,
        PAGE_NUMBER
    )

    print("\n====================================")
    print(" OCR RESULT")
    print("====================================\n")

    print(result)

    with open(
        OUTPUT_FILE,
        "w",
        encoding="utf-8"
    ) as f:
        f.write(result)

    print("\n====================================")
    print(f"Saved to: {OUTPUT_FILE}")
    print("====================================")
