import fitz
from PIL import Image
import io

from surya.ocr import run_ocr
from surya.model.detection.model import (
    load_model as load_det_model,
    load_processor as load_det_processor
)
from surya.model.recognition.model import (
    load_model as load_rec_model
)
from surya.model.recognition.processor import (
    load_processor as load_rec_processor
)


PDF_FILE = "input.pdf"
OUTPUT_FILE = "surya_output.txt"
NUM_PAGES = 5
DPI = 200


def main():
    print("Opening PDF...")

    doc = fitz.open(PDF_FILE)
    images = []
    pages_to_process = min(NUM_PAGES, len(doc))

    print(f"Converting {pages_to_process} pages to images...")

    for page_num in range(pages_to_process):
        page = doc[page_num]
        pix = page.get_pixmap(dpi=DPI, alpha=False)
        img = Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")
        images.append(img)
        print(f"Converted page {page_num + 1}")

    doc.close()

    print("\nLoading Surya OCR models...")
    det_processor = load_det_processor()
    det_model = load_det_model()
    rec_model = load_rec_model()
    rec_processor = load_rec_processor()
    print("Models loaded.")

    print("\nRunning OCR...")
    languages = [["te", "en"] for _ in images]
    predictions = run_ocr(
        images,
        languages,
        det_model,
        det_processor,
        rec_model,
        rec_processor,
    )
    print("OCR completed.")

    print(f"\nSaving output to {OUTPUT_FILE}...")
    with open(OUTPUT_FILE, "w", encoding="utf-8") as output_file:
        for page_num, prediction in enumerate(predictions):
            output_file.write("\n")
            output_file.write("=" * 80)
            output_file.write("\n")
            output_file.write(f"PAGE {page_num + 1}")
            output_file.write("\n")
            output_file.write("=" * 80)
            output_file.write("\n\n")
            output_file.write("\n".join(line.text for line in prediction.text_lines))
            output_file.write("\n\n")
            print(f"Saved page {page_num + 1}")

    print("\n================================")
    print("DONE")
    print("================================")
    print(f"Processed pages: {pages_to_process}")
    print(f"Output saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()