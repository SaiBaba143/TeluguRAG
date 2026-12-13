import fitz
import pytesseract
from PIL import Image


# Tesseract location
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


PDF_FILE = "input.pdf"
PAGE_NUMBER = 2   # change if required


# -------------------------------------------------
# Convert one PDF page to image
# -------------------------------------------------

doc = fitz.open(PDF_FILE)

page = doc[PAGE_NUMBER - 1]

zoom = 300 / 72
matrix = fitz.Matrix(zoom, zoom)

pix = page.get_pixmap(
    matrix=matrix,
    alpha=False
)

img = Image.frombytes(
    "RGB",
    [pix.width, pix.height],
    pix.samples
)

doc.close()


# -------------------------------------------------
# OCR WITH COORDINATES
# -------------------------------------------------

data = pytesseract.image_to_data(
    img,
    lang="tel",
    config="--psm 11",
    output_type=pytesseract.Output.DICT
)


print("\n--- OCR WORD POSITIONS ---\n")

n = len(data["text"])

for i in range(n):

    text = data["text"][i].strip()

    if not text:
        continue

    conf = float(data["conf"][i])

    x = data["left"][i]
    y = data["top"][i]
    w = data["width"][i]
    h = data["height"][i]

    print(
        f"TEXT: {text:<25} "
        f"CONF: {conf:>6.1f} "
        f"X:{x:<5} "
        f"Y:{y:<5} "
        f"W:{w:<4} "
        f"H:{h:<4}"
    )
