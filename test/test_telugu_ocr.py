import fitz
import pytesseract
from PIL import Image, ImageEnhance, ImageOps

pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)

PDF_PATH = r"data/raw/Bhagavad Gita in Simple Telugu (భగవద్గీత సరళమైన తెలుగులో).pdf"
PAGE_NUMBER = 1

doc = fitz.open(PDF_PATH)
page = doc[PAGE_NUMBER]

# Higher resolution
zoom = 4
matrix = fitz.Matrix(zoom, zoom)

pix = page.get_pixmap(matrix=matrix)

img = Image.frombytes(
    "RGB",
    [pix.width, pix.height],
    pix.samples
)

# Preprocessing
img = ImageOps.grayscale(img)

# Increase contrast
img = ImageEnhance.Contrast(img).enhance(2)

# OCR configuration
config = "--oem 3 --psm 6"

text = pytesseract.image_to_string(
    img,
    lang="tel+eng",
    config=config
)

print("\n" + "=" * 80)
print("OCR RESULT")
print("=" * 80)
print(text)
