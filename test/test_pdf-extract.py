from pypdf import PdfReader
from pathlib import Path


PDF_PATH = Path(
    r"data/raw/Bhagavad Gita in Simple Telugu (భగవద్గీత సరళమైన తెలుగులో).pdf"
)

reader = PdfReader(PDF_PATH)

print("Total pages:", len(reader.pages))

# Test selected pages
test_pages = [0, 1, 5, 10, 20]

for page_num in test_pages:

    if page_num >= len(reader.pages):
        continue

    print("\n" + "=" * 80)
    print(f"PAGE {page_num + 1}")
    print("=" * 80)

    text = reader.pages[page_num].extract_text()

    if text:
        print(text[:2000])
    else:
        print("[NO TEXT EXTRACTED]")
