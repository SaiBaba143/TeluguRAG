from unstructured.partition.pdf import partition_pdf

PDF_PATH = r"data/raw/Bhagavad Gita in Simple Telugu (భగవద్గీత సరళమైన తెలుగులో).pdf"

elements = partition_pdf(
    filename=PDF_PATH,

    # Try OCR/layout-based extraction
    strategy="hi_res",

    infer_table_structure=True,
)

print(f"\nTotal elements: {len(elements)}\n")

# Print first 20 elements
for i, element in enumerate(elements[:20]):

    print("=" * 80)
    print(f"ELEMENT {i}")
    print("TYPE:", type(element).__name__)
    print("TEXT:")
    print(str(element)[:1000])
