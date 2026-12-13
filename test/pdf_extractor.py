import fitz  # PyMuPDF

pdf_path = r"D:/Baba/Projects/AI/RAG files/Telugu-Bhagavad-gita-His-Divine-Grace-AC-Bhaktivedanta-Swami-Prabhupada.pdf"
output_path = "extracted_gita.txt"

def extract_telugu_pdf(file_path, output_file):
    doc = fitz.open(file_path)
    print(f"Total Pages: {len(doc)}")

    with open(output_file, "w", encoding="utf-8") as out:
        for page_num in range(len(doc)):
            page = doc[page_num]
            
            # Extract plain text directly using the embedded font tables
            text = page.get_text("text")
            
            out.write(f"--- PAGE {page_num + 1} ---\n")
            out.write(text)
            out.write("\n\n")

    print(f"Extraction complete! Saved to {output_file}")

if __name__ == "__main__":
    extract_telugu_pdf(pdf_path, output_path)
