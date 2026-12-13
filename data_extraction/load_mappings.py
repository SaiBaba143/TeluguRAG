import fitz

doc = fitz.open(PDF_PATH)
page = doc[1]  # Page 2

spans = inspect_and_extract_spans(page)

# Print unique raw glyphs categorized by font
font_vocab = {}
for font, text in spans:
    font_vocab.setdefault(font, set()).update(list(text))

print("Detected Fonts and Character Counts:")
for font, chars in font_vocab.items():
    print(f"Font: {font:<20} | Unique Glyphs Found: {len(chars)}")

# Initial template for Anu Script fonts (Populate based on OCR ground truth)
mappings = load_mappings()

# Pre-populate discovered font buckets if not already existing
for font in font_vocab:
    if font not in mappings and "Calibri" not in font:
        mappings[font] = {}

# Example: Mapping the ligature you encountered earlier
if "Natyamayuri" in mappings:
    mappings["Natyamayuri"]["޵ठ"] = "ద్గీ"
    mappings["Natyamayuri"]["యޢతథ࠭"] = "యథాతథము"
    mappings["Natyamayuri"]["ޢ"] = "తా"
    mappings["Natyamayuri"]["࠭"] = "ము"

save_mappings(mappings)
print(f"Mapping template saved to {MAP_FILE}")
