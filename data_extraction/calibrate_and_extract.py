import fitz  # PyMuPDF
import json
import os

PDF_PATH = r"D:/Baba/Projects/AI/RAG files/Te-Grace-AC-Bhaktivedanta-Swami-Prabhupada.pdf"
MAP_FILE = "anu_font_mappings.json"

def clean_font_name(font_str):
    """Strips PDF subset prefixes like 'ABCDEE+'"""
    if "+" in font_str:
        return font_str.split("+")[-1]
    return font_str

def inspect_and_extract_spans(page):
    """
    Extracts structured spans preserving the exact font used for every token.
    Returns: list of (font_name, raw_text)
    """
    page_spans = []
    blocks = page.get_text("dict", flags=fitz.TEXTFLAGS_SEARCH)["blocks"]
    
    for b in blocks:
        if "lines" not in b:
            continue
        for line in b["lines"]:
            for span in line["spans"]:
                font_name = clean_font_name(span["font"])
                text = span["text"]
                if text.strip():
                    page_spans.append((font_name, text))
    return page_spans

def load_mappings(map_file=MAP_FILE):
    if os.path.exists(map_file):
        with open(map_file, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}

def save_mappings(mappings, map_file=MAP_FILE):
    with open(map_file, "w", encoding="utf-8") as f:
        json.dump(mappings, f, ensure_ascii=False, indent=2)

def decode_page_spans(spans, mappings):
    """
    Converts raw text chunks according to their specific font dictionary.
    """
    decoded_output = []
    
    for font_name, raw_chunk in spans:
        font_map = mappings.get(font_name, {})
        
        # English / standard Latin fonts pass through as-is
        if "Calibri" in font_name:
            decoded_output.append(raw_chunk)
            continue
        
        # Apply font-specific multi-character & ligature replacements
        converted = raw_chunk
        # Sort keys by length descending so multi-char ligatures (e.g. ޵ठ) replace before single characters
        for bad_glyph in sorted(font_map.keys(), key=len, reverse=True):
            if bad_glyph in converted:
                converted = converted.replace(bad_glyph, font_map[bad_glyph])
        
        decoded_output.append(converted)
        
    return " ".join(decoded_output)
\
