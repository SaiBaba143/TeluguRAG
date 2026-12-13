import re

def clean_text(text: str) -> str:
    if not text:
        return ""
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()

def split_text(text: str, max_chars: int = 1200):
    text = clean_text(text)
    if len(text) <= max_chars:
        return [text] if text else []

    paragraphs = re.split(r"\n\s*\n", text)
    chunks = []
    current = ""

    for paragraph in paragraphs:
        paragraph = paragraph.strip()
        if not paragraph:
            continue

        if len(current) + len(paragraph) + 1 <= max_chars:
            current += "\n" + paragraph if current else paragraph
            continue

        if current:
            chunks.append(current.strip())

        if len(paragraph) <= max_chars:
            current = paragraph
            continue

        sentences = re.split(r"(?<=[.!?।॥])\s+", paragraph)
        temp = ""
        for sentence in sentences:
            if len(temp) + len(sentence) + 1 <= max_chars:
                temp += " " + sentence if temp else sentence
            else:
                if temp:
                    chunks.append(temp.strip())
                temp = sentence

        current = temp

    if current:
        chunks.append(current.strip())

    return chunks

def create_structured_chunks(verses: list, commentary_max_chars: int = 1200):
    rag_chunks = []

    for verse_obj in verses:
        source = verse_obj.get("source", "")
        grantha = verse_obj.get("grantha", "")
        chapter = verse_obj.get("chapter", "")
        verse_num = verse_obj.get("verse", "")
        speaker = verse_obj.get("speaker") or ""
        shloka = clean_text(verse_obj.get("shloka", ""))
        translation = clean_text(verse_obj.get("translation", ""))
        commentary = clean_text(verse_obj.get("commentary", ""))
        start_page = verse_obj.get("start_page")

        base_id = f"{grantha}_{chapter}_{verse_num}".replace(" ", "_")

        if shloka:
            text = f"""గ్రంథం: {grantha}
అధ్యాయం: {chapter}
శ్లోకం: {verse_num}
వక్త: {speaker}

{shloka}"""

            rag_chunks.append({
                "chunk_id": f"{base_id}_shloka",
                "source": source,
                "grantha": grantha,
                "chapter": chapter,
                "verse": verse_num,
                "chunk_type": "shloka",
                "speaker": speaker or None,
                "start_page": start_page,
                "document_type": "scripture",
                "text": text
            })

        if translation:
            text = f"""గ్రంథం: {grantha}
అధ్యాయం: {chapter}
శ్లోకం: {verse_num}
వక్త: {speaker}
విభాగం: అనువాదము

{translation}"""

            rag_chunks.append({
                "chunk_id": f"{base_id}_translation",
                "source": source,
                "grantha": grantha,
                "chapter": chapter,
                "verse": verse_num,
                "chunk_type": "translation",
                "speaker": speaker or None,
                "start_page": start_page,
                "document_type": "scripture",
                "text": text
            })

        if commentary:
            commentary_parts = split_text(commentary, commentary_max_chars)

            for i, part in enumerate(commentary_parts, start=1):
                text = f"""గ్రంథం: {grantha}
అధ్యాయం: {chapter}
శ్లోకం: {verse_num}
వక్త: {speaker}
విభాగం: భాష్యము
భాగం: {i}

{part}"""

                rag_chunks.append({
                    "chunk_id": f"{base_id}_commentary_{i}",
                    "source": source,
                    "grantha": grantha,
                    "chapter": chapter,
                    "verse": verse_num,
                    "chunk_type": "commentary",
                    "speaker": speaker or None,
                    "part": i,
                    "start_page": start_page,
                    "document_type": "scripture",
                    "text": text
                })

    return rag_chunks
