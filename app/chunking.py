import re


def split_sentences(text):
    """Split Telugu/English text into sentences."""
    
    # Telugu danda (।), English punctuation and line endings
    sentences = re.split(r'(?<=[.!?।])\s+', text)

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]


def chunk_text(text, chunk_size=500, overlap=100):
    """
    Create sentence-aware chunks while preserving document order.
    chunk_size and overlap are approximate character limits.
    """

    sentences = split_sentences(text)

    chunks = []
    current_chunk = []
    current_length = 0

    for sentence in sentences:

        sentence_length = len(sentence)

        # If adding this sentence exceeds chunk size,
        # save current chunk first
        if current_chunk and current_length + sentence_length > chunk_size:

            chunks.append(" ".join(current_chunk))

            # Build overlap from the end of previous chunk
            overlap_sentences = []
            overlap_length = 0

            for prev_sentence in reversed(current_chunk):
                overlap_sentences.insert(0, prev_sentence)
                overlap_length += len(prev_sentence)

                if overlap_length >= overlap:
                    break

            current_chunk = overlap_sentences
            current_length = sum(
                len(s) for s in current_chunk
            )

        current_chunk.append(sentence)
        current_length += sentence_length + 1

    # Add remaining content
    if current_chunk:
        chunks.append(" ".join(current_chunk))

    return chunks


def chunk_documents(documents, chunk_size=500, overlap=100):
    """Chunk documents while preserving metadata and order."""

    all_chunks = []

    for doc in documents:

        chunks = chunk_text(
            doc["text"],
            chunk_size,
            overlap
        )

        for i, chunk in enumerate(chunks):

            all_chunks.append({
                "source": doc["source"],
                "chunk_id": i,
                "text": chunk,

                # Preserve document metadata
                "document_type": doc.get("document_type"),
                "grantha": doc.get("grantha"),
                "chapter": doc.get("chapter"),
                "section": doc.get("section")
            })

    return all_chunks
