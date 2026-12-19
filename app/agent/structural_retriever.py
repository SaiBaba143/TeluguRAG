class StructuralRetriever:
    """
    Deterministic metadata/structure lookup over the already-parsed chunks.

    This is not a replacement for dense/BM25 retrieval. It handles queries
    whose evidence is explicitly represented in document metadata, such as:

        grantha + chapter + verse + requested field

    It is document-agnostic and contains no question-specific rules.
    """

    def __init__(self, chunks):
        self.chunks = chunks
        self.by_key = {}

        for chunk in chunks:
            key = (
                self._norm(chunk.get("grantha")),
                self._norm(chunk.get("chapter")),
                self._norm(chunk.get("verse")),
            )
            self.by_key.setdefault(key, []).append(chunk)

    @staticmethod
    def _norm(value):
        if value is None:
            return None
        return str(value).strip().lower()

    def search(
        self,
        grantha=None,
        chapter=None,
        verse=None,
        verse_range=None,
        requested_fields=None,
        top_k=20,
    ):
        requested_fields = requested_fields or []

        candidates = self._select_candidates(
            grantha=grantha,
            chapter=chapter,
            verse=verse,
            verse_range=verse_range,
        )

        # Prefer chunks that directly represent requested fields.
        scored = []
        for chunk in candidates:
            score = self._field_score(chunk, requested_fields)

            if verse and self._verse_matches(
                requested_verse=verse,
                stored_verse=chunk.get("verse"),
                chapter=chapter,
            ):
                score += 10.0

            if chapter and self._norm(chunk.get("chapter")) == self._norm(chapter):
                score += 2.0

            if grantha and self._norm(chunk.get("grantha")) == self._norm(grantha):
                score += 2.0

            scored.append((score, chunk))

        scored.sort(
            key=lambda item: (
                -item[0],
                str(item[1].get("verse", "")),
                str(item[1].get("chunk_id", "")),
            )
        )

        return [chunk for _, chunk in scored[:top_k]]

    def _select_candidates(self, grantha, chapter, verse, verse_range):
        result = []

        start = end = None
        if verse_range:
            parsed = self._parse_range(verse_range)
            if parsed:
                start, end = parsed

        for chunk in self.chunks:
            if grantha and self._norm(chunk.get("grantha")) != self._norm(grantha):
                continue

            if chapter and self._norm(chunk.get("chapter")) != self._norm(chapter):
                continue

            chunk_verse = chunk.get("verse")

            if verse:
                if not self._verse_matches(
                    requested_verse=verse,
                    stored_verse=chunk_verse,
                    chapter=chapter,
                ):
                    continue

            elif start is not None and end is not None:
                number = self._verse_number(chunk_verse)
                if number is None or number < start or number > end:
                    continue

            result.append(chunk)

        return result

    @classmethod
    def _verse_matches(cls, requested_verse, stored_verse, chapter=None):
        """Match verse numbers stored as either `25` or `1.25`.

        A suffix-only match is allowed only when the chapter is known, so a
        request for verse 25 cannot accidentally match verse 25 in every
        chapter of a multi-chapter grantha.
        """
        requested = cls._norm(requested_verse)
        stored = cls._norm(stored_verse)

        if requested is None or stored is None:
            return False
        if requested == stored:
            return True
        if chapter is None:
            return False

        requested_number = cls._verse_number(requested)
        stored_number = cls._verse_number(stored)
        if requested_number is None or stored_number is None:
            return False
        if requested_number != stored_number:
            return False

        # If stored metadata has a chapter prefix (e.g. `1.25`), it must
        # agree with the separately supplied chapter metadata.
        if "." in stored:
            stored_prefix = stored.rsplit(".", 1)[0]
            if stored_prefix != cls._norm(chapter):
                return False

        # A fully-qualified request such as `2.25` must agree with chapter.
        if "." in requested:
            requested_prefix = requested.rsplit(".", 1)[0]
            if requested_prefix != cls._norm(chapter):
                return False

        return True

    @staticmethod
    def _verse_number(verse):
        if not verse:
            return None

        text = str(verse).strip()

        try:
            # Supports forms such as 1.25
            return int(text.split(".")[-1])
        except (ValueError, IndexError):
            return None

    @staticmethod
    def _parse_range(value):
        text = str(value).strip()

        # Supports "1.20-1.25" and "20-25"
        if "-" not in text:
            return None

        left, right = [x.strip() for x in text.split("-", 1)]

        try:
            left_num = int(left.split(".")[-1])
            right_num = int(right.split(".")[-1])
            return left_num, right_num
        except (ValueError, IndexError):
            return None

    @staticmethod
    def _field_score(chunk, fields):
        if not fields:
            return 0.0

        score = 0.0
        chunk_type = str(chunk.get("chunk_type", "")).lower()

        for field in fields:
            field = str(field).lower()

            if field == "speaker" and chunk.get("speaker"):
                score += 5.0

            elif field == "shloka" and "shloka" in chunk_type:
                score += 5.0

            elif field == "translation" and "translation" in chunk_type:
                score += 5.0

            elif field == "commentary" and "commentary" in chunk_type:
                score += 5.0

            elif field == "verse" and chunk.get("verse"):
                score += 4.0

            elif field == "chapter" and chunk.get("chapter"):
                score += 4.0

            elif field == "chapter_title" and chunk.get("chapter_title"):
                score += 4.0

        return score
