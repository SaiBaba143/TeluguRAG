import re


class QueryUnderstanding:
    """
    Lightweight, deterministic query router.

    It extracts explicit structure and classifies the broad task type without
    spending an LLM call. Retrieval and answer generation remain corpus-grounded.
    """

    ALLOWED_INTENTS = {"semantic_qa", "structural_lookup", "entity_relation", "multi_hop", "unknown"}
    ALLOWED_FIELDS = {
        "speaker", "verse", "chapter", "chapter_title", "shloka",
        "translation", "commentary", "event", "entity", "relation",
        "sequence", "location", "time",
    }

    ORDINALS = {
        "మొదటి": "1", "ప్రథమ": "1", "ఒకటవ": "1",
        "రెండవ": "2", "రెండో": "2", "ద్వితీయ": "2",
        "మూడవ": "3", "మూడో": "3", "తృతీయ": "3",
        "నాల్గవ": "4", "నాలుగవ": "4", "చతుర్థ": "4",
        "ఐదవ": "5", "పంచమ": "5", "ఆరవ": "6", "ఆరవ": "6",
        "ఏడవ": "7", "ఎనిమిదవ": "8", "తొమ్మిదవ": "9",
        "పదవ": "10",
    }

    def __init__(self, llm=None):
        # Kept for backwards compatibility. This component intentionally does
        # not call the LLM; classification must not add a call to every query.
        self.llm = llm

    def analyze(self, question):
        if not question or not str(question).strip():
            raise ValueError("question cannot be empty")
        q = str(question).strip()
        lower = q.lower()

        grantha = "భగవద్గీత" if "భగవద్గీత" in q else None
        chapter = None
        verse = None
        verse_range = None

        # Explicit chapter.verse notation, e.g. 1.25 or 2.47.
        numeric = re.search(r"(?<!\d)(\d{1,3})\.(\d{1,3})(?!\d)", q)
        if numeric:
            chapter, verse = numeric.group(1), numeric.group(2)

        # Telugu/Arabic ordinal references.
        if chapter is None:
            chapter_match = re.search(r"([1-9]\d?)\s*(?:వ|వది)?\s*అధ్యాయ", q)
            if chapter_match:
                chapter = chapter_match.group(1)
            else:
                for word, number in self.ORDINALS.items():
                    if re.search(re.escape(word) + r"\s*అధ్యాయ", q):
                        chapter = number
                        break

        if verse is None:
            verse_match = re.search(r"([1-9]\d{0,2})\s*(?:వ|వది)?\s*శ్లోక", q)
            if verse_match:
                verse = verse_match.group(1)
            else:
                for word, number in self.ORDINALS.items():
                    if re.search(re.escape(word) + r"\s*శ్లోక", q):
                        verse = number
                        break

        # "మొదటి శ్లోకం" without an explicit chapter means chapter 1, verse 1
        # for a text's opening verse, not an arbitrary chapter.
        if verse == "1" and chapter is None and re.search(r"(మొదటి|ప్రథమ)\s*శ్లోక", q):
            chapter = "1"

        # Range support: 1.20-1.25, 20 నుంచి 25 శ్లోకాల వరకు, etc.
        range_match = re.search(
            r"(?:(\d{1,3})\.)?(\d{1,3})\s*(?:నుంచి|నుండి|-|–)\s*"
            r"(?:(\d{1,3})\.)?(\d{1,3})\s*శ్లోక",
            q
        )
        if range_match:
            c1, v1, c2, v2 = range_match.groups()
            chapter = chapter or c1 or c2
            verse_range = f"{v1}-{v2}"
            verse = None

        requested = self._requested_fields(q)
        if chapter and (verse or verse_range):
            intent = "structural_lookup"
            if not requested:
                requested = ["shloka", "translation"]
        else:
            intent = self._classify_intent(q)

        entities = []
        for name in ("ధృతరాష్ట్రుడు", "సంజయుడు", "అర్జునుడు", "కృష్ణుడు", "భీష్ముడు", "ద్రోణుడు"):
            if name in q:
                entities.append(name)

        return {
            "original_question": q,
            "intent": intent,
            "grantha": grantha,
            "chapter": chapter,
            "chapter_title": None,
            "verse": verse,
            "verse_range": verse_range,
            "entities": entities,
            "requested_fields": requested,
            "relations": [],
            "temporal_or_sequence_reference": self._sequence_hint(q),
            "search_terms": [q],
            "constraints": [],
        }

    def _requested_fields(self, q):
        fields = []
        if re.search(r"ఎవరు\s*(మాట్లాడ|చెప్ప)|వక్త|మాట్లాడుతున్నారు", q):
            # Include source/translation chunks too, so context expansion can
            # carry speaker metadata from sibling records for the same verse.
            fields.extend(["speaker", "shloka", "translation"])
        if re.search(r"మూల\s*శ్లోక|శ్లోకం\s*ఇవ్వ|శ్లోకాన్ని\s*ఇవ్వ", q):
            fields.append("shloka")
        if re.search(r"అనువాద|తెలుగు\s*అర్థం|భావం|తాత్పర్యం", q):
            fields.append("translation")
        if re.search(r"భాష్యం|వ్యాఖ్యానం|వివరణ", q):
            fields.append("commentary")
        if re.search(r"ఏమి\s*చెప్పారు|ఏముంది|ఏమి\s*ఉంది", q):
            fields.extend(["shloka", "translation"])
        return list(dict.fromkeys(f for f in fields if f in self.ALLOWED_FIELDS))

    @staticmethod
    def _sequence_hint(q):
        if any(x in q for x in ("తరువాత", "తర్వాత", "ముందు", "ఆపై", "అనంతరం")):
            return "sequence"
        return None

    @staticmethod
    def _classify_intent(q):
        # Multi-hop requires multiple linked facts, not merely a long question.
        linked = any(x in q for x in ("వారిని చూసిన తరువాత", "అలా జరిగిన తరువాత",
                                      "దాని తరువాత", "ఎవరు సమకూడారు", "ఎలా మారింది",
                                      "పరిస్థితి ఎలా", "కారణం ఏమిటి"))
        question_parts = sum(1 for x in ("ఎవరు", "ఏమి", "ఎలా", "ఎక్కడ", "ఎప్పుడు") if x in q)
        if linked or question_parts >= 2 and any(x in q for x in ("తరువాత", "తర్వాత", "మరియు", "అయితే")):
            return "multi_hop"
        if any(x in q for x in ("ఎవరి మధ్య", "ఎవరికి", "ఎవరితో", "సంబంధం", "ఎవరు")):
            return "entity_relation"
        return "semantic_qa"
