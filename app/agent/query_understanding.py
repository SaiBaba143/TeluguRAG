import json
import re


class QueryUnderstanding:
    """
    Converts a natural-language question into a small, validated,
    document-agnostic query representation.

    This component does not retrieve documents and does not contain
    question-specific retrieval rules.
    """

    ALLOWED_INTENTS = {
        "semantic_qa",
        "structural_lookup",
        "entity_relation",
        "multi_hop",
        "unknown",
    }

    ALLOWED_FIELDS = {
        "speaker",
        "verse",
        "chapter",
        "chapter_title",
        "shloka",
        "translation",
        "commentary",
        "event",
        "entity",
        "relation",
        "sequence",
        "location",
        "time",
    }

    def __init__(self, llm=None):
        self.llm = llm

    def analyze(self, question):
        if not question or not question.strip():
            raise ValueError("question cannot be empty")

        question = question.strip()

        if self.llm is None:
            return self._fallback(question)

        prompt = f"""మీరు ఒక RAG Query Understanding component.

వినియోగదారు ప్రశ్న:
{question}

ప్రశ్నను document-agnostic structured representation గా మార్చండి.

నియమాలు:
1. మీ స్వంత జ్ఞానంతో ప్రశ్నకు సమాధానం ఇవ్వవద్దు.
2. ప్రశ్నలో స్పష్టంగా ఉన్న information మాత్రమే extract చేయండి.
3. document/grantha పేరు ఉంటే మాత్రమే గుర్తించండి.
4. chapter లేదా verse reference ఉంటే మాత్రమే గుర్తించండి.
5. "మొదటి శ్లోకం", "రెండవ అధ్యాయం" వంటి ordinal references ను
   సాధ్యమైనంతవరకు normalize చేయండి.
6. requested_fields లో ప్రశ్న అడుగుతున్న information type మాత్రమే పెట్టండి.
7. ప్రశ్న structural lookup అయితే intent=structural_lookup.
8. ఒక answer కోసం ఒకదానికంటే ఎక్కువ evidence pieces అవసరమైతే
   intent=multi_hop.
9. సాధారణ content question అయితే intent=semantic_qa.
10. JSON మాత్రమే ఇవ్వండి.

Schema:
{{
  "original_question": "{question}",
  "intent": "semantic_qa|structural_lookup|entity_relation|multi_hop|unknown",
  "grantha": null,
  "chapter": null,
  "chapter_title": null,
  "verse": null,
  "verse_range": null,
  "entities": [],
  "requested_fields": [],
  "relations": [],
  "temporal_or_sequence_reference": null,
  "search_terms": [],
  "constraints": []
}}
"""

        raw = self.llm.generate(
            prompt,
            temperature=0.0,
            max_tokens=350,
        )
        return self._validate(raw, question)

    def _validate(self, raw, question):
        data = self._parse_json(raw)

        if data is None:
            return self._fallback(question)

        result = {
            "original_question": question,
            "intent": data.get("intent", "unknown"),
            "grantha": self._clean(data.get("grantha")),
            "chapter": self._clean(data.get("chapter")),
            "chapter_title": self._clean(data.get("chapter_title")),
            "verse": self._clean(data.get("verse")),
            "verse_range": self._clean(data.get("verse_range")),
            "entities": self._list(data.get("entities")),
            "requested_fields": self._allowed_fields(data.get("requested_fields")),
            "relations": self._list(data.get("relations")),
            "temporal_or_sequence_reference": self._clean(
                data.get("temporal_or_sequence_reference")
            ),
            "search_terms": self._list(data.get("search_terms")),
            "constraints": self._list(data.get("constraints")),
        }

        if result["intent"] not in self.ALLOWED_INTENTS:
            result["intent"] = "unknown"

        return result

    @staticmethod
    def _parse_json(raw):
        if isinstance(raw, dict):
            return raw

        text = str(raw).strip()
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return None

    @staticmethod
    def _clean(value):
        if value is None:
            return None
        value = str(value).strip()
        return value if value else None

    @staticmethod
    def _list(value):
        if value is None:
            return []
        if isinstance(value, list):
            return [str(x).strip() for x in value if str(x).strip()]
        return [str(value).strip()] if str(value).strip() else []

    def _allowed_fields(self, value):
        return [
            x for x in self._list(value)
            if x in self.ALLOWED_FIELDS
        ]

    @staticmethod
    def _fallback(question):
        """
        Conservative fallback.

        It extracts explicit verse notation such as 1.25 but does not
        pretend to understand natural-language semantics without an LLM.
        """
        verse = None
        match = re.search(r"\b(\d+)\.(\d+)\b", question)
        if match:
            verse = f"{match.group(1)}.{match.group(2)}"

        return {
            "original_question": question,
            "intent": "unknown",
            "grantha": None,
            "chapter": None,
            "chapter_title": None,
            "verse": verse,
            "verse_range": None,
            "entities": [],
            "requested_fields": [],
            "relations": [],
            "temporal_or_sequence_reference": None,
            "search_terms": [],
            "constraints": [],
        }
