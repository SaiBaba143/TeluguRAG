import json
import re


class EvidenceJudge:
    """
    Optional evidence judge. The default fast orchestration does not invoke this
    component for every query; retain it for explicit high-assurance workflows.
    """

    def __init__(self, llm=None):
        self.llm = llm

    def judge(self, question, context_chunks, execution=None):
        if not context_chunks:
            return {"answerable": False, "confidence": 0.0, "reason": "No evidence was retrieved."}

        exact = self._exact_verse_evidence(question, context_chunks)
        if exact:
            return {
                "answerable": True, "confidence": 1.0,
                "reason": "Requested verse identifier and source text are present."
            }

        if self.llm is None:
            return {
                "answerable": True, "confidence": 0.5,
                "reason": "Retrieved text exists; semantic sufficiency should be checked during grounded answer synthesis."
            }

        blocks = []
        for c in context_chunks:
            if not isinstance(c, dict):
                continue
            meta = [f"{k}: {c[k]}" for k in ("grantha", "chapter", "verse", "chunk_type", "speaker") if c.get(k)]
            blocks.append("\n".join(meta) + "\n\n" + str(c.get("text", "")).strip())

        prompt = f"""ప్రశ్నకు సమాధానం ఇవ్వడానికి ఈ evidence సరిపోతుందా?
Evidence వెలుపలి జ్ఞానం ఉపయోగించవద్దు. JSON మాత్రమే ఇవ్వండి.
ప్రశ్న: {question}
Evidence:
{chr(10).join(blocks)}
JSON: {{"answerable": true, "confidence": 0.0, "reason": "brief reason"}}"""

        try:
            raw = self.llm.generate(prompt, temperature=0.0, max_tokens=250)
            data = self._extract_json(raw)
            if isinstance(data, dict) and isinstance(data.get("answerable"), bool):
                return {
                    "answerable": data["answerable"],
                    "confidence": max(0.0, min(1.0, float(data.get("confidence", 0.0)))),
                    "reason": str(data.get("reason", "")).strip(),
                }
        except Exception:
            pass

        return {
            "answerable": True, "confidence": 0.5,
            "reason": "Judge unavailable; defer strict evidence sufficiency to answer synthesis."
        }

    @staticmethod
    def _exact_verse_evidence(question, chunks):
        match = re.search(r"(?<!\d)(\d{1,3})\.(\d{1,3})(?!\d)", str(question or ""))
        if not match:
            return False
        wanted = f"{match.group(1)}.{match.group(2)}"
        return any(
            isinstance(c, dict)
            and str(c.get("verse", "")).strip() == wanted
            and str(c.get("chunk_type", "")).lower() in {"shloka", "translation"}
            and bool(str(c.get("text", "")).strip())
            for c in chunks
        )

    @staticmethod
    def _extract_json(raw):
        text = str(raw or "").strip()
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
        text = re.sub(r"\s*```$", "", text)
        decoder = json.JSONDecoder()
        for i, char in enumerate(text):
            if char == "{":
                try:
                    obj, _ = decoder.raw_decode(text[i:])
                    if isinstance(obj, dict):
                        return obj
                except json.JSONDecodeError:
                    continue
        return None
