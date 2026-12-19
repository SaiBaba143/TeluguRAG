
"""Evidence evaluation component for Agentic RAG."""

import json
from dataclasses import dataclass, asdict

try:
    from .llm import LLM
except ImportError:
    try:
        from app.llm import LLM
    except ImportError:
        from llm import LLM


@dataclass
class EvidenceDecision:
    sufficient: bool
    reason: str
    missing_information: tuple[str, ...] = ()
    follow_up_searches: tuple[str, ...] = ()
    verification_needed: bool = False

    def to_dict(self):
        return asdict(self)


class EvidenceJudgeError(RuntimeError):
    pass


class EvidenceJudge:

    SYSTEM_PROMPT = """You are the evidence-evaluation component of a general Agentic RAG system.
Do NOT answer the user's question. Judge whether collected evidence is sufficient
for a grounded answer based on the question and execution plan.
Check coverage of information requirements, direct support, dependencies,
contradictions, ambiguity, source suitability, and whether more evidence is
needed for calculations/comparisons/chronology/aggregation.
Do not invent facts or sources. Do not assume a particular book unless supplied.
Return ONLY JSON:
{"sufficient":true,"reason":"string","missing_information":["string"],
"follow_up_searches":["string"],"verification_needed":false}
Set sufficient=false if a material part would require guessing."""

    def __init__(
        self,
        llm: LLM | None = None,
        temperature: float = 0.0,
        max_tokens: int = 800,
    ):
        self.llm = llm if llm is not None else LLM()
        self.temperature = temperature
        self.max_tokens = max_tokens

    @staticmethod
    def _list(v):
        if v is None:
            return ()

        if isinstance(v, str):
            return (v,)

        if isinstance(v, (list, tuple)):
            return tuple(str(x) for x in v)

        raise EvidenceJudgeError("Expected list/string.")

    @staticmethod
    def _json(text):
        text = text.strip()

        if text.startswith("```"):
            lines = text.splitlines()[1:]

            if lines and lines[-1].strip().startswith("```"):
                lines = lines[:-1]

            text = "\n".join(lines).strip()

        try:
            data = json.loads(text)

        except json.JSONDecodeError:
            a, b = text.find("{"), text.rfind("}")

            if a < 0 or b <= a:
                raise EvidenceJudgeError(
                    "Judge returned invalid JSON."
                )

            try:
                data = json.loads(text[a:b + 1])

            except json.JSONDecodeError as exc:
                raise EvidenceJudgeError(
                    "Malformed judge JSON."
                ) from exc

        if not isinstance(data, dict):
            raise EvidenceJudgeError(
                "Judge JSON must be an object."
            )

        return data

    def _prompt(self, q, plan, evidence):
        plan = plan.to_dict() if hasattr(plan, "to_dict") else plan

        ev = []

        for x in evidence:
            x = (
                x.to_dict()
                if hasattr(x, "to_dict")
                else (
                    x.__dict__
                    if hasattr(x, "__dict__")
                    else x
                )
            )

            ev.append({
                "evidence_id": x.get("evidence_id"),
                "source": x.get("source"),
                "metadata": x.get("metadata", {}),
                "score": x.get("score"),
                "text": x.get("text", ""),
            })

        return (
            self.SYSTEM_PROMPT
            + "\n\nQUESTION:\n"
            + q
            + "\n\nPLAN:\n"
            + json.dumps(plan, ensure_ascii=False)
            + "\n\nEVIDENCE:\n"
            + json.dumps(ev, ensure_ascii=False)
            + "\n\nJSON:"
        )

    def judge(self, question, plan, evidence):
        if not question or not question.strip():
            raise ValueError("Question cannot be empty.")

        prompt = self._prompt(question, plan, evidence)

        try:
            raw = self.llm.generate(
                prompt,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
            )

        except Exception as exc:
            raise EvidenceJudgeError(
                f"Judge request failed: {exc}"
            ) from exc

        if not raw or not str(raw).strip():
            raise EvidenceJudgeError(
                "Judge returned empty response."
            )

        d = self._json(str(raw))

        if "sufficient" not in d or "reason" not in d:
            raise EvidenceJudgeError(
                "Missing required judge fields."
            )

        return EvidenceDecision(
            bool(d["sufficient"]),
            str(d["reason"]),
            self._list(d.get("missing_information", [])),
            self._list(d.get("follow_up_searches", [])),
            bool(d.get("verification_needed", False)),
        )
