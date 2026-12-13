import json, requests
from dataclasses import dataclass, asdict

try:
    from .config import LLM_SERVER_URL
except ImportError:
    try: from config import LLM_SERVER_URL
    except ImportError: LLM_SERVER_URL="http://127.0.0.1:8080"

@dataclass
class EvidenceDecision:
    sufficient: bool
    reason: str
    missing_information: tuple[str,...]=()
    follow_up_searches: tuple[str,...]=()
    verification_needed: bool=False
    def to_dict(self): return asdict(self)

class EvidenceJudgeError(RuntimeError): pass

class EvidenceJudge:
    SYSTEM_PROMPT="""You are the evidence-evaluation component of a general Agentic RAG system.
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
    def __init__(self,server_url=LLM_SERVER_URL,timeout=120,temperature=0.0,max_tokens=900):
        self.server_url=server_url.rstrip("/"); self.timeout=timeout
        self.temperature=temperature; self.max_tokens=max_tokens
    @staticmethod
    def _list(v):
        if v is None:return ()
        if isinstance(v,str):return (v,)
        if isinstance(v,list):return tuple(str(x) for x in v)
        raise EvidenceJudgeError("Expected list/string.")
    @staticmethod
    def _json(text):
        text=text.strip()
        if text.startswith("```"):
            lines=text.splitlines()[1:]
            if lines and lines[-1].strip().startswith("```"):lines=lines[:-1]
            text="\n".join(lines).strip()
        try:return json.loads(text)
        except json.JSONDecodeError:
            a,b=text.find("{"),text.rfind("}")
            if a<0 or b<=a:raise EvidenceJudgeError("Judge returned invalid JSON.")
            try:return json.loads(text[a:b+1])
            except json.JSONDecodeError as e:raise EvidenceJudgeError("Malformed judge JSON.") from e
    def _prompt(self,q,plan,evidence):
        plan=plan.to_dict() if hasattr(plan,"to_dict") else plan
        ev=[]
        for x in evidence:
            x=x.to_dict() if hasattr(x,"to_dict") else (x.__dict__ if hasattr(x,"__dict__") else x)
            ev.append({"evidence_id":x.get("evidence_id"),"source":x.get("source"),
                       "metadata":x.get("metadata",{}),"score":x.get("score"),
                       "text":x.get("text","")})
        return self.SYSTEM_PROMPT+"\n\nQUESTION:\n"+q+"\n\nPLAN:\n"+json.dumps(plan,ensure_ascii=False)+"\n\nEVIDENCE:\n"+json.dumps(ev,ensure_ascii=False)+"\n\nJSON:"
    def judge(self,question,plan,evidence):
        if not question.strip():raise ValueError("Question cannot be empty.")
        try:
            r=requests.post(self.server_url+"/completion",
                json={"prompt":self._prompt(question,plan,evidence),
                      "temperature":self.temperature,"n_predict":self.max_tokens},timeout=self.timeout)
            r.raise_for_status()
        except requests.RequestException as e:raise EvidenceJudgeError(f"Judge request failed: {e}") from e
        raw=r.json().get("content","")
        if not raw:raise EvidenceJudgeError("Judge returned empty response.")
        d=self._json(raw)
        if "sufficient" not in d or "reason" not in d:raise EvidenceJudgeError("Missing required judge fields.")
        return EvidenceDecision(bool(d["sufficient"]),str(d["reason"]),
            self._list(d.get("missing_information",[])),
            self._list(d.get("follow_up_searches",[])),
            bool(d.get("verification_needed",False)))
