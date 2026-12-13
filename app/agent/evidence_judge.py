import json,re

class EvidenceJudge:
    """Judges the complete combined evidence, including all multi-hop evidence."""
    def __init__(self,llm=None): self.llm=llm
    def judge(self,question,context_chunks,execution=None):
        if not context_chunks:
            return {"answerable":False,"confidence":0.0,"reason":"No evidence was retrieved."}
        if self.llm is None:
            return {"answerable":False,"confidence":0.0,"reason":"No evidence judge LLM configured."}
        blocks=[]
        for c in context_chunks:
            meta=[]
            for label,key in (("గ్రంథం","grantha"),("అధ్యాయం","chapter"),
                              ("శ్లోకం","verse"),("రకం","chunk_type"),("వక్త","speaker")):
                if c.get(key): meta.append(f"{label}: {c[key]}")
            blocks.append("\n".join(meta)+"\n\n"+c.get("text","").strip())
        prompt=f"""మీరు RAG evidence evaluator.
ప్రశ్న:
{question}
మొత్తం evidence:
{"\n\n---\n\n".join(blocks)}

ఈ evidence మొత్తం కలిసి ప్రశ్నకు సమాధానం ఇవ్వడానికి సరిపోతుందా?
నియమాలు:
1. మీ స్వంత జ్ఞానాన్ని ఉపయోగించవద్దు.
2. evidence లో లేని విషయాలను ఊహించవద్దు.
3. multi-hop అయితే అవసరమైన evidence pieces అన్నీ ఉన్నాయా చూడండి.
4. కేవలం topic సంబంధం ఉండటం సరిపోదు.
5. JSON మాత్రమే ఇవ్వండి.

{{"answerable": true, "confidence": 0.0, "reason": "brief reason"}}"""
        raw=self.llm.generate(prompt,temperature=0.0,max_tokens=220)
        text=re.sub(r"^```(?:json)?\s*","",str(raw).strip())
        text=re.sub(r"\s*```$","",text).strip()
        try:d=json.loads(text)
        except json.JSONDecodeError:
            return {"answerable":False,"confidence":0.0,"reason":"Invalid evidence-judge JSON."}
        try: conf=float(d.get("confidence",0.0))
        except: conf=0.0
        return {"answerable":d.get("answerable") is True,
                "confidence":max(0,min(1,conf)),
                "reason":str(d.get("reason","")).strip()}
