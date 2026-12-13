from judge import EvidenceJudge
class P:
    def to_dict(self): return {"goal":"connect A and B","information_needed":["A","B"],"operations":["retrieve","compare"]}
class E:
    def __init__(self): self.evidence_id="e1"; self.text="Evidence A"; self.source="test"; self.metadata={}; self.score=1
def main():
    j=EvidenceJudge()
    p=j._prompt("How are A and B related?",P(),[E()])
    assert "Evidence A" in p and "information_needed" in p
    d=j._json('{"sufficient":false,"reason":"B missing","missing_information":["B"],"follow_up_searches":["find B"],"verification_needed":true}')
    assert d["sufficient"] is False and j._list(d["missing_information"])==("B",)
    print("PASS: judge prompt construction")
    print("PASS: judge JSON parsing")
    print("PASS: insufficiency representation")
if __name__=="__main__":main()
