from   agentic_rag import AgenticRAG

class Q:
    def analyze(self,q): return {"intent":"structural_lookup","verse":"1.1","requested_fields":["speaker"]}
class P:
    def plan(self,q,x):
        assert x["verse"]=="1.1"
        return {"task_type":"structured_lookup","tasks":[{"task_type":"structured_lookup","verse":"1.1"}]}
class E:
    def execute_plan(self,p):
        return {"context":[{"verse":"1.1","speaker":"ధృతరాష్ట్ర","text":"ధృతరాష్ట్రుడు సంజయుడిని అడిగాడు."}]}
class J:
    def judge(self,q,c): return {"answerable":True,"confidence":.99,"reason":"direct"}
class L:
    def generate(self,p,**kw):
        assert "ధృతరాష్ట్రుడు సంజయుడిని అడిగాడు" in p
        return "ధృతరాష్ట్రుడు."

def main():
    r=AgenticRAG(Q(),P(),E(),L(),evidence_judge=J())
    out=r.ask("భగవద్గీత మొదటి శ్లోకంలో ఎవరు మాట్లాడుతున్నారు?")
    assert out["answer"]=="ధృతరాష్ట్రుడు."
    print("PASS: unified AgenticRAG")

if __name__=="__main__": main()
