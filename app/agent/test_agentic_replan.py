from agentic_rag import AgenticRAG

class Planner:
    def plan(self, q): return {"name":"initial"}

class Executor:
    def __init__(self): self.n=0
    def execute_plan(self, p):
        self.n += 1
        if self.n == 1:
            return {"context":[{"verse":"1.7","text":"Related but insufficient."}]}
        return {"context":[{"verse":"1.1","text":"ధృతరాష్ట్రుడు సంజయుడిని అడిగాడు."}]}

class Judge:
    def __init__(self): self.n=0
    def judge(self, q, c):
        self.n += 1
        if self.n == 1:
            return {"answerable":False,"confidence":0.1,"reason":"missing answer"}
        return {"answerable":True,"confidence":0.95,"reason":"direct answer"}

class Replanner:
    def __init__(self): self.n=0
    def replan(self, q, p, e, j):
        self.n += 1
        assert not j["answerable"]
        return {"name":"replanned"}

class LLM:
    def generate(self, prompt, **kwargs):
        assert "ధృతరాష్ట్రుడు సంజయుడిని అడిగాడు" in prompt
        return "ధృతరాష్ట్రుడు సంజయుడిని అడిగాడు."

def main():
    ex, judge, rp = Executor(), Judge(), Replanner()
    r = AgenticRAG(Planner(), ex, LLM(), rp, judge, max_replans=1)
    out = r.ask("ధృతరాష్ట్రుడు సంజయుడిని ఏమి అడిగాడు?")
    assert len(out["attempts"]) == 2
    assert rp.n == 1
    print("PASS: insufficient evidence -> bounded replan")

if __name__ == "__main__": main()
