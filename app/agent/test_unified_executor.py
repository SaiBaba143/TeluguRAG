from search_executor import SearchExecutor

class R:
    def search(self, q, top_k=15): return [{"chunk_id":"semantic","text":"s"}]
class RR:
    def rerank(self, q, r, top_k=5): return r
class C:
    def expand(self, x): return x
    def merge_task_results(self, ts):
        return [c for t in ts for c in t.get("results", [])]
class S:
    def search(self, **kw): return [{"chunk_id":"structured","verse":kw["verse"],"text":"x"}]
class M:
    def execute(self, hops, **kw): return {"context":[{"chunk_id":"multi","text":"m"}],"hops":[]}

def main():
    e = SearchExecutor(R(), RR(), C(), S(), M())
    assert e.execute_task({"task_type":"semantic_search","query":"x"})["results"][0]["chunk_id"] == "semantic"
    assert e.execute_task({"task_type":"structured_lookup","verse":"1.1"})["results"][0]["chunk_id"] == "structured"
    assert e.execute_task({"task_type":"multi_hop","hops":[]})["context"][0]["chunk_id"] == "multi"
    print("PASS: unified SearchExecutor routes all retrieval modes")

if __name__ == "__main__": main()
