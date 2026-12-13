from pathlib import Path
from benchmark import BenchmarkRunner, load_cases
from metrics import aggregate
from example_wiring import build_rag

BASE=Path(__file__).parent

def main():
    cases=load_cases(BASE/"benchmark_cases.json")
    records=BenchmarkRunner(build_rag(),cases).run()
    BenchmarkRunner.save_jsonl(records,BASE/"benchmark_results.jsonl")
    s=aggregate(records)
    print("\n=== AGENTIC RAG BENCHMARK ===")
    print("Cases:",len(records))
    print("Measurable:",s["measurable_cases"])
    if s["hit_at_1"] is not None:
        print(f"Hit@1 : {s['hit_at_1']:.3f}")
        print(f"Hit@5 : {s['hit_at_5']:.3f}")
        print(f"MRR   : {s['mrr']:.3f}")
    print("Results:",BASE/"benchmark_results.jsonl")

if __name__=="__main__":
    main()
