from planner import Planner

p = Planner()
raw = {
 "task_type":"multi_hop", "goal":"Explain a relationship using evidence",
 "information_needed":["evidence A","evidence B","connecting context"],
 "search_tasks":[
  {"objective":"Find A","query":"concept A","scope":"corpus","evidence_type":"primary_source","dependencies":[]},
  {"objective":"Find B","query":"concept B","scope":"corpus","evidence_type":"primary_source","dependencies":["Find A"]}],
 "operations":["retrieve","group_evidence","compare","synthesize"],
 "source_scope":"corpus", "requires_calculation":False,
 "requires_comparison":True, "requires_aggregation":False,
 "answer_requirements":["Ground claims in evidence"],
 "stop_condition":"Evidence for both concepts is sufficient."
}
plan = p._build(raw)
assert plan.task_type == "multi_hop"
assert len(plan.search_tasks) == 2
assert plan.search_tasks[1].dependencies == ("Find A",)
assert plan.requires_comparison
print("PASS: planner schema validation")
