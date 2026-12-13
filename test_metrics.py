from metrics import hit_at_k, reciprocal_rank, aggregate

assert hit_at_k(["1.1"],["1.1","1.2"],1)==1.0
assert hit_at_k(["1.1"],["1.2","1.1"],1)==0.0
assert hit_at_k(["1.1"],["1.2","1.1"],5)==1.0
assert reciprocal_rank(["1.1"],["1.2","1.1"])==0.5
s=aggregate([{"expected_verse_ids":["1.1"],"retrieved_verse_ids":["1.2","1.1"]}])
assert s["hit_at_5"]==1.0 and s["mrr"]==0.5
print("PASS: benchmark metrics")
