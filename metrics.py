def hit_at_k(expected_ids, retrieved_ids, k):
    expected = set(list(map(str, expected_ids or [])))
    if not expected: return None
    return 1.0 if any(x in expected for x in list(map(str, retrieved_ids or []))[:k]) else 0.0

def reciprocal_rank(expected_ids, retrieved_ids):
    expected = set(list(map(str, expected_ids or [])))
    if not expected: return None
    for rank, x in enumerate(list(map(str, retrieved_ids or [])), 1):
        if x in expected: return 1.0 / rank
    return 0.0

def aggregate(records):
    rows = [r for r in records if r.get("expected_verse_ids")]
    if not rows:
        return {"measurable_cases":0,"hit_at_1":None,"hit_at_5":None,"mrr":None}
    h1=[hit_at_k(r["expected_verse_ids"],r["retrieved_verse_ids"],1) for r in rows]
    h5=[hit_at_k(r["expected_verse_ids"],r["retrieved_verse_ids"],5) for r in rows]
    rr=[reciprocal_rank(r["expected_verse_ids"],r["retrieved_verse_ids"]) for r in rows]
    return {"measurable_cases":len(rows),"hit_at_1":sum(h1)/len(h1),
            "hit_at_5":sum(h5)/len(h5),"mrr":sum(rr)/len(rr)}
