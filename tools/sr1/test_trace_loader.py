#!/usr/bin/env python3
"""Pure-parser self-test for trace_loader (no GPU / vLLM / FAISS needed).

Validates the sr1 + dr schema handling against the real trace files. Defaults point
at the AGInf-Mem-new datasets; override with --dr / --sr1.

Run:  $VLITE_PY tools/sr1/test_trace_loader.py
"""
import argparse
import os

import trace_loader as tl

DEF_DR = os.environ.get(
    "DR_TRACE",
    "./data/traces/deep_research/records_success_trunc.json")
DEF_SR1 = os.environ.get(
    "SR1_TRACE",
    "./data/traces/search_r1/records-1.jsonl")


def _check_plan(recs, task):
    """turn_plan must yield (int_tokens, list_of_str_queries, str_info) triples."""
    total_searches = 0
    for r in recs:
        plan = tl.turn_plan(r, task)
        assert plan, "empty plan"
        for toks, qs, info in plan:
            assert isinstance(toks, int) and toks > 0, f"bad tokens {toks!r}"
            assert isinstance(qs, list) and all(isinstance(q, str) for q in qs), f"bad queries {qs!r}"
            assert isinstance(info, str), f"bad info {type(info)}"
            if info:
                assert info.lstrip().startswith("<information>"), "info not a <information> block"
            total_searches += len(qs)
    return total_searches


def check_dr(path):
    print(f"[dr]  loading {path}")
    recs = tl.load_records(path)
    task = tl.resolve_task("auto", recs)
    assert task == "dr", f"expected dr, detected {task}"
    # every recorded search should be extracted exactly (queries == sum num_searches)
    q_extracted = sum(len(tl.iter_search_queries(r, task)) for r in recs)
    q_reported = sum(r.get("num_searches", 0) for r in recs)
    plan_searches = _check_plan(recs, task)
    print(f"[dr]  records={len(recs)} extracted_queries={q_extracted} "
          f"reported_num_searches={q_reported} plan_searches={plan_searches}")
    assert q_extracted == q_reported, f"query count {q_extracted} != num_searches {q_reported}"
    assert plan_searches == q_reported, f"plan searches {plan_searches} != num_searches {q_reported}"
    # turn_plan token budgets come from usage.completion_tokens (bounded by gen_cap)
    p0 = tl.turn_plan(recs[0], task)
    assert any(qs for _, qs, _ in p0), "record0 has no searches in plan"
    print(f"[dr]  record0: n_turns={len(p0)} example_turn={tuple((p0[0][0], len(p0[0][1]), len(p0[0][2])))}")
    print("[dr]  OK")


def check_sr1(path):
    if not os.path.exists(path):
        print(f"[sr1] SKIP (not found): {path}")
        return
    print(f"[sr1] loading {path}")
    recs = tl.load_records(path, limit=200)
    task = tl.resolve_task("auto", recs)
    assert task == "sr1", f"expected sr1, detected {task}"
    q = sum(len(tl.iter_search_queries(r, task)) for r in recs)
    plan_searches = _check_plan(recs, task)
    print(f"[sr1] records={len(recs)} extracted_queries={q} plan_searches={plan_searches}")
    # sr1 always has the top-level question as a query
    assert q >= len(recs), "sr1 should yield >= one query (question) per record"
    print("[sr1] OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dr", default=DEF_DR)
    ap.add_argument("--sr1", default=DEF_SR1)
    args = ap.parse_args()
    check_dr(args.dr)
    check_sr1(args.sr1)
    print("ALL TRACE_LOADER TESTS PASSED")


if __name__ == "__main__":
    main()
