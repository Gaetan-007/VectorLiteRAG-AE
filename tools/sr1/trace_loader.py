#!/usr/bin/env python3
"""Trace loading + turn-plan extraction for the VectorLiteRAG replay harness.

Two agentic-RAG trace schemas are supported, both retrieving against the SAME
wiki-25 IVF-Flat (IP) index:

  task="sr1"  Search-R1 records (JSONL, records-*.jsonl). One blob turn per step;
              search queries live as <search>..</search> in llm_output and the oracle
              docs as <information>..</information> in reasoning_trace. Sequential:
              at most one retrieval per turn.

  task="dr"   DeepResearch records (JSON array, records_success*.json). Each
              trace_turns[] entry is a parallel search "wave" with an explicit
              searches:[{query,k,retrieval_result,...}] list, a pre-formatted
              information_injected oracle block, and usage.completion_tokens.

Both consumers import this module so the schema logic lives in ONE place:
  - replay.py          (online: turn_plan -> vLLM generate + retrieval)
  - vlite_partition.py (offline: iter_search_queries -> cluster-heat profiling)

The retriever's docs are discarded in both cases (oracle info is injected), so this
module never needs the recorded retrieval_result for replay correctness — only the
query text (retrieval latency/SLO) and the info block (LLM context).
"""
import json
import re

SEARCH_RE = re.compile(r"<search>(.*?)</search>", re.DOTALL)
INFO_RE = re.compile(r"<information>(.*?)</information>", re.DOTALL)
THINK_RE = re.compile(r"<think\b[^>]*>.*?</think>\s*", re.DOTALL | re.IGNORECASE)

TASKS = ("sr1", "dr")


# --------------------------------------------------------------------------
# record loading (JSON array or JSONL)
# --------------------------------------------------------------------------
def load_records(path, limit=0):
    """Load a trace file into a list of record dicts.

    Accepts a JSON array (``*.json`` — DeepResearch records_success_trunc.json) or
    JSONL (``*.jsonl`` — Search-R1). ``limit`` caps the number of RECORDS (0 = all).
    Sorted by ``arrival_offset_s`` when present; DeepResearch records lack it (all
    0.0 -> input order preserved) and Poisson arrivals override it at replay time.
    """
    p = str(path)
    recs = []
    if p.endswith(".json"):
        data = json.load(open(p))
        recs = data if isinstance(data, list) else list(data.values())
        if limit and len(recs) > limit:
            recs = recs[:limit]
    else:
        with open(p) as f:
            for line in f:
                line = line.strip()
                if line:
                    recs.append(json.loads(line))
                if limit and len(recs) >= limit:
                    break
    recs.sort(key=lambda r: r.get("arrival_offset_s", 0.0))
    return recs


def detect_task(recs):
    """Auto-detect the trace schema. DeepResearch turns carry a
    ``searches:[{query,..}]`` list; Search-R1 turns do not. Falls back to 'sr1'."""
    for r in recs[:8]:
        for t in (r.get("trace_turns") or []):
            ss = t.get("searches")
            if isinstance(ss, list) and ss and isinstance(ss[0], dict) and "query" in ss[0]:
                return "dr"
    return "sr1"


def resolve_task(task, recs):
    """Map a possibly-'auto' --task value to a concrete schema."""
    if task in (None, "auto"):
        return detect_task(recs)
    if task not in TASKS:
        raise ValueError(f"unknown task {task!r}; expected one of {TASKS} or 'auto'")
    return task


# --------------------------------------------------------------------------
# offline: all retrieval query strings in a record (for cluster-heat profiling)
# --------------------------------------------------------------------------
def iter_search_queries(rec, task):
    """Return every retrieval query string issued by this record."""
    if task == "dr":
        out = []
        for t in (rec.get("trace_turns") or []):
            got = False
            for s in (t.get("searches") or []):
                q = (s or {}).get("query")
                if q:
                    out.append(q)
                    got = True
            if not got and t.get("search_query"):
                out.append(t["search_query"])
        return out
    # sr1: top-level question + explicit <search> queries in per-turn llm_output
    out = []
    if rec.get("question"):
        out.append(rec["question"])
    for t in (rec.get("trace_turns") or []):
        for m in SEARCH_RE.findall(t.get("llm_output", "") or ""):
            m = m.strip()
            if m:
                out.append(m)
    return out


def collect_queries(recs, task, max_q):
    """Flatten iter_search_queries across records up to ``max_q`` (heat sample)."""
    qs = []
    for r in recs:
        qs.extend(iter_search_queries(r, task))
        if max_q and len(qs) >= max_q:
            break
    return qs[:max_q] if max_q else qs


# --------------------------------------------------------------------------
# online: per-turn replay plan
# --------------------------------------------------------------------------
def turn_plan(rec, task, no_thinking=True, gen_cap=131072):
    """Per-turn replay plan: list of ``(gen_tokens, [query, ...], oracle_info)``.

    A turn issues ``len([query,...])`` retrievals — a *parallel wave* for DR — and
    the driver injects ``oracle_info`` (the recorded <information> block) afterwards,
    discarding whatever the live retriever returned.
    """
    if task == "dr":
        return _turn_plan_dr(rec, gen_cap)
    return _turn_plan_sr1(rec, no_thinking, gen_cap)


def _turn_plan_dr(rec, gen_cap):
    plan = []
    for t in (rec.get("trace_turns") or []):
        qs = [s.get("query", "") for s in (t.get("searches") or []) if (s or {}).get("query")]
        if not qs and t.get("search_query"):
            qs = [t["search_query"]]
        # per-turn generation length = the recorded usage.completion_tokens, capped by
        # gen_cap (AGInf-Mem --cap-tokens, default 128k). The driver forces this many
        # tokens with ignore_eos, so per-turn decode cost matches the real agent.
        comp = int((t.get("usage") or {}).get("completion_tokens", 0)) or 64
        info = t.get("information_injected", "") or ""
        plan.append((min(comp, gen_cap), qs, info))
    return plan or [(64, [], "")]


def _turn_plan_sr1(rec, no_thinking, gen_cap):
    """Original replay.py.turn_plan semantics, extended to also carry the per-turn
    oracle <information> block (parsed from reasoning_trace)."""
    turns = rec.get("trace_turns", []) or []
    infos = INFO_RE.findall(rec.get("reasoning_trace", "") or "")
    # explicit <search> queries if present in per-turn output
    explicit = []
    for t in turns:
        explicit.append([s.strip() for s in SEARCH_RE.findall(t.get("llm_output", "") or "")
                         if s.strip()])
    n_search = rec.get("num_searches", 0) or sum(len(e) for e in explicit) or len(infos)

    plan = []
    search_budget = n_search
    for i, t in enumerate(turns):
        raw = t.get("llm_output", "") or ""
        if no_thinking:
            stripped = THINK_RE.sub("", raw).lstrip()
            toks = len(stripped) // 3 + 64          # HedraRAG no-thinking token budget
        else:
            toks = int(t.get("step_completion_tokens", 0)) or 64
        # fire a retrieval at the end of each non-final turn (trace pattern:
        # n_turns == num_searches + 1), or within a lone turn that searched.
        is_last = (i == len(turns) - 1)
        if explicit[i]:
            searches = explicit[i]
        elif search_budget > 0 and (not is_last or len(turns) == 1):
            searches = [rec.get("question", "query")]
        else:
            searches = []
        search_budget -= len(searches)
        # normalize to a ready-to-inject block (DR's information_injected is already
        # <information>..</information>; SR1's INFO_RE captures the inner text).
        info = f"<information>{infos[i]}</information>" if i < len(infos) else ""
        plan.append((min(toks, gen_cap), searches, info))
    if not plan:
        plan = [(64, [], "")]
    return plan
