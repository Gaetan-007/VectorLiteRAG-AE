#!/usr/bin/env python3
# Emit DR replay results in the fixed column set, space-separated (aligned).
# Columns: rps  throughput(task/s)  steady_throughput(task/s)  latency(s)  cache_hit(%)  P99  P90  P50
# latency = mean e2e (s); P99/P90/P50 = e2e latency percentiles (s).
# steady_throughput = completion rate over the middle 10th-90th pct window (drops ramp/drain).
import json, glob, os, sys, re
import numpy as np

SEED = 2025

def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]

def kv_from_log(path):
    """map rps(str, %g) -> kv_hit% parsed from the replay log's per-level summary lines."""
    out = {}
    if not os.path.exists(path):
        return out
    for m in re.finditer(r"rps=(-?[\d.]+): .*?kv_hit=([\d.]+)", open(path).read()):
        out[f"{float(m.group(1)):g}"] = float(m.group(2)) * 100
    return out

def completions(recs, rps):
    recs = sorted(recs, key=lambda r: r.get("ridx", 0))
    e2e = np.array([r["e2e_ms"] for r in recs]) / 1000.0
    n = len(e2e)
    if rps and rps > 0:
        rng = np.random.default_rng(SEED)
        arr = np.cumsum(rng.exponential(1.0 / rps, size=n))
    else:
        arr = np.zeros(n)
    return arr + e2e, e2e

def steady_tput(comp):
    c = np.sort(comp); n = len(c)
    if n < 5:
        return n / (c[-1] - 0.0) if c[-1] > 0 else 0.0
    lo, hi = c[int(0.1 * n)], c[int(0.9 * n)]
    w = hi - lo
    if w <= 0:
        return 0.0
    return int(((c >= lo) & (c <= hi)).sum()) / w

def row(label, recs, rps, wall=None):
    comp, e2e = completions(recs, rps)
    n = len(e2e)
    wall = wall if wall else float(comp.max())
    tput = n / wall
    st = steady_tput(comp)
    lat = float(e2e.mean())
    kv = np.mean([r.get("kv_hit", np.nan) for r in recs]) if any("kv_hit" in r for r in recs) else float("nan")
    p99, p90, p50 = (float(np.percentile(e2e, p)) for p in (99, 90, 50))
    return (label, tput, st, lat, kv, p99, p90, p50)

def main():
    rows = []
    kvlog = kv_from_log("/tmp/dr_70b_sweep.log")
    # burst: has per-request records + kv in summary (records lack kv_hit -> pull from summary)
    b_rec = "runs/dr_vlite_disp_70b/records_rps-1.0.jsonl"
    b_sum = "runs/dr_vlite_disp_70b/summary.json"
    if os.path.exists(b_rec):
        recs = load(b_rec)
        s = json.load(open(b_sum))["summaries"][0] if os.path.exists(b_sum) else {}
        r = list(row("-1", recs, -1.0, wall=s.get("wall_s")))
        r[4] = s.get("kv_cache_hit_rate", float("nan")) * 100 if s else float("nan")
        rows.append(r)
    for f in sorted(glob.glob("runs/dr_vlite_disp_70b_sweep/records_rps*.jsonl")):
        rps = float(f.split("records_rps")[1].replace(".jsonl", ""))
        recs = load(f)
        r = list(row(f"{rps:g}", recs, rps))
        r[4] = kvlog.get(f"{rps:g}", float("nan"))   # cache-hit from log (records lack it)
        rows.append(r)

    hdr = ["rps", "throughput(task/s)", "steady_throughput(task/s)", "latency(s)", "cache_hit(%)", "P99", "P90", "P50"]
    print(" ".join(hdr))
    for lab, tput, st, lat, kv, p99, p90, p50 in rows:
        kvs = "-" if (isinstance(kv, float) and np.isnan(kv)) else f"{kv:.1f}"
        print(f"{lab} {tput:.5f} {st:.5f} {lat:.1f} {kvs} {p99:.1f} {p90:.1f} {p50:.1f}")

if __name__ == "__main__":
    main()
