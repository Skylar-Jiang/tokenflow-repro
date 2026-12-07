"""Fixed TokenFlow acceptance checks on the Fig. 6 harness (complements fig6_analyze.py).

For every <cap>__<label> directory of a fig6 run (fig6_mechanism.sh):
  * fix trace (server/tf_fix_trace.jsonl): preempt events (path, victims with server buffer and KV length) and resume
    events (prefix matched at re-admission, host-cache hit, pause) -> KV reuse ratio = prefix / KV length at preemption;
    last counters (mem retry outcome, victims re-queued without admission, denials by reason);
  * client (requests_r*.jsonl): success, final cached_tokens of every victim, retractions;
  * output consistency (greedy decoding, when the client stored output_ids): first divergent position of every request
    against a reference label (default: sglang, no preemption), split into victims and non-victims. Divergence that
    starts right at a victim's resume point indicates corrupted KV; divergence in non-victims too is batch-composition
    numerics (bf16 greedy decoding is not batch-invariant).
Usage: python fig6_fix_check.py IN_DIR OUT_DIR [--ref sglang]
"""
import argparse
import glob
import gzip
import json
import os
from collections import defaultdict

import pandas as pd


def jl(path):
    op = gzip.open if path.endswith(".gz") else open
    with op(path, "rt") as f:
        return [json.loads(l) for l in f if l.strip()]


def fix_trace(d):
    ps = glob.glob(os.path.join(d, "server", "tf_fix_trace.jsonl*"))
    return jl(ps[0]) if ps else []


def first_div(a, b):
    if a is None or b is None:
        return None
    n = min(len(a), len(b))
    for i in range(n):
        if a[i] != b[i]:
            return i
    return n if len(a) != len(b) else -1          # -1 = identical


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("in_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--ref", default="sglang")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    dirs = sorted(d for d in glob.glob(os.path.join(a.in_dir, "*__*")) if os.path.isfile(os.path.join(d, "DONE")))
    reqs = {}                                     # (cap, label, rep) -> {rid: rec}
    for d in dirs:
        cap, label = os.path.basename(d).split("__", 1)
        for p in glob.glob(os.path.join(d, "requests_r*.jsonl")):
            rep = int(p.rsplit("_r", 1)[1].split(".")[0])
            reqs[(cap, label, rep)] = {r["rid"]: r for r in jl(p)}
    rows, vrows, crow = [], [], []
    for d in dirs:
        cap, label = os.path.basename(d).split("__", 1)
        ev = fix_trace(d)
        if not ev:
            continue
        pre = [e for e in ev if e["ev"] == "preempt"]
        res = [e for e in ev if e["ev"] == "resume"]
        cnt = [e for e in ev if e["ev"] in ("counters", "final")]
        last_kv = {}
        for e in pre:
            for v in e["victims"]:
                last_kv[v["rid"]] = v["kv"]
                vrows.append(dict(cap=cap, system=label, t=e["t"], by=e["by"], mem=e["mem"], rid=v["rid"],
                                  server_buffer_s=v["buffer_s"], kv=v["kv"], n_preempt=v["n"]))
        reuse = []
        for e in res:
            kv = last_kv.get(e["rid"])
            reuse.append(dict(cap=cap, system=label, rid=e["rid"], paused_s=e["paused_s"],
                              buffer_at_resume_s=e["buffer_s"], prefix=e["prefix"], host_hit=e.get("host_hit", 0),
                              kv_at_preempt=kv, reuse_ratio=(e["prefix"] / kv) if kv else None))
        rdf = pd.DataFrame(reuse)
        c = (cnt[-1] if cnt else {})
        rows.append(dict(cap=cap, system=label, preempt_events=len(pre),
                         preempt_mem=sum(e["mem"] for e in pre), victims=sum(len(e["victims"]) for e in pre),
                         resumes=len(res),
                         reuse_ratio_median=rdf.reuse_ratio.median() if len(rdf) else None,
                         reuse_ratio_min=rdf.reuse_ratio.min() if len(rdf) else None,
                         host_hit_tokens=int(rdf.host_hit.sum()) if len(rdf) else 0,
                         victim_buffer_at_resume_min_s=rdf.buffer_at_resume_s.min() if len(rdf) else None,
                         **{"c_" + k: v for k, v in c.items() if k not in ("ev", "t", "mu", "cfg")}))
        pd.DataFrame(reuse).to_csv(os.path.join(a.out_dir, f"resume_{cap}__{label}.csv"), index=False)
    # output consistency against the reference label, rep by rep
    victims_by = defaultdict(set)
    for v in vrows:
        victims_by[(v["cap"], v["system"])].add(v["rid"])
    for (cap, label, rep), rr in sorted(reqs.items()):
        ref = reqs.get((cap, a.ref, rep)) or reqs.get((cap, a.ref, 0))
        if label == a.ref or not ref:
            continue
        for rid, r in rr.items():
            fd = first_div(r.get("output_ids"), ref.get(rid, {}).get("output_ids"))
            if fd is None:
                continue
            crow.append(dict(cap=cap, system=label, rep=rep, rid=rid, victim=rid in victims_by[(cap, label)],
                             identical=fd == -1, first_div=fd, n=len(r.get("output_ids") or [])))
    s = pd.DataFrame(rows)
    s.to_csv(os.path.join(a.out_dir, "fix_summary.csv"), index=False)
    pd.DataFrame(vrows).to_csv(os.path.join(a.out_dir, "fix_victims.csv"), index=False)
    if crow:
        cdf = pd.DataFrame(crow)
        cdf.to_csv(os.path.join(a.out_dir, "consistency.csv"), index=False)
        cs = cdf.groupby(["cap", "system", "victim"]).agg(n=("rid", "size"), identical=("identical", "mean"),
                                                          first_div_median=("first_div", "median")).reset_index()
        cs.to_csv(os.path.join(a.out_dir, "consistency_summary.csv"), index=False)
        print(cs.to_string(index=False))
    if len(s):
        print(s.to_string(index=False))


if __name__ == "__main__":
    main()
