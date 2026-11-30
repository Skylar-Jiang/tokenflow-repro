"""Summarize tracing-client runs: preemptions per request, cached-token reuse at resume,
pause intervals (gaps > threshold between chunks) and server-side HiCache / policy activity."""
import argparse
import gzip
import json
import re
from pathlib import Path

import numpy as np
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from analyze_runs import read_requests
import pandas as pd


def summarize(run_dir: Path, gap_s: float):
    recs = read_requests(run_dir)
    rows = []
    for r in recs:
        ch = r.get("chunks") or []
        retr = r.get("retractions") or [0]
        cached = r.get("cached_tokens") or [0]
        # cached tokens reported after each retraction = prefix reused at re-prefill (GPU radix or host load-back)
        resume_cached = [c for c, prev, cur in zip(cached[1:], retr[:-1], retr[1:]) if cur > prev]
        times = np.array([c[0] for c in ch])
        gaps = np.diff(times) if len(times) > 1 else np.array([])
        rows.append(dict(idx=r["idx"], n_preempt=max(retr), resume_cached_mean=np.mean(resume_cached) if resume_cached else np.nan,
                         resume_cached_max=max(resume_cached) if resume_cached else np.nan,
                         n_pauses=int((gaps > gap_s).sum()), paused_s=float(gaps[gaps > gap_s].sum()),
                         out_len=ch[-1][1] if ch else 0, target=r.get("target_output_len")))
    df = pd.DataFrame(rows)
    log = (run_dir / "server.log").read_text(errors="replace")
    pol = len(re.findall(r"\[KV Offload Policy\]", log))
    cached_prefill = [int(x) for x in re.findall(r"#cached-token: (\d+)", log)]
    cm = run_dir / "candidate_map.jsonl.gz"
    n_cm = 0
    if cm.exists():
        with gzip.open(cm, "rt") as f:
            n_cm = sum(1 for l in f if l.strip() not in ("{}", ""))
    return dict(run=run_dir.name, req=len(df), preempted_req=int((df.n_preempt > 0).sum()), preemptions=int(df.n_preempt.sum()),
                max_preempt_per_req=int(df.n_preempt.max()), resume_cached_mean=df.resume_cached_mean.mean(),
                pauses=int(df.n_pauses.sum()), paused_s=df.paused_s.sum(), policy_invocations=pol,
                nonempty_policy_snapshots=n_cm, prefill_cached_tokens_total=sum(cached_prefill),
                prefill_batches_with_cache_hit=sum(1 for c in cached_prefill if c > 0)), df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--gap-s", type=float, default=0.5)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = [summarize(Path(r), a.gap_s)[0] for r in a.runs]
    df = pd.DataFrame(res)
    pd.set_option("display.width", 250)
    print(df.round(2).to_string())
    if a.out:
        df.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
