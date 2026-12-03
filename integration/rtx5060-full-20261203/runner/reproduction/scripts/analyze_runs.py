"""Compute reproduction metrics from raw bench_serving outputs.

For every run directory (results/raw/<run_id>/) it reads
  meta.json          - run metadata written by run_experiment.sh
  requests.jsonl     - per-request outputs (bench_serving --save-request-outputs, .jsonl)
  summary.jsonl      - bench_serving --output-file (one line)
  monitor.csv        - optional GPU / host memory samples
and writes
  results/processed/run_metrics.csv       one row per run
  results/processed/request_metrics.csv   one row per request

Effective throughput follows the paper §7.1.3 exactly:
  - the client starts consuming at the first token and consumes one token every 1/r s,
    pausing (rebuffering) whenever its buffer is empty;
  - when token j of request i is generated, B_ij = number of generated-but-unconsumed tokens;
  - weight w_ij = 1 if B_ij <= 0.1*L_i; linear decay to 0 between 0.1*L_i and 0.2*L_i; 0 above;
  - effective throughput = sum_ij w_ij / benchmark duration.
Raw throughput = generated output tokens / benchmark duration.
"""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd


def read_requests(run_dir):
    """requests.jsonl (full) or requests.compact.jsonl.gz (Git copy without generated text)."""
    import gzip as _gz
    run_dir = Path(run_dir)
    p = run_dir / "requests.jsonl"
    if p.exists():
        lines = p.read_text(encoding="utf-8").splitlines()
    else:
        with _gz.open(run_dir / "requests.compact.jsonl.gz", "rt", encoding="utf-8") as f:
            lines = f.read().splitlines()
    return [json.loads(l) for l in lines if l.strip()]


def token_times(rec):
    """Absolute generation timestamps of each output token of one request."""
    if not rec.get("success") or not rec.get("ttft"):
        return np.array([])
    t0 = rec["start_time"] + rec["ttft"]
    itl = rec.get("itl") or []
    return np.concatenate([[t0], t0 + np.cumsum(itl)]) if itl else np.array([t0])


def consume_times(g, rate):
    c = np.empty_like(g)
    if len(g) == 0:
        return c
    dt = 1.0 / rate
    c[0] = g[0]
    for k in range(1, len(g)):
        c[k] = max(g[k], c[k - 1] + dt)
    return c


def token_weights(g, c, total_len, tau1=0.1, tau2=0.2):
    # buffer when token j is generated = tokens 0..j-1 not yet consumed at g[j]
    n = len(g)
    consumed_before = np.searchsorted(c, g, side="right")  # #k with c_k <= g_j (c is sorted)
    buf = np.maximum(np.arange(n) - consumed_before, 0).astype(float)
    t1, t2 = tau1 * total_len, tau2 * total_len
    w = np.where(buf <= t1, 1.0, np.where(buf >= t2, 0.0, 1.0 - (buf - t1) / max(t2 - t1, 1e-9)))
    return w, buf


def analyze_run(run_dir: Path, rate_override=None):
    meta = json.loads((run_dir / "meta.json").read_text())
    reqs = read_requests(run_dir)
    summary = {}
    sp = run_dir / "summary.jsonl"
    if sp.exists() and sp.read_text(encoding="utf-8").strip():
        summary = json.loads(sp.read_text(encoding="utf-8").strip().splitlines()[-1])
    elif (run_dir / "summary.compact.json").exists():
        summary = json.loads((run_dir / "summary.compact.json").read_text(encoding="utf-8"))
    rate = float(rate_override or meta.get("output_speed") or summary.get("output_speed") or 20)

    bench_start = min(r["start_time"] - (r.get("send_time") or 0.0) for r in reqs)
    per_req = []
    all_end = bench_start
    eff_tokens = raw_tokens = consumed_by_end = 0.0
    gen_times = []
    for i, r in enumerate(reqs):
        g = token_times(r)
        L = len(g)
        row = dict(run_id=meta["run_id"], idx=i, success=bool(r.get("success")), prompt_len=r.get("prompt_len"),
                   target_output_len=r.get("output_len") if not r.get("success") else None,
                   output_len=L, arrival_s=r["start_time"] - bench_start)
        if L == 0:
            per_req.append(row)
            continue
        r_i = float(r.get("output_speed") or rate)  # per-request consumption rate (mixed-rate runs)
        c = consume_times(g, r_i)
        w, buf = token_weights(g, c, L)
        stalls = np.maximum(g[1:] - (c[:-1] + 1.0 / r_i), 0.0) if L > 1 else np.array([])
        ttft = r["ttft"]
        itl = np.asarray(r.get("itl") or [0.0])
        row.update(output_speed=r_i, ttft_s=ttft, first_token_s=g[0] - bench_start, end_s=g[-1] - bench_start,
                   gen_rate_tps=(L - 1) / max(g[-1] - g[0], 1e-9) if L > 1 else float("nan"),
                   mean_itl_ms=1e3 * itl.mean(), p99_itl_ms=1e3 * np.percentile(itl, 99), max_itl_ms=1e3 * itl.max(),
                   eff_tokens=w.sum(), eff_ratio=w.sum() / L, max_buffer=buf.max(),
                   rebuffer_s=stalls.sum(), stall_events=int((stalls > 1e-3).sum()),
                   stall_events_100ms=int((stalls > 0.1).sum()))
        per_req.append(row)
        all_end = max(all_end, g[-1])
        eff_tokens += w.sum()
        raw_tokens += L
        gen_times.append((g, r_i))

    duration = all_end - bench_start
    for g, r_i in gen_times:
        consumed_by_end += np.sum(consume_times(g, r_i) <= all_end)
    df = pd.DataFrame(per_req)
    ok = df[df.success]
    ttft = ok["ttft_s"].to_numpy()
    out = dict(meta)
    out.update(
        rate_tps=rate,
        n_requests=len(df), n_success=int(df.success.sum()), n_failed=int((~df.success).sum()),
        total_output_tokens=int(raw_tokens),
        duration_s=duration,
        bench_duration_s=summary.get("duration"),
        raw_tput=raw_tokens / duration,
        eff_tput=eff_tokens / duration,
        eff_ratio=eff_tokens / max(raw_tokens, 1),
        consumed_tput=consumed_by_end / duration,  # repo-style "valid throughput" (tokens consumed by end / duration)
        mean_ttft_s=ttft.mean(), p50_ttft_s=np.percentile(ttft, 50), p90_ttft_s=np.percentile(ttft, 90),
        p99_ttft_s=np.percentile(ttft, 99), max_ttft_s=ttft.max(),
        mean_itl_ms=summary.get("mean_itl_ms"), p99_itl_ms=summary.get("p99_itl_ms"),
        mean_gen_rate_tps=ok["gen_rate_tps"].mean(),
        frac_req_below_rate=float((ok["gen_rate_tps"] < ok["output_speed"]).mean()),
        total_rebuffer_s=ok["rebuffer_s"].sum(), mean_rebuffer_s=ok["rebuffer_s"].mean(),
        req_with_stall_100ms=int((ok["stall_events_100ms"] > 0).sum()),
        bench_output_throughput=summary.get("output_throughput"),
        bench_mean_ttft_ms=summary.get("mean_ttft_ms"), bench_p99_ttft_ms=summary.get("p99_ttft_ms"),
    )
    mon = run_dir / "monitor.csv"
    if mon.exists():
        m = pd.read_csv(mon)
        if len(m):
            out.update(gpu_mem_peak_mib=m["gpu_mem_used_mib"].max(), gpu_util_mean=m["gpu_util"].mean(),
                       host_used_peak_mib=m["host_used_mib"].max(),
                       server_rss_peak_mib=m["server_rss_mib"].max() if "server_rss_mib" in m else None)
    return out, df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw-dir", default="reproduction/results/raw")
    ap.add_argument("--out-dir", default="reproduction/results/processed")
    ap.add_argument("--glob", default="*")
    args = ap.parse_args()
    rows, reqs = [], []
    for d in sorted(Path(args.raw_dir).glob(args.glob)):
        if not (d / "meta.json").exists() or not ((d / "requests.jsonl").exists() or (d / "requests.compact.jsonl.gz").exists()):
            continue
        try:
            r, df = analyze_run(d)
        except Exception as e:  # keep going, but report
            print(f"[warn] {d.name}: {e}")
            continue
        rows.append(r)
        reqs.append(df)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "run_metrics.csv", index=False)
    if reqs:
        pd.concat(reqs).to_csv(out / "request_metrics.csv", index=False)
    print(f"{len(rows)} runs -> {out/'run_metrics.csv'}")


if __name__ == "__main__":
    main()
