"""Round-3 summary table over one or more raw result directories (finished runs only).

Per run: analyze_runs.analyze_run (effective / raw throughput, TTFT, rebuffering, stalls; §7.1.3 definitions).
Per (workload, system label): mean and standard deviation over reps, number of reps, and the relative change of
effective throughput and mean TTFT against a reference label of the same workload (default sglang_chunked).
The system label is "<system>" or "<system>:<tag>" (run directory <workload>__<system>__r<rep>[__<tag>]).
Usage: python r3_table.py OUT_DIR NAME RAW_DIR [RAW_DIR ...] [--ref sglang_chunked] [--exclude REGEX] [--by-rate]
Runs whose server crashed (no successful request) are reported on stderr and left out.
"""
import argparse
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_runs import analyze_run  # noqa: E402

METRICS = ["eff_tput", "raw_tput", "mean_ttft_s", "p99_ttft_s", "total_rebuffer_s", "mean_rebuffer_s",
           "req_with_stall_100ms", "frac_req_below_rate", "duration_s"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("name")
    ap.add_argument("raw", nargs="+")
    ap.add_argument("--ref", default="sglang_chunked")
    ap.add_argument("--exclude", default=None, help="regex on run directory names to leave out")
    ap.add_argument("--by-rate", action="store_true",
                    help="mixed-rate runs: also one row per consumption-rate class, label <system>@<rate>")
    a = ap.parse_args()
    rows = []
    for raw in a.raw:
        for d in sorted(Path(raw).glob("*__*__r*")):
            if not (d / "DONE").exists() or (a.exclude and re.search(a.exclude, d.name)):
                continue
            parts = d.name.split("__")
            wl, system, rep = parts[0], parts[1], int(parts[2][1:])
            tag = parts[3] if len(parts) > 3 else ""
            reqs = None
            try:
                r, reqs = analyze_run(d)
            except (KeyError, ValueError) as e:  # e.g. a server crash: no successful request
                print(f"skip {d.name}: no analysable requests ({type(e).__name__} {e})", file=sys.stderr)
                continue
            if a.by_rate and reqs is not None and "output_speed" in reqs and reqs.output_speed.nunique() > 1:
                dur = r["duration_s"]
                for rate, q in reqs[reqs.success & reqs.ttft_s.notna()].groupby("output_speed"):
                    rows.append(dict(source=Path(raw).name, run=d.name, workload=wl,
                                     system=system + (f":{tag}" if tag else "") + f"@{rate:g}", rep=rep,
                                     host=r.get("gpu_host"), eff_tput=q.eff_tokens.sum() / dur,
                                     raw_tput=q.output_len.sum() / dur, mean_ttft_s=q.ttft_s.mean(),
                                     p99_ttft_s=q.ttft_s.quantile(0.99), total_rebuffer_s=q.rebuffer_s.sum(),
                                     mean_rebuffer_s=q.rebuffer_s.mean(),
                                     req_with_stall_100ms=int((q.stall_events_100ms > 0).sum()),
                                     frac_req_below_rate=float((q.gen_rate_tps < q.output_speed).mean()),
                                     duration_s=dur))
            rows.append(dict(source=Path(raw).name, run=d.name, workload=wl, system=system + (f":{tag}" if tag else ""),
                             rep=rep, host=r.get("gpu_host"), **{m: r.get(m) for m in METRICS}))
    runs = pd.DataFrame(rows)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs.to_csv(out / f"{a.name}_runs.csv", index=False)
    g = runs.groupby(["workload", "system"])
    summ = g[METRICS].mean()
    sd = g[METRICS].std().add_suffix("_sd")
    summ = summ.join(sd).join(g.size().rename("reps")).join(g.host.agg(lambda h: ",".join(sorted(set(map(str, h))))))
    summ = summ.reset_index()
    for wl, gw in summ.groupby("workload"):
        ref = gw[gw.system == a.ref]
        if len(ref):
            e0, t0 = float(ref.eff_tput.iloc[0]), float(ref.mean_ttft_s.iloc[0])
            summ.loc[gw.index, "eff_vs_ref_%"] = (gw.eff_tput / e0 - 1) * 100
            summ.loc[gw.index, "ttft_vs_ref_%"] = (gw.mean_ttft_s / t0 - 1) * 100
    summ.to_csv(out / f"{a.name}_summary.csv", index=False)
    cols = ["workload", "system", "reps", "eff_tput", "eff_tput_sd", "eff_vs_ref_%", "mean_ttft_s", "ttft_vs_ref_%",
            "p99_ttft_s", "total_rebuffer_s", "req_with_stall_100ms", "duration_s", "host"]
    cols = [c for c in cols if c in summ.columns]
    with open(out / f"{a.name}_summary.md", "w") as f:
        f.write(summ[cols].to_markdown(index=False, floatfmt=".3g"))
    print(summ[cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
