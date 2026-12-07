"""§7.6 scheduling overhead from the overhead timers (tokenflow_fix.Overhead, SGLANG_TF_OVERHEAD_FILE).

Input: results/r3_overhead (MODE=overhead): persistent servers in _servers/<system>_<tag>_<time>/ with overhead.jsonl
(cumulative accumulators dumped every 30 s and at exit) and run directories <workload>__<system>__r0__{oh,plain}.
Output:
  * per system: calls, mean and max time of each instrumented component over the whole server lifetime (last dump),
    with scheduler.get_next_batch split into iterations that produced a batch (:value) and idle polls (:none);
  * the policy share = what TokenFlow adds on top of SGLang per scheduling decision
    (paper_v1 policy + tracker + priority calc for official TokenFlow; fix.refresh + fix.preempt for the fix);
  * instrumentation cost: end-to-end metrics of the same workload with timers (oh) and without (plain), plus the
    measured wrapper cost per call (CPU microbenchmark, passed with --wrapper-us).
Usage: python overhead_analyze.py RAW_DIR OUT_DIR [--wrapper-us 0.35]
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_runs import analyze_run  # noqa: E402

POLICY = {"tokenflow": ["scheduler.paper_v1_policy", "tracker.on_tokens", "tracker.decay", "manager.calc_priority"],
          "tf_fix": ["fix.refresh", "fix.preempt", "manager.calc_priority"],
          "sglang_chunked": ["manager.calc_priority"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("out")
    ap.add_argument("--wrapper-us", type=float, default=0.35)
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for f in sorted((raw / "_servers").glob("*_oh_*/overhead.jsonl")):
        system = f.parent.name.split("_oh_")[0]
        recs = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
        last = {}
        for r in recs:                     # last dump per scheduler process
            last[r.get("pid")] = r
        for pid, r in last.items():
            for comp, v in r["components"].items():
                rows.append(dict(system=system, pid=pid, uptime_s=r["uptime_s"], component=comp, calls=v["calls"],
                                 total_s=v["total_s"], mean_us=v["mean_us"], max_ms=v["max_ms"]))
    comp = pd.DataFrame(rows)
    comp.to_csv(out / "overhead_components.csv", index=False)
    # per scheduling decision: policy components per busy get_next_batch call
    summ = []
    for s, g in comp.groupby("system"):
        gv = g.set_index("component")
        busy = gv.loc["scheduler.get_next_batch:value"] if "scheduler.get_next_batch:value" in gv.index else None
        pol = [c for c in POLICY.get(s, []) if c in gv.index]
        pol_total = gv.loc[pol, "total_s"].sum() if pol else 0.0
        n_busy = int(busy["calls"]) if busy is not None else 0
        summ.append(dict(system=s, busy_iterations=n_busy,
                         get_next_batch_busy_mean_us=float(busy["mean_us"]) if busy is not None else None,
                         prefill_admission_mean_us=float(gv.loc["scheduler.get_new_batch_prefill:value", "mean_us"])
                         if "scheduler.get_new_batch_prefill:value" in gv.index else None,
                         policy_components=",".join(pol), policy_total_s=pol_total,
                         policy_per_busy_iteration_us=pol_total / n_busy * 1e6 if n_busy else None,
                         run_batch_mean_ms=float(gv.loc["executor.run_batch", "mean_us"]) / 1e3
                         if "executor.run_batch" in gv.index else None,
                         wrapped_calls=int(g.calls.sum()),
                         wrapper_cost_s_est=g.calls.sum() * a.wrapper_us * 1e-6))
    summ = pd.DataFrame(summ)
    summ.to_csv(out / "overhead_summary.csv", index=False)
    # end-to-end oh vs plain
    e2e = []
    for d in sorted(raw.glob("*__*__r*__*")):
        if not (d / "DONE").exists():
            continue
        r, _ = analyze_run(d)
        e2e.append(dict(workload=r["workload"], system=r["system"], tag=r.get("extra_tag"), eff_tput=r["eff_tput"],
                        raw_tput=r["raw_tput"], mean_ttft_s=r["mean_ttft_s"], p99_ttft_s=r["p99_ttft_s"],
                        duration_s=r["duration_s"]))
    e2e = pd.DataFrame(e2e)
    if len(e2e):
        p = e2e.pivot_table(index=["workload", "system"], columns="tag", values=["eff_tput", "duration_s", "mean_ttft_s"])
        p.to_csv(out / "overhead_e2e.csv")
        print(p.round(2).to_string())
    print(summ.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
