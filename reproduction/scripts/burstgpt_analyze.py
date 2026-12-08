"""BurstGPT replay analysis (Track A, 8B).

Per run directory written by burstgpt_block.sh:
  - effective / raw throughput, TTFT, rebuffering: analyze_runs.analyze_run (paper §7.1.3 definitions; the Track B
    replay records start_time/send_time/ttft/itl in the same format as our bench client)
  - waiting / running / KV-usage timeline: scheduler batch log lines ("#running-req", "#queue-req", "token usage")
  - preemption accounting: decode retractions = sum of "#retracted_reqs" in the server-log segment;
    total requeues = sum over requests of the final retraction counter streamed by the server (meta total_retractions,
    which increments on both decode retraction and priority preemption, schedule_batch.reset_for_retract);
    proactive (priority) preemptions = total requeues - decode retractions
  - foreign GPU memory (gpu_foreign.log) -> clean flag
Usage: burstgpt_analyze.py RAW_DIR OUT_DIR
"""
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyze_runs import analyze_run, read_requests  # noqa: E402

LINE = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\] (Prefill|Decode) batch.*?token usage: ([\d.]+).*?#running-req: (\d+), #queue-req: (\d+)")
RETRACT = re.compile(r"#retracted_reqs: (\d+)")


def timeline(run_dir, wall_start, tz=None):
    # server-log timestamps are node-local wall time: interpret them in the node's zone (from meta "started")
    rows, retracted = [], 0
    for line in (run_dir / "server.log").read_text(errors="replace").splitlines():
        m = LINE.match(line)
        if m:
            t = datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S").replace(tzinfo=tz).timestamp() - wall_start
            rows.append((t, float(m.group(3)), int(m.group(4)), int(m.group(5))))
        r = RETRACT.search(line)
        if r:
            retracted += int(r.group(1))
    tl = pd.DataFrame(rows, columns=["t", "token_usage", "running", "waiting"])
    return tl, retracted


def foreign_max(run_dir):
    p = run_dir / "gpu_foreign.log"
    vals = [float(l.split()[1]) for l in p.read_text().splitlines() if len(l.split()) > 1] if p.exists() else []
    return max(vals) if vals else 0.0


def main(raw, out):
    raw, out = Path(raw), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    runs, reqs, tls = [], [], {}
    for d in sorted(raw.glob("burst_*")):
        if not (d / "DONE").exists():
            continue
        meta = json.loads((d / "meta.json").read_text())
        if "wall_start" not in meta:          # not a BurstGPT replay (e.g. mixed-rate bench runs in the same dir)
            continue
        m, df = analyze_run(d)
        recs = read_requests(d)
        requeues = sum((r.get("retractions") or [0])[-1] for r in recs)
        tl, dec = timeline(d, float(meta["wall_start"]), datetime.fromisoformat(meta["started"]).tzinfo)
        tl.to_csv(out / f"timeline_{d.name}.csv", index=False)
        tls[d.name] = (meta, tl)
        m.update(decode_retractions=dec, total_requeues=requeues, priority_preemptions=requeues - dec,
                 req_requeued=sum(1 for r in recs if (r.get("retractions") or [0])[-1] > 0),
                 waiting_max=tl.waiting.max() if len(tl) else np.nan,
                 waiting_mean=tl.waiting.mean() if len(tl) else np.nan,
                 running_max=tl.running.max() if len(tl) else np.nan,
                 kv_usage_max=tl.token_usage.max() if len(tl) else np.nan,
                 schedule_lag_p99_s=float(np.percentile([r.get("schedule_lag_s", 0) for r in recs], 99)),
                 foreign_mib=foreign_max(d), clean=foreign_max(d) == 0)
        runs.append(m)
        reqs.append(df)
    rm = pd.DataFrame(runs)
    rm.to_csv(out / "run_metrics.csv", index=False)
    pd.concat(reqs).to_csv(out / "request_metrics.csv", index=False)
    cols = dict(reps=("rep", "size"), clean=("clean", "sum"), eff=("eff_tput", "mean"), eff_sd=("eff_tput", "std"),
                raw=("raw_tput", "mean"), makespan_s=("duration_s", "mean"), ttft_mean=("mean_ttft_s", "mean"),
                ttft_p50=("p50_ttft_s", "mean"), ttft_p99=("p99_ttft_s", "mean"), rebuf_mean=("mean_rebuffer_s", "mean"),
                stalled=("req_with_stall_100ms", "mean"), decode_retr=("decode_retractions", "mean"),
                prio_preempt=("priority_preemptions", "mean"), waiting_max=("waiting_max", "mean"),
                kv_max=("kv_usage_max", "mean"), lag_p99=("schedule_lag_p99_s", "mean"))
    g = rm.groupby(["workload", "extra_tag", "system"]).agg(**cols).reset_index()
    for wl in g.workload.unique():
        ref = g[(g.workload == wl) & (g.system == "sglang_chunked")]
        if len(ref):
            g.loc[g.workload == wl, "eff_vs_chunked_%"] = 100 * (g.loc[g.workload == wl, "eff"] / ref.eff.iloc[0] - 1)
    g.to_csv(out / "summary.csv", index=False)
    (out / "summary.md").write_text(g.to_markdown(index=False, floatfmt=".2f") + "\n")
    print(g.to_markdown(index=False, floatfmt=".2f"))
    # one timeline figure per workload: rep 0 of every system
    for wl in rm.workload.unique():
        names = sorted(n for n, (mt, _) in tls.items() if mt["workload"] == wl and mt["rep"] == 0)
        if not names:
            continue
        fig, axes = plt.subplots(3, 1, figsize=(10, 9), sharex=True, layout="constrained")
        for n in names:
            mt, tl = tls[n]
            lab = mt["system"] + (f" [{mt['extra_tag']}]" if mt.get("extra_tag") else "")
            axes[0].plot(tl.t, tl.waiting, label=lab, lw=1)
            axes[1].plot(tl.t, tl.running, label=lab, lw=1)
            axes[2].plot(tl.t, tl.token_usage, label=lab, lw=1)
        axes[0].set_ylabel("waiting requests"); axes[1].set_ylabel("running requests"); axes[2].set_ylabel("KV usage")
        axes[2].set_xlabel("replay time (s)"); axes[0].legend(fontsize="small")
        axes[0].set_title(f"{wl}: scheduler queue (server batch log), rep 0")
        fig.savefig(out / f"timeline_{wl}.png", dpi=120)
        plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
