"""Figures for the reproduction.

  compare  : Fig.16/17-style bars (eff. thpt, raw thpt, mean TTFT, P99 TTFT) per workload x system,
             mean of repetitions with individual repetitions as dots.
  timeline : Fig.18-style token generation timelines for selected runs (cumulative tokens vs time,
             dashed line = required consumption rate starting at each request's first token).
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from analyze_runs import read_requests
import pandas as pd

SYS_ORDER = ["sglang_chunked", "sglang", "tokenflow", "hicache_only", "sglang_priority", "sglang_priority_nopreempt", "hicache_priority", "tokenflow_iv50", "tokenflow_wallclock"]
SYS_LABEL = {"sglang": "SGLang", "sglang_chunked": "SGLang (chunked)", "tokenflow": "TokenFlow",
             "tokenflow_nochunk": "TokenFlow (no chunk)", "hicache_only": "HiCache only",
             "tokenflow_fixdecay": "TokenFlow (wall-clock decay)", "tokenflow_wallclock": "TokenFlow (wall-clock decay)",
             "sglang_priority": "SGLang + priority sched.", "hicache_priority": "HiCache + priority sched.",
             "tokenflow_iv50": "TokenFlow (interval 50)", "sglang_priority_nopreempt": "SGLang + priority (no preempt)"}
SYS_COLOR = {"sglang": "#4C72B0", "sglang_chunked": "#8C8C8C", "tokenflow": "#C44E52",
             "tokenflow_nochunk": "#DD8452", "hicache_only": "#55A868", "tokenflow_fixdecay": "#8172B3",
             "tokenflow_wallclock": "#8172B3", "sglang_priority": "#937860", "hicache_priority": "#DA8BC3",
             "tokenflow_iv50": "#8C1A1A", "sglang_priority_nopreempt": "#CCB974"}
METRICS = [("eff_tput", "Effective thpt (tok/s)"), ("raw_tput", "Raw thpt (tok/s)"),
           ("mean_ttft_s", "Mean TTFT (s)"), ("p99_ttft_s", "P99 TTFT (s)")]


def compare(df, workloads, out, title):
    systems = [s for s in SYS_ORDER + sorted(set(df.system) - set(SYS_ORDER)) if s in set(df.system)]
    fig, axes = plt.subplots(len(workloads), 4, figsize=(max(13, 1.9 * len(systems) + 4), 2.9 * len(workloads)), squeeze=False)
    for i, wl in enumerate(workloads):
        d = df[df.workload == wl]
        for j, (m, lab) in enumerate(METRICS):
            ax = axes[i][j]
            for k, s in enumerate(systems):
                v = d[d.system == s][m].dropna().to_numpy()
                if len(v) == 0:
                    continue
                ax.bar(k, v.mean(), color=SYS_COLOR.get(s, "#999"), width=0.7,
                       yerr=v.std(ddof=1) if len(v) > 1 else None, capsize=3)
                ax.scatter(np.full(len(v), k), v, s=8, color="k", zorder=3)
            ax.set_xticks(range(len(systems)))
            ax.set_xticklabels([SYS_LABEL.get(s, s) for s in systems], rotation=40, ha="right", fontsize=6.5)
            if i == 0:
                ax.set_title(lab, fontsize=9)
            if j == 0:
                ax.set_ylabel(wl, fontsize=9)
            ax.grid(axis="y", alpha=0.3)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def load_token_times(run_dir):
    reqs = read_requests(run_dir)
    t0 = min(r["start_time"] - (r.get("send_time") or 0) for r in reqs)
    out = []
    for r in reqs:
        if not r.get("success") or not r.get("ttft"):
            continue
        g = np.concatenate([[r["start_time"] + r["ttft"]],
                            r["start_time"] + r["ttft"] + np.cumsum(r.get("itl") or [])]) - t0
        out.append((r["start_time"] - t0, g))
    return out


def timeline(run_dirs, labels, out, rate, max_req=None):
    fig, axes = plt.subplots(1, len(run_dirs), figsize=(6 * len(run_dirs), 4), squeeze=False, sharey=True)
    for ax, rd, lab in zip(axes[0], run_dirs, labels):
        data = load_token_times(rd)
        if max_req:
            data = data[:max_req]
        cmap = plt.get_cmap("viridis")
        for i, (arr, g) in enumerate(data):
            c = cmap(i / max(len(data) - 1, 1))
            ax.plot(g, np.arange(1, len(g) + 1), color=c, lw=0.8)
            ax.plot([g[0], g[0] + len(g) / rate], [0, len(g)], color="k", lw=0.4, ls="--", alpha=0.35)
        ttft = np.mean([g[0] - a for a, g in data])
        ax.set_title(f"{lab}\nmean TTFT {ttft:.1f}s, {len(data)} req", fontsize=9)
        ax.set_xlabel("time since burst (s)")
        ax.grid(alpha=0.3)
    axes[0][0].set_ylabel("generated tokens")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare")
    c.add_argument("--metrics-csv", required=True)
    c.add_argument("--workloads", nargs="+", required=True)
    c.add_argument("--out", required=True)
    c.add_argument("--title", default="")
    c.add_argument("--filter", default=None, help="pandas query on run_metrics")
    t = sub.add_parser("timeline")
    t.add_argument("--runs", nargs="+", required=True)
    t.add_argument("--labels", nargs="+", required=True)
    t.add_argument("--out", required=True)
    t.add_argument("--rate", type=float, default=20)
    t.add_argument("--max-req", type=int, default=None)
    a = ap.parse_args()
    if a.cmd == "compare":
        df = pd.read_csv(a.metrics_csv)
        if a.filter:
            df = df.query(a.filter)
        compare(df, a.workloads, a.out, a.title)
    else:
        timeline(a.runs, a.labels, a.out, a.rate, a.max_req)


if __name__ == "__main__":
    main()
