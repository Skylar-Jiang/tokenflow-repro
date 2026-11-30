"""Stage-5 mechanism plots from a traced run directory:
  requests.jsonl           (trace_client.py: chunk times, cumulative tokens, total_retractions per chunk)
  trace.jsonl.<pid>        (server repro_trace events: preempt, d2h_write, h2d_load, gpu_evict_*, policy)
All timestamps are time.perf_counter() (CLOCK_MONOTONIC) on the same host -> one common time axis.

Outputs (in --out-dir):
  timeline.png   cumulative tokens per request (Fig.18 style), preemption points marked, dashed = 20 tok/s
  gantt.png      per-request state: queued (arrival->first token), generating, paused (gap > --gap-s)
  kv_io.png      KV migration volume per second (GPU->CPU write-through, CPU->GPU load-back, evictions) + preemptions
  buffer.png     client buffer (tokens generated but not yet consumed at r tok/s) for selected requests
  trace_stats.json
"""
import argparse
import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import sys as _sys, os as _os
_sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__)))
from analyze_runs import read_requests


def load(run):
    run = Path(run)
    reqs = read_requests(run)
    ev = []
    for f in glob.glob(str(run / "trace.jsonl*")):
        ev += [json.loads(l) for l in open(f) if l.strip()]
    ev.sort(key=lambda e: e["t"])
    t0 = min(r["start_time"] - r.get("send_time", 0) for r in reqs)
    return reqs, ev, t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--rate", type=float, default=20)
    ap.add_argument("--gap-s", type=float, default=0.5)
    ap.add_argument("--label", default="")
    ap.add_argument("--max-req", type=int, default=60)
    a = ap.parse_args()
    out = Path(a.out_dir); out.mkdir(parents=True, exist_ok=True)
    reqs, ev, t0 = load(a.run)
    reqs = sorted(reqs, key=lambda r: r["idx"])[: a.max_req]

    # ---------- timeline ----------
    fig, ax = plt.subplots(figsize=(8, 5))
    cmap = plt.get_cmap("viridis")
    n_pre_pts = 0
    for i, r in enumerate(reqs):
        ch = r.get("chunks") or []
        if not ch:
            continue
        t = np.array([c[0] for c in ch]) - t0
        n = np.array([c[1] for c in ch])
        c = cmap(i / max(len(reqs) - 1, 1))
        ax.plot(t, n, color=c, lw=0.9)
        ax.plot([t[0], t[0] + n[-1] / a.rate], [0, n[-1]], color="k", lw=0.4, ls="--", alpha=0.3)
        retr = np.array(r.get("retractions") or [0] * len(ch))
        jumps = np.where(np.diff(retr) > 0)[0]
        for j in jumps:  # preemption happened between chunk j and j+1
            ax.plot(t[j], n[j], "rx", ms=5)
            n_pre_pts += 1
    ax.set_xlabel("time since first arrival (s)"); ax.set_ylabel("generated tokens")
    ax.set_title(f"{a.label} token timelines (x = preempted here; dashed = {a.rate:g} tok/s from first token)", fontsize=9)
    ax.grid(alpha=0.3); fig.tight_layout(); fig.savefig(out / "timeline.png", dpi=150); plt.close(fig)

    # ---------- gantt ----------
    fig, ax = plt.subplots(figsize=(9, max(3, 0.12 * len(reqs))))
    pauses_total = 0
    for i, r in enumerate(reqs):
        arr = r["start_time"] - t0
        ch = r.get("chunks") or []
        if not ch:
            continue
        t = np.array([c[0] for c in ch]) - t0
        ax.broken_barh([(arr, t[0] - arr)], (i - 0.4, 0.8), color="#bbbbbb")
        segs, s0 = [], t[0]
        for k in range(1, len(t)):
            if t[k] - t[k - 1] > a.gap_s:
                segs.append((s0, t[k - 1] - s0))
                ax.broken_barh([(t[k - 1], t[k] - t[k - 1])], (i - 0.4, 0.8), color="#C44E52")
                pauses_total += 1
                s0 = t[k]
        segs.append((s0, t[-1] - s0))
        ax.broken_barh(segs, (i - 0.4, 0.8), color="#4C72B0")
    ax.set_xlabel("time (s)"); ax.set_ylabel("request (arrival order)")
    ax.set_title(f"{a.label}: grey = queued before first token, blue = generating, red = paused > {a.gap_s}s", fontsize=9)
    fig.tight_layout(); fig.savefig(out / "gantt.png", dpi=150); plt.close(fig)

    # ---------- KV IO ----------
    stats = {"events": {}}
    if ev:
        T = max(e["t"] for e in ev) - t0
        bins = np.arange(0, max(T, 1) + 1, 1.0)
        fig, ax = plt.subplots(2, 1, figsize=(9, 5), sharex=True)
        for name, col in [("d2h_write", "#4C72B0"), ("h2d_load", "#C44E52"), ("gpu_evict_backuped", "#55A868"),
                          ("gpu_evict_dropped", "#8C8C8C")]:
            ts = np.array([e["t"] - t0 for e in ev if e["ev"] == name])
            w = np.array([e.get("tokens", 0) for e in ev if e["ev"] == name])
            stats["events"][name] = {"count": int(len(ts)), "tokens": int(w.sum())}
            if len(ts):
                h, _ = np.histogram(ts, bins=bins, weights=w)
                ax[0].plot(bins[:-1], h, label=f"{name} ({int(w.sum())} tok)", color=col, lw=1)
        ax[0].set_ylabel("KV tokens / s"); ax[0].legend(fontsize=7); ax[0].grid(alpha=0.3)
        pts = [e for e in ev if e["ev"] == "preempt"]
        stats["events"]["preempt"] = {"count": len(pts), "victims": int(sum(len(e["victims"]) for e in pts))}
        if pts:
            h, _ = np.histogram([e["t"] - t0 for e in pts], bins=bins, weights=[len(e["victims"]) for e in pts])
            ax[1].bar(bins[:-1], h, width=1.0, color="#DD8452")
        pol = [e for e in ev if e["ev"] == "policy"]
        stats["events"]["policy"] = {"count": len(pol), "with_requests": sum(1 for e in pol if e["running"] or e["waiting"])}
        for e in pol:
            if e["running"] or e["waiting"]:
                ax[1].axvline(e["t"] - t0, color="k", lw=0.5, alpha=0.4)
        ax[1].set_ylabel("preempted req / s"); ax[1].set_xlabel("time (s)  (vertical lines = paper_v1 policy runs)")
        ax[1].grid(alpha=0.3)
        fig.suptitle(f"{a.label}: KV cache migration and preemption", fontsize=9)
        fig.tight_layout(); fig.savefig(out / "kv_io.png", dpi=150); plt.close(fig)

    # ---------- client buffer ----------
    fig, ax = plt.subplots(figsize=(8, 4))
    sel = [r for r in reqs if r.get("chunks")][:: max(1, len(reqs) // 8)][:8]
    for r in sel:
        g = np.concatenate([[r["start_time"] + r["ttft"]], r["start_time"] + r["ttft"] + np.cumsum(r["itl"])]) - t0
        tt = np.linspace(g[0], g[-1] + len(g) / a.rate, 400)
        # consumption with stalls
        c = np.empty_like(g); c[0] = g[0]
        for k in range(1, len(g)):
            c[k] = max(g[k], c[k - 1] + 1 / a.rate)
        buf = np.searchsorted(g, tt, side="right") - np.searchsorted(c, tt, side="right")
        ax.plot(tt, buf, lw=0.9, label=f"req {r['idx']} (L={len(g)})")
    ax.set_xlabel("time (s)"); ax.set_ylabel(f"client buffer (tokens) at {a.rate:g} tok/s")
    ax.legend(fontsize=6); ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "buffer.png", dpi=150); plt.close(fig)

    stats.update(requests=len(reqs), preemption_points_client=n_pre_pts, pauses_gt_gap=pauses_total,
                 preempted_requests=sum(1 for r in reqs if max(r.get("retractions") or [0]) > 0))
    (out / "trace_stats.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
