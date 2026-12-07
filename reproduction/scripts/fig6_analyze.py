"""Analyse Fig. 6-style mechanism runs (fig6_mechanism.sh).

For every run directory <cap>__<label>/ and every repetition:
  * client side (ground truth of the paper's notion of buffer): per request TTFT, a playback simulation at the
    request's output speed (starts at the first token, stalls when the client buffer is empty) -> rebuffering time,
    number of stalls, client buffer occupancy over time;
  * server side (trace.jsonl.<pid>): priority preemptions (preempt), decode-OOM retractions (retract), count-limit
    admission checks (batch_full, incl. whether preemption succeeded), memory-blocked admissions (admit_stop
    NO_TOKEN), KV migration (d2h_write / h2d_load / gpu_evict_*), policy invocations, and the scheduler's own buffer
    bookkeeping (buffer) compared with the client buffer at the same instant;
  * for each preemption/retraction victim: client buffer (s) at that moment, pause length, and whether the victim
    resumed before its client buffer ran out.
Outputs: fig6_runs.csv (per rep), fig6_summary.csv / .md (per cap x system), fig6_victims.csv, figures.
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd


def load_trace(d):
    ev = []
    for p in glob.glob(os.path.join(d, "trace.jsonl.*")):
        with open(p) as f:
            for line in f:
                try:
                    ev.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    ev.sort(key=lambda e: e["t"])
    return ev


def playback(chunks, t_first, speed, horizon=None):
    """Simulate a client that plays tokens at `speed` from the first token on.
    Returns (stall_total_s, n_stalls, fn(t)->buffer_tokens)."""
    base = t_first  # work in relative time: absolute perf_counter values (~1e6 s) lose precision
    times = np.array([c[0] for c in chunks]) - base
    counts = np.array([c[1] for c in chunks], dtype=float)
    played, t, stall, n_stall = 0.0, 0.0, 0.0, 0
    stalls = []  # (start, end) in absolute time
    seg = []  # (t_start, played_at_start, playing?) segments for buffer reconstruction
    i = 0
    total = counts[-1]
    while played < total - 1e-9:
        # tokens available now
        while i + 1 < len(times) and times[i + 1] <= t + 1e-12:
            i += 1
        avail = counts[i] if times[i] <= t + 1e-12 else 0.0
        if played < avail - 1e-9:
            # play until we catch up with avail or the next chunk arrives
            t_next = times[i + 1] if i + 1 < len(times) else np.inf
            t_catch = t + (avail - played) / speed
            t_end = min(t_next, t_catch)
            seg.append((t, played, True))
            played = avail if t_end == t_catch else played + (t_end - t) * speed
            t = t_end
        else:
            t_next = times[i + 1] if i + 1 < len(times) else None
            if t_next is None:
                break
            if t_next - t > 0.02:  # ignore sub-20 ms jitter
                stall += t_next - t
                n_stall += 1
                stalls.append((t + base, t_next + base))
            seg.append((t, played, False))
            t = t_next
    seg.append((t, played, False))

    seg_t = np.array([s_[0] for s_ in seg])

    def played_at(tq):
        tq = tq - base
        k = np.searchsorted(seg_t, tq, side="right") - 1
        if k < 0:
            return 0.0
        t0, p0, playing = seg[k]
        return min(p0 + (tq - t0) * speed, total) if playing else p0

    def gen_at(tq):
        k = np.searchsorted(times, tq - base, side="right") - 1
        return counts[k] if k >= 0 else 0.0

    buf_fn = lambda tq: gen_at(tq) - played_at(tq)  # noqa: E731
    buf_fn.stalls = stalls
    return stall, n_stall, buf_fn


def analyse_rep(d, rep, ev_all):
    recs = [json.loads(l) for l in open(os.path.join(d, f"requests_r{rep}.jsonl"))]
    meta = json.load(open(os.path.join(d, f"requests_r{rep}.meta.json")))
    t0 = meta["t0"]
    t_end = max(r["chunks"][-1][0] for r in recs if r["chunks"]) + 1.0
    ev = [e for e in ev_all if t0 - 0.5 <= e["t"] <= t_end]
    rows, bufs = [], {}
    for r in recs:
        if not r["chunks"]:
            rows.append(dict(rid=r["rid"], phase=r["phase"], success=False))
            continue
        t_first = r["chunks"][0][0]
        stall, n_stall, buf = playback(r["chunks"], t_first, r["output_speed"])
        bufs[r["rid"]] = (buf, t_first, r)
        gaps = np.diff([c[0] for c in r["chunks"]])
        rows.append(dict(rid=r["rid"], phase=r["phase"], success=r["success"], ttft=t_first - r["start_time"],
                         arrival=r["start_time"] - t0, finish=r["chunks"][-1][0] - t0,
                         stall_s=stall, n_stall=n_stall, max_gap_s=float(gaps.max()) if len(gaps) else 0.0,
                         retractions=max(r["retractions"] or [0]),
                         cached_tokens_max=max(r["cached_tokens"] or [0])))
    req = pd.DataFrame(rows)

    # server events
    cnt = defaultdict(float)
    victims = []
    buf_err = []
    for e in ev:
        k = e["ev"]
        cnt[k] += 1
        if k in ("d2h_write", "h2d_load", "gpu_evict_backuped", "gpu_evict_dropped"):
            cnt[k + "_tokens"] += e.get("tokens", 0)
        if k == "batch_full" and e.get("preempted"):
            cnt["batch_full_preempted"] += 1
        if k == "admit_stop":
            cnt["admit_stop_" + e.get("reason", "?")] += 1
        if k in ("preempt", "retract"):
            for v in e["victims"]:
                rid = v[0]
                if rid not in bufs:
                    continue
                buf, t_first, r = bufs[rid]
                times = np.array([c[0] for c in r["chunks"]])
                after = times[times > e["t"]]
                before = times[times <= e["t"]]
                # longest token gap starting around the event (tokens generated just before the event can
                # arrive ~30 ms after it, so the first post-event gap is not necessarily the pause)
                win = times[(times >= e["t"] - 0.2) & (times <= e["t"] + 120)]
                if len(win) > 1:
                    j = int(np.argmax(np.diff(win)))
                    pause, gap_end = float(win[j + 1] - win[j]), float(win[j + 1])
                else:
                    pause, gap_end = np.nan, e["t"]
                b_tok = float(buf(e["t"])) if e["t"] >= t_first else 0.0
                # rebuffered = the client playback stalls between the event and the resumption
                dry = any(s1 > e["t"] and s0 < gap_end for s0, s1 in buf.stalls)
                victims.append(dict(kind=k, rid=rid, t=e["t"] - t0, by=e.get("by"),
                                    by_priority=e.get("by_priority"), victim_priority=v[1], output_tokens=v[2],
                                    client_buffer_tokens=b_tok, client_buffer_s=b_tok / r["output_speed"],
                                    pause_s=pause, rebuffered=bool(dry)))
        if k == "buffer":
            for rid, sb in e["buffer"].items():
                if rid in bufs and e["t"] >= bufs[rid][1]:
                    buf_err.append((sb, float(bufs[rid][0](e["t"]))))
    late = req[req.phase == req.phase.max()]
    early = req[req.phase == req.phase.min()]
    out = dict(rep=rep, fingerprint=meta["fingerprint"][:16], ok=int(req.success.sum()), n=len(req),
               early_ttft_mean=early.ttft.mean(), late_ttft_mean=late.ttft.mean(), late_ttft_max=late.ttft.max(),
               early_stall_s=early.stall_s.sum(), late_stall_s=late.stall_s.sum(),
               n_req_stalled=int((req.stall_s > 0.5).sum()), makespan_s=req.finish.max(),
               client_retractions=int(req.retractions.sum()),
               preempt=cnt["preempt"], retract=cnt["retract"], batch_full_checks=cnt["batch_full"],
               batch_full_preempted=cnt["batch_full_preempted"], admit_no_token=cnt["admit_stop_NO_TOKEN"],
               admit_other=cnt["admit_stop_OTHER"], policy_runs=cnt["policy"],
               d2h_tokens=cnt["d2h_write_tokens"], h2d_tokens=cnt["h2d_load_tokens"],
               gpu_evict_backuped_tokens=cnt["gpu_evict_backuped_tokens"],
               victims_resumed_in_time=sum(not v["rebuffered"] for v in victims), n_victims=len(victims))
    if buf_err:
        sb, cb = np.array(buf_err).T
        out.update(server_buffer_median=float(np.median(sb)), client_buffer_median=float(np.median(cb)),
                   server_minus_client_median=float(np.median(sb - cb)))
    return out, req, victims, bufs, ev, t0


def timeline_fig(panels, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(panels)
    fig, axes = plt.subplots(2, n, figsize=(3.4 * n, 6.2), sharex=True, squeeze=False)
    for j, (name, (out, req, victims, bufs, ev, t0)) in enumerate(panels):
        ax, axb = axes[0][j], axes[1][j]
        for rid, (buf, t_first, r) in bufs.items():
            c = "tab:blue" if r["phase"] == 0 else "tab:orange"
            ts = np.array([x[0] for x in r["chunks"]]) - t0
            ns = np.array([x[1] for x in r["chunks"]])
            ax.plot(ts, ns, color=c, lw=0.8, alpha=0.8)
            grid = np.linspace(t_first, r["chunks"][-1][0], 200)
            axb.plot(grid - t0, [buf(g) / r["output_speed"] for g in grid], color=c, lw=0.7, alpha=0.7)
        for v in victims:
            ax.axvline(v["t"], color="red" if v["kind"] == "preempt" else "gray", lw=0.5, alpha=0.5)
        ax.set_title(f"{name}\npreempt={int(out['preempt'])} retract={int(out['retract'])}", fontsize=8)
        axb.set_xlabel("time since start (s)")
        if j == 0:
            ax.set_ylabel("tokens generated")
            axb.set_ylabel("client buffer (s)")
    fig.suptitle(title + "  (blue: early requests, orange: late requests; red line: priority preemption, "
                 "gray: OOM retraction)", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--order", default="sglang,priority,tf,tf_iv50,tf_wall,tf_sync,tf_trackb")
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)
    rows, vic_rows, panels = [], [], defaultdict(list)
    for d in sorted(glob.glob(os.path.join(a.in_dir, "*__*"))):
        if not os.path.isfile(os.path.join(d, "DONE")):
            continue
        cap, label = os.path.basename(d).split("__", 1)
        ev_all = load_trace(d)
        for p in sorted(glob.glob(os.path.join(d, "requests_r*.jsonl"))):
            rep = int(p.rsplit("_r", 1)[1].split(".")[0])
            try:
                out, req, victims, bufs, ev, t0 = analyse_rep(d, rep, ev_all)
            except ValueError as e:          # rep without any streamed token (server died): reported, not analysed
                print(f"skip {cap}__{label} r{rep}: {e}")
                rows.append(dict(cap=cap, system=label, rep=rep, failed_rep=True))
                continue
            rows.append(dict(cap=cap, system=label, **out))
            vic_rows += [dict(cap=cap, system=label, rep=rep, **v) for v in victims]
            req.assign(cap=cap, system=label, rep=rep).to_csv(
                os.path.join(a.out_dir, f"req_{cap}__{label}_r{rep}.csv"), index=False)
            if rep == 0:
                panels[cap].append((label, (out, req, victims, bufs, ev, t0)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out_dir, "fig6_runs.csv"), index=False)
    pd.DataFrame(vic_rows).to_csv(os.path.join(a.out_dir, "fig6_victims.csv"), index=False)
    order = {s: i for i, s in enumerate(a.order.split(","))}
    num = [c for c in df.columns if c not in ("cap", "system", "rep", "fingerprint")]
    g = df.groupby(["cap", "system"])[num].mean().reset_index()
    g["reps"] = df.groupby(["cap", "system"]).size().values
    g["fingerprints"] = df.groupby(["cap", "system"]).fingerprint.nunique().values
    g = g.sort_values(["cap", "system"], key=lambda s: s.map(order) if s.name == "system" else s)
    g.to_csv(os.path.join(a.out_dir, "fig6_summary.csv"), index=False)
    cols = ["cap", "system", "reps", "ok", "early_ttft_mean", "late_ttft_mean", "late_ttft_max", "early_stall_s",
            "late_stall_s", "n_req_stalled", "makespan_s", "preempt", "retract", "batch_full_checks",
            "batch_full_preempted", "admit_no_token", "policy_runs", "d2h_tokens", "h2d_tokens",
            "n_victims", "victims_resumed_in_time"]
    cols += [c for c in ("server_buffer_median", "client_buffer_median", "server_minus_client_median") if c in g]
    with open(os.path.join(a.out_dir, "fig6_summary.md"), "w") as f:
        f.write(g[cols].to_markdown(index=False, floatfmt=".2f"))
    for cap, pl in panels.items():
        pl.sort(key=lambda x: order.get(x[0], 99))
        timeline_fig(pl, os.path.join(a.out_dir, f"fig6_timeline_{cap}.png"), f"cap={cap}, rep 0")
    print(g[cols].to_string(index=False))


if __name__ == "__main__":
    main()
