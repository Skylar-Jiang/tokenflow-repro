"""Reduce local runs and traces without mixing performance and trace pilots."""
import argparse
from collections import Counter, defaultdict
from itertools import pairwise
import json
from pathlib import Path
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "reproduction/scripts"))
from analyze_runs import analyze_run


def events(directory, origin, duration):
    for file in sorted(Path(directory).glob("events.*")):
        with file.open() as source:
            for line in source:
                try:
                    event = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if origin <= event["t"] <= origin + duration + 1:
                    yield event


def overlap_ms(transfers):
    points = []
    for e in transfers:
        if e["gpu_end_ms"] > e["gpu_begin_ms"]:
            direction = int(e["direction"] == "h2d")
            points.extend([(e["gpu_begin_ms"], direction, 1), (e["gpu_end_ms"], direction, -1)])
    active = [0, 0]
    overlap = 0.0
    last = 0.0
    for stamp, direction, delta in sorted(points):
        if all(active):
            overlap += stamp - last
        active[direction] += delta
        last = stamp
    return overlap


def trace_metrics(trace):
    counts = Counter(e["ev"] for e in trace)
    decisions = [e for e in trace if e["ev"]=="policy" and (e["running"] or e["waiting"])]
    transfers = [e for e in trace if e["ev"]=="kv_transfer"]
    admit = defaultdict(list)
    for e in trace:
        if e["ev"] == "admit" and e["queued_at"] > 0:
            admit[e["rid"]].append(max(0.0,e["t"] - e["queued_at"]))
    intervals = [b["t"]-a["t"] for a,b in pairwise(decisions)]
    overhead = [e["decision_ms"] for e in trace if e["ev"]=="prefill_overhead"]
    return dict(policy_events=len(decisions), prefill_samples=len(overhead),
                prefill_mean_ms=float(np.mean(overhead)) if overhead else None,
                prefill_p95_ms=float(np.quantile(overhead,.95)) if overhead else None,
                policy_p50_ms=float(np.median([e["decision_ms"] for e in decisions])) if decisions else None,
                reschedule_p50_s=float(np.median(intervals)) if intervals else None,
                explicit_preemptions=counts["preempt"], ordinary_retractions=sum(
                    e["ev"]=="release" and e["reason"]=="memory_retraction" for e in trace),
                victims=sum(len(e["victims"]) for e in trace if e["ev"]=="preempt"),
                proactive_writes=sum(e["ev"]=="d2h_write" and not e["write_back"] for e in trace),
                eviction_writes=sum(e["ev"]=="d2h_write" and bool(e["write_back"]) for e in trace),
                h2d_loads=counts["h2d_load"], d2h_bytes=sum(e["bytes"] for e in transfers if e["direction"]=="d2h"),
                h2d_bytes=sum(e["bytes"] for e in transfers if e["direction"]=="h2d"),
                overlap_gpu_ms=overlap_ms(transfers), serialized_transfers=sum(e["serialized"] for e in transfers),
                longest_queue_s=max((max(w) for w in admit.values()),default=None),
                queue_samples=counts["queue"], queue_max=max((e["waiting"] for e in trace if e["ev"]=="queue"),default=None),
                blocked_by_hysteresis=counts["hysteresis_hold"])


def request_details(folder, trace):
    admissions = defaultdict(dict)
    releases = defaultdict(Counter)
    resumes = Counter()
    for event in sorted(trace, key=lambda e: e["t"]):
        kind = event["ev"]
        if kind == "admit" and event["queued_at"] > 0:
            waits = admissions[event["rid"]]
            waits.setdefault(event["queued_at"], max(0, event["t"] - event["queued_at"]))
        elif kind == "release":
            releases[event["rid"]][event["reason"]] += 1
        elif kind == "host_resume":
            resumes[event["rid"]] += event["tokens"]
    details = []
    with (folder / "requests.jsonl").open() as file:
        for line in file:
            raw = json.loads(line)
            rid = raw["rid"]
            intervals = list(admissions[rid].values())
            chunk_sizes = np.diff([0] + [n for _, n in raw["chunks"]])
            details.append(dict(rid=rid, first_admission_wait_s=intervals[0] if intervals else None,
                                total_admission_wait_s=sum(intervals) if intervals else None,
                                admission_count=len(intervals),
                                coalesced_sse_tokens=int(chunk_sizes[chunk_sizes>1].sum()),
                                priority_preemptions=releases[rid]["priority_preempt"],
                                memory_retractions=releases[rid]["memory_retraction"],
                                host_resume_tokens=resumes[rid]))
    return pd.DataFrame(details)


def stage_name(phase):
    return phase.rsplit("-repeat",1)[0]


def analyze(session):
    destination = session/"analysis"
    destination.mkdir(exist_ok=True)
    statuses, summary_rows, per_request, queue_rows = [], [], [], []
    decisions = []
    for metafile in sorted(session.glob("raw/*/*/meta.json")):
        meta = json.loads(metafile.read_text())
        statuses.append(meta)
        if not meta["valid"]:
            continue
        folder=metafile.parent
        summary=json.loads((folder/"summary.jsonl").read_text())
        if summary["completed"]!=meta["n"]:
            raise ValueError(f"Completion mismatch for {folder}")
        counts, trace = {}, []
        on_trace = any(Path(meta["server_dir"]).glob("events.*"))
        if on_trace:
            trace=list(events(meta["server_dir"],summary["origin"],summary["duration"]))
            counts=trace_metrics(trace)
            if stage_name(meta["phase"]) in ("overhead","sensitivity","ablation"):
                decisions.extend(dict(stage=stage_name(meta["phase"]),group=meta["group"],
                                      workload=meta["workload"],repeat=meta["repeat"],
                                      elapsed_s=e["t"]-summary["origin"],tick=e["tick"],
                                      decision_type=e["ev"],decision_ms=e["decision_ms"])
                                 for e in trace if e["ev"] in ("policy","prefill_overhead"))
            queue_rows.extend(dict(run=meta["run_id"],stage=stage_name(meta["phase"]),group=meta["group"],
                                   load=meta["workload"],repeat=meta["repeat"],elapsed_s=e["t"]-summary["origin"],
                                   queued=e["waiting"],running=e["running"])
                              for e in trace if e["ev"]=="queue")
        metrics, per=analyze_run(folder)
        extra = dict(stage=stage_name(meta["phase"]), group=meta["group"], workload=meta["workload"],
                     repeat=meta["repeat"], trace_enabled=on_trace)
        details=request_details(folder,trace)
        if len(details)!=len(per):
            raise ValueError(f"Request metadata mismatch for {folder}")
        per=pd.concat([per,details],axis=1).assign(**extra)
        per_request.append(per)
        summary_rows.append(dict(**metrics,stage=extra["stage"],trace_enabled=on_trace,**counts))
    (destination/"status.json").write_text(json.dumps(statuses,indent=2)+"\n")
    runs=pd.DataFrame(summary_rows)
    if runs.empty:
        return runs
    runs.to_csv(destination/"per-run.csv",index=False)
    req=pd.concat(per_request,ignore_index=True)
    req.to_csv(destination/"per-request.csv",index=False)
    replay = req[req.stage=="trace"]
    if not replay.empty:
        replay[["group","rid","arrival_s","first_admission_wait_s","total_admission_wait_s",
                "ttft_s","output_len"]].to_csv(destination/"trace-request-waits.csv",index=False)
    grouped=req[req.workload=="mixed"].groupby(["stage","group","repeat","output_speed"])
    grouped.agg(requests=("success","size"),p99_ttft_s=("ttft_s",lambda x:x.quantile(.99)),
                p99_rebuffer_s=("rebuffer_s",lambda x:x.quantile(.99)),
                mean_generation_tps=("gen_rate_tps","mean"),mean_rebuffer_s=("rebuffer_s","mean"),
                longest_first_token_s=("ttft_s","max")).to_csv(destination/"mixed-cohorts.csv")
    if queue_rows:
        pd.DataFrame(queue_rows).to_csv(destination/"queue-timeline.csv",index=False)
    if decisions:
        pd.DataFrame(decisions).to_csv(destination/"scheduler-decisions.csv",index=False)
    keys=["raw_tput","eff_tput","mean_ttft_s","p99_ttft_s","duration_s","mean_rebuffer_s",
          "longest_queue_s","d2h_bytes","h2d_bytes","overlap_gpu_ms","victims"]
    fields=[key for key in keys if key in runs]
    runs[fields]=runs[fields].apply(pd.to_numeric,errors="coerce")
    runs.groupby(["stage","workload","group"])[fields].agg(["count","mean","std"]).to_csv(destination/"aggregate.csv")
    plot(runs,req,pd.DataFrame(queue_rows),destination)
    return runs


def plot(runs, request, queue, destination):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for stage, subset in runs.groupby("stage"):
        fig, axes=plt.subplots(2,2,figsize=(12,8),layout="constrained")
        for axis, key, units in zip(axes.flat,["mean_ttft_s","p99_ttft_s","raw_tput","eff_tput"],
                                     ["Mean TTFT (s)","P99 TTFT (s)","Raw output (tokens/s)","Effective output (tokens/s)"], strict=True):
            levels=subset.groupby(["workload","group"])[key].agg(["mean","std"])
            levels["mean"].unstack().plot.bar(ax=axis,yerr=levels["std"].unstack().fillna(0),capsize=3)
            axis.set_ylabel(units)
            axis.tick_params(axis="x",rotation=18)
            if axis is not axes.flat[0]:
                axis.get_legend().remove()
        fig.suptitle(f"{stage}  |  RTX 5060 Laptop + Qwen2.5-0.5B")
        fig.savefig(destination/(stage+"-metrics.png"),dpi=150)
        plt.close(fig)
    short=request[(request.stage.isin(["bridge","bridge-retry","controlled"])) & (request.workload=="short")]
    if not short.empty:
        fig, ax=plt.subplots(figsize=(9,5),layout="constrained")
        for (stage,group), values in short.groupby(["stage","group"])["ttft_s"]:
            x=np.sort(values.to_numpy())
            ax.step(x,np.arange(1,len(x)+1)/len(x),label=f"{stage}: {group}",where="post")
        ax.set(xlabel="TTFT (seconds)",ylabel="CDF",title="Short burst on RTX 5060 Laptop")
        ax.legend()
        fig.savefig(destination/"short-ttft-cdf.png",dpi=150)
        plt.close(fig)
    for phase, rows in queue.groupby("stage") if len(queue) else ():
        fig, axes=plt.subplots(2,1,figsize=(10,7),layout="constrained")
        for (workload,group,repeat), sample in rows.groupby(["load","group","repeat"]):
            for axis, column in zip(axes,["queued","running"],strict=True):
                axis.plot(sample.elapsed_s,sample[column],label=f"{workload} {group} r{repeat}",alpha=.75)
                axis.set_ylabel(column.capitalize())
        axes[-1].set_xlabel("Seconds since first replay clock")
        if rows.group.nunique() <= 5:
            axes[0].legend(fontsize="small")
        fig.savefig(destination/(phase+"-queue.png"),dpi=140)
        plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("session",type=Path)
    args=parser.parse_args()
    df=analyze(args.session.resolve())
    print(f"Analyzed {len(df)} valid runs")
