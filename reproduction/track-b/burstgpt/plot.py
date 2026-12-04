"""Plot one or more matching replays and emit per-request continuity metrics."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def stalls(row):
    if not row["chunks"]:
        return float("nan")
    ready=row["chunks"][0][0]
    displayed=0
    stalled=0.
    for t, n in row["chunks"]:
        stalled += max(0.,t-ready)
        ready=max(ready,t)+(n-displayed)/row["output_speed"]
        displayed=n
    return stalled


def main(out,runs,require_queue):
    out.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(2,2,figsize=(10,7),layout="constrained")
    queues,ttft,throughput,rebuffer=axes.flat
    stats={}
    for folder in runs:
        summary,=read(folder/"summary.jsonl")
        tag=summary["tag"]
        rows=read(folder/"requests.jsonl")
        if len(rows)!=summary["num_prompts"] or any(not r["success"] for r in rows):
            raise ValueError(f"incomplete run {folder}")
        times=np.sort([r["ttft"] for r in rows])
        bands=np.sort([stalls(r) for r in rows])
        ys=np.arange(1,len(rows)+1)/len(rows)
        ttft.step(times,ys,where="post",label=tag)
        rebuffer.step(bands,ys,where="post",label=tag)
        origin=summary["origin"]
        arrival=[t-origin for row in rows for t,_ in row["chunks"]]
        tokens=[n-p for row in rows for (_,n),p in zip(row["chunks"],[0]+[n for _,n in row["chunks"]])]
        edges=np.arange(0,np.ceil(max(arrival))+1)
        throughput.stairs(np.histogram(arrival,bins=edges,weights=tokens)[0],edges,label=tag)
        file=folder/"queue.jsonl"
        points=read(file) if file.is_file() else []
        if require_queue and not points:
            raise ValueError(f"no published waiting/running metrics for {folder}")
        for state,style in (("waiting","-"),("running","--")):
            if points:
                queues.plot([p["t"] for p in points],[p[state] for p in points],style,label=f"{tag} {state}")
        stats[tag]={"requests":len(rows),"p99_ttft_s":float(np.quantile(times,.99)),
                    "p99_rebuffer_s":float(np.quantile(bands,.99)),
                    "mean_rebuffer_s":float(np.mean(bands)), "worst_ttft_s":float(times[-1]),
                    "raw_tput":summary["output_throughput"],"queue_samples":len(points),
                    "requests_with_rebuffer":int(sum(bands>0)), "completed":len(rows)}
    for ax,x,y in ((queues,"Replay time (s)","Requests"),(ttft,"TTFT (s)","CDF"),
                   (throughput,"Replay time (s)","Output tokens/s"),(rebuffer,"Rebuffer time (s)","CDF")):
        ax.set(xlabel=x,ylabel=y)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(fontsize="small")
    fig.savefig(out/"burstgpt.svg")
    (out/"metrics.json").write_text(json.dumps(stats,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path)
    p.add_argument("runs",nargs="+",type=Path)
    p.add_argument("--require-queue",action="store_true")
    a=p.parse_args()
    main(a.output,a.runs,a.require_queue)
