"""Plot observed token timelines aligned with explicit scheduling events."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from summarize import events


def timeline(path, output):
    meta=json.loads(path.read_text())
    if not meta["valid"]:
        return
    summary=json.loads((path.parent/"summary.jsonl").read_text())
    raw=[json.loads(line) for line in (path.parent/"requests.jsonl").read_text().splitlines()]
    recorded=list(events(meta["server_dir"],summary["origin"],summary["duration"]))
    victim_rids={victim[0] for e in recorded if e["ev"]=="preempt" for victim in e["victims"]}
    by_cohort=defaultdict(list)
    for row in sorted(raw,key=lambda r:(r["rid"] not in victim_rids,r["rid"])):
        by_cohort[row["output_speed"]].append(row)
    fig, axes=plt.subplots(len(by_cohort),1,figsize=(11,3.5*len(by_cohort)),squeeze=False,layout="constrained")
    origin=summary["origin"]
    for axis,(speed,rows) in zip(axes.flat,sorted(by_cohort.items()),strict=True):
        for row in rows[:6]:
            chunks=row["chunks"]
            curve=axis.step([t-origin for t,_ in chunks],[n for _,n in chunks],label=row["rid"],where="post")[0]
            axis.plot([chunks[0][0]-origin,chunks[0][0]-origin+row["output_len"]/speed],
                      [0,row["output_len"]],ls=":",color=curve.get_color(),alpha=.55)
            for event in recorded:
                if event.get("rid")==row["rid"] and event["ev"]=="host_resume":
                    delivered=max((n for t,n in chunks if t<=event["t"]),default=0)
                    axis.scatter(event["t"]-origin,delivered,marker="o",color=curve.get_color(),s=26)
                if event.get("rid")==row["rid"] and event["ev"]=="release":
                    marker="x" if event["reason"]=="priority_preempt" else "+"
                    axis.scatter(event["t"]-origin,event["tokens"],marker=marker,color=curve.get_color(),s=32)
        axis.legend(ncol=3,fontsize="small")
        axis.set(xlabel="Seconds since replay start",ylabel="Tokens received by client",
                 title=f"{speed:g} tokens/s target. × priority preempted, + memory retraction, o Host resume")
    fig.suptitle(f"{meta['run_id']} · RTX 5060 Laptop")
    fig.savefig(output/(meta["run_id"]+".png"),dpi=140)
    plt.close(fig)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("session",type=Path)
    parser.add_argument("--stage",default="mechanism")
    args=parser.parse_args()
    output=args.session/"analysis"/"token-timelines"
    output.mkdir(parents=True,exist_ok=True)
    for path in sorted(args.session.glob(f"raw/{args.stage}-repeat*/*/meta.json")):
        timeline(path,output)
