"""Measure directed scheduling experiments, including fairness and resume gaps."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"burstgpt"))
from plot import read, stalls


def analyze(root):
    result={}
    for mode in ("control","hysteresis","aging","wall"):
        folder=root/mode
        run=json.loads((folder/"summary.json").read_text())
        rows={r["rid"]:r for r in read(folder/"requests.jsonl")}
        assert len(rows)==5 and all(r["success"] for r in rows.values())
        origin=run["origin"]
        events=[e for f in root.glob(f"{mode}-events.*.jsonl") for e in read(f)
                if origin <= e["t"] <= origin+run["duration"]]
        preempt=[e for e in events if e["event"]=="priority_preempt"]
        resumed=[]
        for event in preempt:
            for rid in event["victims"]:
                next_times=[t for t,_ in rows[rid]["chunks"] if t>event["t"]]
                if next_times:
                    resumed.append((next_times[0]-event["t"])*1000)
        incumbent_rates=[row["output_len"]/row["latency"] for rid,row in rows.items() if rid!="urgent"]
        result[mode]=dict(completed=len(rows),preemptions=sum(len(e["victims"]) for e in preempt),
            h2d_bytes=sum(e["bytes"] for e in events if e["event"]=="h2d"),
            d2h_bytes=sum(e["bytes"] for e in events if e["event"]=="d2h"),
            preemption_handler_ms=[e["handler_ms"] for e in preempt],
            victim_next_client_token_ms=resumed,
            hyst_holds=sum(e["event"]=="hysteresis_hold" for e in events),
            wall_starts=sum(e["event"]=="wall_buffer_start" for e in events),
            p99_ttft_s=float(np.quantile([r["ttft"] for r in rows.values()],.99)),
            worst_ttft_s=max(r["ttft"] for r in rows.values()),
            oldest_completion_s=max(r["latency"] for r in rows.values()),
            max_client_gap_s=max(max(r["itl"],default=0) for r in rows.values()),
            mean_rebuffer_s=float(np.mean([stalls(r) for r in rows.values()])),
            incumbent_jain=sum(incumbent_rates)**2/(len(incumbent_rates)*sum(v*v for v in incumbent_rates)))
    return result


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("experiment",type=Path)
    args=p.parse_args()
    print(json.dumps(analyze(args.experiment),indent=2))
