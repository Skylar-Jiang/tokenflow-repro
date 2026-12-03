"""Apply the fixed innovation criteria to completed, paired runs."""
import argparse
import json
from pathlib import Path

import pandas as pd


def evaluate(session):
    criteria=json.loads(Path(__file__).with_name("innovation-criteria.json").read_text())
    frame=pd.read_csv(session/"analysis/per-run.csv")
    data=frame[frame.stage.isin(["innovation","innovation-trace"])].copy()
    data["kv_transfer_bytes"]=data["d2h_bytes"]+data["h2d_bytes"]
    quantities=["kv_transfer_bytes","victims",*criteria["max_increase_fraction"]]
    results={}
    for workload in criteria["evaluated_workloads"]:
        case=data[data.workload==workload]
        pivots={key:case.pivot(index="repeat",columns="group",values=key) for key in quantities}
        if any(set(t.index)!={1,2,3} or set(t.columns)!={"wall1000","hysteresis","aging","combined"}
               or t.isna().any().any() for t in pivots.values()):
            results[workload]={"status":"missing or invalid paired measurements"}
            continue
        means={k:t.mean().to_dict() for k,t in pivots.items()}
        reduction=criteria["min_reduction_fraction"]["kv_transfer_bytes_or_priority_victims"]
        effects={}
        for variant in ("hysteresis","aging","combined"):
            checks={}
            relative={}
            deltas={}
            for key,groups in means.items():
                old,new=groups["wall1000"],groups[variant]
                relative[key]=new/old-1 if old>0 else None
                deltas[key]=(pivots[key][variant]-pivots[key]["wall1000"]).tolist()
                if key in criteria["max_increase_fraction"]:
                    checks[key]=bool(new <= old*(1+criteria["max_increase_fraction"][key])+1e-9)
            checks["pressure_reduced"]=any(relative[key] is not None and relative[key]<=-reduction
                                            for key in ("kv_transfer_bytes","victims"))
            effects[variant]=dict(passed=all(checks.values()),checks=checks,relative=relative,
                                  paired_absolute_deltas=deltas)
        holds=case.groupby("group")["blocked_by_hysteresis"].sum().astype(int).to_dict()
        combined=effects["combined"]
        results[workload]=dict(passed=combined["passed"],checks=combined["checks"],mean=means,
                               relative=combined["relative"],hysteresis_holds=holds,effects=effects)
    print(json.dumps(dict(criteria=criteria,outcomes=results),indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("session",type=Path)
    evaluate(parser.parse_args().session)
