"""Validate mechanism evidence before using opt-in variants in formal runs."""
import json
from itertools import pairwise
from pathlib import Path
from statistics import median

from summarize import events, trace_metrics


def check(session, phase, label):
    cases = {}
    for path in session.glob(f"raw/{label}-repeat*/*/meta.json"):
        meta = json.loads(path.read_text())
        if not meta["valid"]:
            continue
        summary = json.loads((path.parent/"summary.jsonl").read_text())
        logged = list(events(meta["server_dir"],summary["origin"],summary["duration"]))
        e = trace_metrics(logged)
        decisions = [record for record in logged if record["ev"]=="policy" and
                     (record["waiting"] or record["running"])]
        intervals = [b["t"]-a["t"] for a,b in pairwise(decisions)]
        e.update(min_active_interval_s=min(intervals,default=None),
                 constants=sorted({r["conservative"] for r in decisions}),
                 has_objectives=any(r["objective"] for r in decisions))
        cases.setdefault(meta["group"],[]).append(e)
    checks = {}

    if phase == "sensitivity":
        interval_targets = {"wall500": .5, "wall1000": 1.0, "wall1500": 1.5}
        for group, target in interval_targets.items():
            checks[group] = bool(cases.get(group)) and all(
                r["min_active_interval_s"] is not None and r["min_active_interval_s"]>=target-.005
                and r["constants"]==[1.0] and r["has_objectives"] for r in cases[group])
        checks["conservative20"] = bool(cases.get("conservative20")) and all(
            r["constants"]==[20.0] and r["has_objectives"] for r in cases["conservative20"])
        medians = {g: median([r["min_active_interval_s"] for r in cases[g]])
                   for g in interval_targets if checks[g]}
        checks["distinct_observed_intervals"] = len(medians)==3 and medians["wall500"] < medians["wall1000"] < medians["wall1500"]
    if phase.startswith("ablation"):
        def every(group, predicate):
            return bool(cases.get(group)) and all(predicate(case) for case in cases[group])
        checks["live_host_migration"] = every("wall1000",lambda r:r["h2d_bytes"]>0 and r["d2h_bytes"]>0)
        checks["offload_disabled"] = every("nooffload",lambda r:r["h2d_bytes"]==0 and r["d2h_bytes"]==0)
        checks["write_trigger_changed"] = (every("wall1000",lambda r:r["proactive_writes"]>0)
                                           and every("nowritethrough",lambda r:r["proactive_writes"]==0 and r["eviction_writes"]>0))
        checks["nooverlap_transfers_serialize"] = every("nooverlap",lambda r:r["h2d_bytes"]>0
                                                        and r["serialized_transfers"]>0 and r["overlap_gpu_ms"]<.03)
        # A zero observed overlap is an experimental finding even if serialization is functional.
        checks["observed_control_overlap"] = every("wall1000",lambda r:r["overlap_gpu_ms"]>0)
    required = [value for key,value in checks.items() if key!="observed_control_overlap"]
    result = dict(checks=checks,cases=cases,passed=all(required))
    (session/"control"/(label+"-mechanisms.json")).write_text(json.dumps(result,indent=2)+"\n")
    return result["passed"]
