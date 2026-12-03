"""Verify task completion directly from manifests, raw JSONL and mechanism evidence."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def lines(path):
    with path.open() as file:
        return [json.loads(line) for line in file if line.strip()]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def events_for(meta, summary, event_type):
    lo, hi = summary["origin"], summary["origin"] + summary["duration"] + 1
    for path in Path(meta["server_dir"]).glob("events.*"):
        with path.open() as file:
            for line in file:
                record = json.loads(line)
                if record["ev"] == event_type and lo <= record["t"] <= hi:
                    yield record


def inspect(root):
    fixture_dir = root/"requests"
    manifest = json.loads((fixture_dir/"manifest.json").read_text())
    expected = {"short":60,"long":80,"poisson2":200,"poisson4":200,"speed25":60,"speed30":60,"mixed":60}
    for name,count in expected.items():
        file=fixture_dir/(name+".jsonl")
        rows=lines(file)
        assert len(rows)==count, name
        assert sha(file)==manifest["fixtures"][name]["sha256"], name
        assert len({r["rid"] for r in rows})==count, name
        assert all(a["arrival_offset_s"]<=b["arrival_offset_s"] for a,b in zip(rows,rows[1:])),name
        if name=="mixed":
            assert Counter(r["output_speed"] for r in rows)=={15:24,20:36}
    seen = set()
    failed = []
    explicit_preempt = Counter()
    hysteresis_holds = Counter()
    trace_flags = {}
    for p in sorted(root.glob("raw/*/*/meta.json")):
        data=json.loads(p.read_text())
        if "end" not in data:
            continue
        if not data["valid"]:
            failed.append(str(p.relative_to(root)))
            continue
        plan=manifest["fixtures"][data["workload"]]
        assert data["workload_sha256"]==plan["sha256"] and data["n"]==plan["n"],p
        fixture_rows={r["rid"]:r for r in lines(fixture_dir/(data["workload"]+".jsonl"))}
        outputs={r["rid"]:r for r in lines(p.parent/"requests.jsonl")}
        assert outputs.keys()==fixture_rows.keys(),p
        assert all(r["success"] and r["output_len"]==fixture_rows[rid]["output_len"]
                   and r["output_speed"]==fixture_rows[rid]["output_speed"] for rid,r in outputs.items()),p
        argv=json.loads((Path(data["server_dir"])/"server.json").read_text())["cmd"]
        def flag(name):
            return argv[argv.index(name)+1]
        assert flag("--max-total-tokens")==str(data["gpu_kv_tokens"]),p
        assert flag("--max-running-requests")=="16",p
        assert flag("--model-path")==data["model"],p
        assert flag("--chunked-prefill-size")==("-1" if data["group"]=="baseline" else "512"),p
        if "--enable-hierarchical-cache" in argv:
            assert flag("--hicache-io-backend")=="direct",p
        assert (p.parent/"monitor.csv").stat().st_size>128,p
        assert "Cache flushed successfully!" in (p.parent/"server.log").read_text(),p
        stage=data["phase"].rsplit("-repeat",1)[0]
        case=(stage,data["group"],data["workload"],data["repeat"])
        seen.add(case)
        if stage=="event-overhead":
            trace_flags[case]=any(Path(data["server_dir"]).glob("events.*"))
        if stage in ("priority-diagnostic","mechanism"):
            summary,=lines(p.parent/"summary.jsonl")
            explicit_preempt[(stage,data["group"],data["workload"])] += sum(
                len(event["victims"]) for event in events_for(data,summary,"preempt"))
            if stage=="priority-diagnostic":
                hysteresis_holds[(data["group"],data["workload"])] += sum(
                    1 for event in events_for(data,summary,"hysteresis_hold"))
    def grid(stage,groups,loads,repeats):
        return all((stage,g,w,r) in seen for g in groups for w in loads for r in range(1,repeats+1))
    def gate(phase):
        path=root/"control"/(phase+"-mechanisms.json")
        return path.is_file() and json.loads(path.read_text())["passed"]
    main=["baseline","chunk","tokenflow"]
    bridge=all(any((stage,g,"short",1) in seen for stage in ("bridge","bridge-retry"))
               for g in main+["priority","hicache"])
    checks = {
        "task1_bridge_and_long_calibration":bridge and grid("calibrate",["baseline","tokenflow"],["long"],1),
        "task2_controlled_36":grid("controlled",main,["short","long","poisson2","poisson4"],3),
        "task3_original_trace_all_groups":grid("trace",main,["trace"],1),
        "task4_rates_and_mechanism_timeline":grid("rates",main,["mixed","speed25","speed30"],3)
             and grid("mechanism",["baseline","priority","hicache","tokenflow","wall1000"],["stress","mixed"],1),
        "task5_sensitivity":grid("sensitivity",["wall500","wall1000","wall1500","conservative20"],["mixed"],3) and gate("sensitivity"),
        "task6_ablation":grid("overhead",["baseline","wall1000"],["short"],3)
             and grid("ablation",["wall1000","nooffload","nowritethrough","nooverlap"],["long"],3) and gate("ablation"),
        "innovation":grid("innovation",["wall1000","hysteresis","aging","combined"],["stress","long"],3)
              and grid("innovation-trace",["wall1000","hysteresis","aging","combined"],["trace-innovation"],3),
    }
    event_probe=grid("event-overhead",["wall1000","untraced-wall1000"],["short"],3)
    checks["task1_trace_overhead_comparison"] = event_probe and all(
        enabled==(case[1]=="wall1000") for case,enabled in trace_flags.items())
    io_probe=root/"analysis"/"io-probe"/"outcome.json"
    io_mechanism=root/"control"/"ablation-mechanisms.json"
    formal_overlap=io_mechanism.is_file() and json.loads(io_mechanism.read_text())["checks"]["observed_control_overlap"]
    checks["task6_overlap_observed"] = formal_overlap or (
        io_probe.is_file() and json.loads(io_probe.read_text())["overlap_disabled"])
    checks["task4_explicit_preemption_diagnostic"] = (
        explicit_preempt[("priority-diagnostic","wall1000","priority-diagnostic")] > 0)
    checks["innovation_hysteresis_diagnostic"] = (
        explicit_preempt[("priority-diagnostic","priority","priority-near")] >
        explicit_preempt[("priority-diagnostic","priority-guard","priority-near")]
        and hysteresis_holds[("priority-guard","priority-near")] > 0)
    hardware=io_probe.with_name("device-properties.json")
    properties=json.loads(hardware.read_text()) if hardware.is_file() else {}
    observations = dict(overlap_observed_in_formal_burst=bool(formal_overlap),
                        cuda_async_engine_count=properties.get("async_engine_count"),
                        priority_preemption_counts={"|".join(k):v for k,v in sorted(explicit_preempt.items())},
                        hysteresis_hold_counts={"|".join(k):v for k,v in sorted(hysteresis_holds.items())})
    return dict(local_complete=all(checks.values()),passed_runs=len(seen),checks=checks,
                observations=observations,failed_runs=failed)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("session",type=Path)
    args=parser.parse_args()
    result=inspect(args.session)
    print(json.dumps(result,indent=2))
    raise SystemExit(int(not result["local_complete"]))
