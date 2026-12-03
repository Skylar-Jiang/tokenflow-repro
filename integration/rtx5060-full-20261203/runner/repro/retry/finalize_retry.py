"""Audit retry coverage and compare the original matched experiment groups."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "full"))
from plot_ablation import draw
from overlap_evidence import inspect as inspect_overlap


def read(path):
    return json.loads(path.read_text())


def audit(session, original):
    manifest = read(session / "requests/manifest.json")["fixtures"]
    seen, failures, decisions, launch = set(), [], [], {}
    for path in sorted(session.glob("raw/*/*/meta.json")):
        run = read(path)
        if not run.get("valid"):
            if "end" in run:
                failures.append(str(path.relative_to(session)))
            continue
        name = run["workload"]
        fixture = session / "requests" / f"{name}.jsonl"
        plan = manifest[name]
        assert run["workload_sha256"] == plan["sha256"] == hashlib.sha256(fixture.read_bytes()).hexdigest()
        rows = {r["rid"]:r for line in fixture.open() if (r := json.loads(line))}
        output = {r["rid"]:r for line in (path.parent/"requests.jsonl").open() if (r := json.loads(line))}
        assert len(output) == plan["n"] and output.keys() == rows.keys(), path
        assert all(r["success"] and r["output_len"] == rows[rid]["output_len"] and
                   len(r["itl"]) + 1 == r["output_len"] for rid,r in output.items()), path
        assert (path.parent/"monitor.csv").stat().st_size > 128, path
        stage = run["phase"].rsplit("-repeat",1)[0]
        seen.add((stage,run["group"],name,run["repeat"]))
        launch[(stage,run["group"],name,run["repeat"])] = read(Path(run["server_dir"])/"server.json")
        if run["group"] != "andes":
            continue
        summary=read(path.parent/"summary.jsonl")
        lo, hi = summary["origin"], summary["origin"]+summary["duration"]
        for f in Path(run["server_dir"]).glob("events.*"):
            with f.open() as log:
                for line in log:
                    e=json.loads(line)
                    if e["ev"]=="andes_policy" and lo<=e["t"]<=hi:
                        decisions.append(dict(stage=stage, workload=name, repeat=run["repeat"],
                                              elapsed_s=e["t"]-lo, **e))
    def grid(stage,groups,loads,n):
        return all((stage,g,w,r) in seen for g in groups for w in loads for r in range(1,n+1))
    gates = {
        "hybrid_four_configs_three_repeats": grid("hybrid-batched-ablation",
            ["wall1000","nooffload","nowritethrough","nooverlap"],["long"],3),
        "hybrid_pilot_overlap": inspect_overlap(session,"hybrid-batched-pilot"),
        "hybrid_full_burst_overlap": inspect_overlap(session,"hybrid-batched-ablation"),
        "andes_port_controlled_12": grid("andes-controlled",["andes"],["short","long","poisson2","poisson4"],3),
        "andes_port_burstgpt_original_timestamps": grid("andes-trace",["andes"],["trace"],1),
        "azure_public_production_burst": grid("andes-azure",["baseline","chunk","tokenflow","andes"],
                                            ["azure-production"],1),
    }
    ablation="hybrid-batched-ablation"
    paired_settings=[]
    for repeat in range(1,4):
        pair=[launch.get((ablation,g,"long",repeat)) for g in ("wall1000","nooverlap")]
        if all(pair):
            baseline, serial=pair
            base_env=dict(baseline["overrides"])
            serial_env=dict(serial["overrides"])
            base_env.pop("SGLANG_REPRO_TRACE_FILE",None)
            serial_env.pop("SGLANG_REPRO_TRACE_FILE",None)
            paired_settings.append(baseline["cmd"]==serial["cmd"] and
                                   serial_env.pop("SGLANG_REPRO_SERIAL_KV_IO",None)=="1"
                                   and base_env==serial_env)
    gates["same_launch_except_serial_fence"] = len(paired_settings)==3 and all(paired_settings)
    data_check=session/"control/hybrid-data-check.exit"
    gates["exact_mapped_kv_value_roundtrip"] = data_check.is_file() and data_check.read_text().strip()=="0"
    if decisions:
        path=session/"analysis/andes-policy-decisions.jsonl"
        with path.open("w") as out:
            for event in decisions:
                out.write(json.dumps(event) + "\n")
    gates["andes_port_runtime_decisions_observed"] = bool(decisions)
    facts=dict(previous_valid_runs=read(original/"validation.json")["passed_runs"],
               new_valid_runs=len(seen), checks=gates, failed_attempts=failures,
               phase_exit_codes={p.stem:(int(p.read_text()) if p.stat().st_size else None)
                                 for p in sorted((session/"control").glob("*.exit"))},
               andes_policy_decisions=len(decisions),
               andes_victim_proposals=sum(len(d["proposed_victims"]) for d in decisions),
               scope=dict(exact_private_trace_available=False,
                          tokenflow_authors_andes_sglang_available=False,
                          official_andes_qoe_and_selector_ported=True))
    (session/"retry-validation.json").write_text(json.dumps(facts,indent=2)+"\n")
    return facts


def compare(session, original):
    path = session / "analysis"
    first = pd.read_csv(original/"analysis/per-run.csv")
    second = pd.read_csv(path/"per-run.csv")
    wanted=["stage","group","workload","repeat","workload_sha256","gpu_kv_tokens",
            "trace_enabled","raw_tput","eff_tput","mean_ttft_s","p99_ttft_s","duration_s",
            "h2d_bytes","d2h_bytes","overlap_gpu_ms","victims"]
    pairs=pd.concat([first[first.stage.isin(["controlled","trace"])],
                     second[second.stage.isin(["andes-controlled","andes-trace","andes-azure"])]])
    for _, rows in pairs.groupby("workload"):
        assert rows.workload_sha256.nunique()==1 and rows.gpu_kv_tokens.nunique()==1
    pairs[wanted].to_csv(path/"andes-matched-comparison.csv",index=False)
    fields=["raw_tput","eff_tput","mean_ttft_s","p99_ttft_s"]
    pairs.groupby(["workload","group"])[fields].agg(["count","mean","std"]).to_csv(path/"andes-matched-statistics.csv")
    for kind, column in (("h2d_mib","h2d_bytes"),("d2h_mib","d2h_bytes")):
        second[kind]=second[column]/2**20
    hybrid=second[second.stage=="hybrid-batched-ablation"].copy()
    hybrid["stage"]="ablation"
    draw(hybrid,"ablation",{
        "duration_s":"Batch makespan (s)",
        "h2d_mib":"Host to device (MiB)",
        "d2h_mib":"Device to host (MiB)",
        "overlap_gpu_ms":"GPU event overlap (ms)",
    },path)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("session",type=Path)
    parser.add_argument("original",type=Path)
    args=parser.parse_args()
    print(json.dumps(audit(args.session,args.original),indent=2))
    compare(args.session,args.original)
