"""Run the local TokenFlow reproduction using the verified service launcher."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess as sp
import sys
import time

import psutil

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "scripts"))
import run

BASE = ["--chunked-prefill-size", "-1"]
CHUNK = ["--chunked-prefill-size", "512"]
PRIORITY = ["--enable-priority-scheduling"]
CACHE = ["--enable-hierarchical-cache", "--hicache-ratio", "1",
         "--hicache-io-backend", "direct", "--hicache-write-policy", "write_through"]
POLICY = PRIORITY + ["--kv-offload-policy", "paper_v1"]
TF = CHUNK + CACHE + POLICY
SYNC = {"SGLANG_ENABLE_SYNC_CACHE": "1", "SGLANG_REPRO_DUMP_CANDIDATES": "0"}
WALL = dict(SYNC, SGLANG_REPRO_WALLCLOCK_DECAY="1", SGLANG_REPRO_PAPER_BUFFER="1")


def interval(value):
    return ["--kv-offload-reschedule-interval", str(value)]


variants = {
    "baseline": (BASE, {}),
    "chunk": (CHUNK, {}),
    "priority": (CHUNK + PRIORITY, {}),
    "hicache": (CHUNK + CACHE, {}),
    "tokenflow": (TF + interval(128), SYNC),
}

for ms in (500, 1000, 1500):
    variants[f"wall{ms}"] = (TF + interval(ms) + ["--kv-offload-buffer-conservativeness", "1"], WALL)
variants["conservative20"] = (TF + interval(1000) + ["--kv-offload-buffer-conservativeness", "20"], WALL)
variants["nooffload"] = (CHUNK + POLICY + interval(1000) + ["--kv-offload-buffer-conservativeness", "1"], WALL)
variants["nowritethrough"] = (TF + interval(1000) + ["--kv-offload-buffer-conservativeness", "1"], dict(WALL, SGLANG_REPRO_WRITE_BACK="1"))
variants["nooverlap"] = (TF + interval(1000) + ["--kv-offload-buffer-conservativeness", "1"], dict(WALL, SGLANG_REPRO_SERIAL_KV_IO="1"))
variants["hysteresis"] = (TF + interval(1000) + ["--kv-offload-buffer-conservativeness", "1"], dict(WALL, SGLANG_REPRO_HYSTERESIS_MS="150"))
variants["aging"] = (TF + interval(1000) + ["--kv-offload-buffer-conservativeness", "1"], dict(WALL, SGLANG_REPRO_AGING_S="4"))
variants["combined"] = (TF + interval(1000) + ["--kv-offload-buffer-conservativeness", "1"], dict(WALL, SGLANG_REPRO_HYSTERESIS_MS="150", SGLANG_REPRO_AGING_S="4"))

variants["untraced-wall1000"] = variants["wall1000"]
variants["priority-guard"] = (CHUNK + PRIORITY, {"SGLANG_REPRO_HYSTERESIS_MS": "150"})

MAIN = ["baseline","chunk","tokenflow"]
PHASE = {
    "bridge": (MAIN + ["priority","hicache"], ["smoke","short"], 1, False, 24576),
    "bridge-retry": (["tokenflow"], ["smoke","short"], 1, False, 24576),
    "calibrate": (["baseline","tokenflow"], ["long"], 1, True, 24576),
    "controlled": (MAIN, ["short","long","poisson2","poisson4"], 3, False, 24576),
    "rates": (MAIN, ["mixed","speed25","speed30"], 3, False, 24576),
    "mechanism": (["baseline","priority","hicache","tokenflow","wall1000"], ["stress","mixed"], 1, True, 12288),
    "sensitivity": (["wall500","wall1000","wall1500","conservative20"], ["mixed"], 3, True, 12288),
    "overhead": (["baseline","wall1000"], ["short"], 3, True, 12288),
    "event-overhead": (["wall1000","untraced-wall1000"], ["short"], 3, True, 12288),
    "priority-diagnostic": (["priority","priority-guard","wall1000"], ["priority-diagnostic","priority-near"], 1, True, 24576),
    "ablation-pilot": (["wall1000","nooffload","nowritethrough","nooverlap"], ["stress"], 1, True, 12288),
    "ablation-retry": (["wall1000","nooffload","nowritethrough","nooverlap"], ["stress"], 1, True, 12288),
    "ablation": (["wall1000","nooffload","nowritethrough","nooverlap"], ["long"], 3, True, 12288),
    "innovation-pilot": (["wall1000","hysteresis","aging","combined"], ["stress","mixed"], 1, True, 12288),
    "innovation": (["wall1000","hysteresis","aging","combined"], ["stress","long"], 3, True, 12288),
    "trace-pilot": (MAIN, ["trace-pilot"], 1, True, 24576),
    "trace": (MAIN, ["trace"], 1, True, 24576),
    "innovation-trace": (["wall1000","hysteresis","aging","combined"], ["trace-innovation"], 3, True, 12288),
}

ROOT = run.REPO


def replay_bench(session, server, server_dir, group, workload, repeat):
    tag = f"{group}-{workload}-r{repeat}"
    dest = session / "raw" / server_dir.parent.name / tag
    dest.mkdir(parents=True)
    fixture = session / "requests" / (workload + ".jsonl")
    workloads = run.jsonlines(fixture)
    digest = hashlib.sha256(fixture.read_bytes()).hexdigest()
    metadata = dict(run_id=tag, phase=server_dir.parent.name, group=group, workload=workload,
                    n=len(workloads), repeat=repeat, workload_sha256=digest, start=run.now(),
                    model=str(run.MODEL), gpu_kv_tokens=int(os.environ.get("TF_KV_TOKENS", "24576")),
                    output_speed=workloads[0]["output_speed"], valid=False)
    run.dump(dest / "meta.json", metadata)
    command = [str(run.PYTHON), str(HERE / "replay.py"), str(fixture), str(dest), run.URL, tag,
               "--speed", str(metadata["output_speed"])]
    metadata["client_argv"] = command
    metadata["server_dir"] = str(server_dir)
    server_log = server_dir / "server.log"
    log_start = server_log.stat().st_size
    begin = time.monotonic()
    timeout = max(420,
                  max(r["arrival_offset_s"] for r in workloads)+sum(r["output_len"] for r in workloads)/240+120)
    client = None
    try:
        with (dest / "client.log").open("wb") as log, (dest / "monitor.csv").open("w") as res:
            writer = csv.writer(res)
            writer.writerow(["elapsed_s","time_utc","gpu_mem_used_mib","gpu_free_mib","gpu_util","gpu_temp_c",
                             "gpu_power_w","host_cpu_pct","host_available_mib","host_used_mib","server_rss_mib"])
            client = sp.Popen(command, env=run.ENV, stdout=log, stderr=sp.STDOUT, start_new_session=True)
            proc = psutil.Process(server.pid)
            while client.poll() is None:
                if server.poll() is not None:
                    raise RuntimeError(f"Server exited {server.returncode}")
                elapsed = time.monotonic()-begin
                if elapsed > timeout:
                    raise TimeoutError(f"Exceeded {timeout} seconds")
                gpu = run.gpu()
                mem = psutil.virtual_memory()
                rss = 0
                for p in [proc,*proc.children(recursive=True)]:
                    if p.is_running():
                        try:
                            rss += p.memory_info().rss
                        except psutil.NoSuchProcess:
                            pass
                writer.writerow([elapsed,run.now(),*gpu,psutil.cpu_percent(),
                                 mem.available/2**20,mem.used/2**20,rss/2**20])
                res.flush()
                if mem.available < 1024**3 or (gpu[3].isdigit() and int(gpu[3]) >= 87):
                    raise RuntimeError("Resource safety threshold")
                time.sleep(1)
        metadata["client_exit"] = client.returncode
        if client.returncode:
            raise RuntimeError(f"Client exited {client.returncode}")
        outputs = run.jsonlines(dest / "requests.jsonl")
        summary, = run.jsonlines(dest / "summary.jsonl")
        planned = {r["rid"]:r for r in workloads}
        if len(outputs)!=len(planned) or {r["rid"] for r in outputs}!=set(planned):
            raise ValueError("Request IDs differ from fixture")
        if not all(r["success"] and r["output_len"]==planned[r["rid"]]["output_len"] and
                   len(r["itl"])==r["output_len"]-1 for r in outputs):
            raise ValueError("Output length or timestamps failed validation")
        metadata.update(valid=True, completed=summary["completed"], duration=summary["duration"])
    except Exception as reason:
        metadata["error"] = repr(reason)
    finally:
        if client is not None:
            run.stop(client)
        with server_log.open("rb") as src, (dest / "server.log").open("wb") as target:
            src.seek(log_start)
            target.write(src.read())
        metadata["end"] = run.now()
        run.dump(dest / "meta.json", metadata)
        print(metadata["phase"],tag,"PASS" if metadata["valid"] else metadata["error"],metadata.get("duration"),flush=True)
    return metadata["valid"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("session", type=Path)
    parser.add_argument("phase", choices=PHASE)
    parser.add_argument("--label")
    parser.add_argument("--group", action="append", choices=variants)
    parser.add_argument("--workload", action="append")
    parser.add_argument("--repeats", type=int)
    parser.add_argument("--kv-tokens", type=int)
    args = parser.parse_args()
    session=args.session.resolve()
    default_groups, default_workloads, reps, trace, budget = PHASE[args.phase]
    groups=args.group or default_groups
    workloads=args.workload or default_workloads
    reps=args.repeats or reps
    budget=args.kv_tokens or budget
    label=args.label or args.phase
    os.environ["TF_KV_TOKENS"]=str(budget)
    run.run_bench=replay_bench
    run.PORT=31000
    run.URL=f"http://127.0.0.1:{run.PORT}"
    run.COMMON["server"].remove("--enable-metrics")
    # Leave the paper checkout used in comparative performance runs immutable.
    # Trace runs use opt-in instrumentation, with stock semantics unless selected.
    source_name = "paper-profiled-source"
    if args.phase == "calibrate":
        source_name = "paper-adapted-source"
    elif args.phase.startswith(("ablation", "innovation", "kernel-")) or args.phase in ("overhead", "event-overhead", "priority-diagnostic"):
        source_name = "paper-ablation-source"
    if args.phase.startswith("hybrid-"):
        source_name = "paper-hybrid-source"
    if args.phase.startswith("hybrid-batched-"):
        source_name = "paper-hybrid-batched-source"
    if args.phase.startswith("andes-"):
        source_name = "paper-andes-source"
    source = session / source_name / "python"
    if trace or args.phase in ("innovation", "innovation-trace"):
        if not (source / "sglang/srt/full_repro.py").exists():
            raise RuntimeError("Paper adaptation snapshot is missing")
        run.ENV["PYTHONPATH"]=str(source)
    env_source = str(source) if trace or args.phase in ("innovation", "innovation-trace") else str(ROOT/"python")
    tokens=run.COMMON["server"].index("--max-total-tokens")+1
    run.COMMON["server"][tokens]=str(budget)
    run.dump(session/"control"/(label+"-config.json"),
             dict(groups=groups,workloads=workloads,repeats=reps,gpu_kv_tokens=budget,trace=trace,
                  source=env_source,common=run.COMMON["server"]))
    configs=session/"configs"
    configs.mkdir(exist_ok=True)
    failures=[]
    for repeat in range(1,reps+1):
        # Rotate order so the same configuration does not always warm the GPU first.
        shift=(repeat-1)%len(groups)
        ordered=groups[shift:]+groups[:shift]
        stage=f"{label}-repeat{repeat}"
        for group in ordered:
            flags, env=variants[group]
            env=dict(env)
            if trace and group != "untraced-wall1000":
                env.update(SGLANG_REPRO_TRACE_FILE=str(session/"logs"/stage/group/"events"))
            run.dump(configs/(group+".yaml"),dict(server=flags,env=env))
            try:
                passed=run.group_runs(session,stage,group,[(w,repeat) for w in workloads])
            except Exception as error:
                print(stage,group,repr(error),flush=True)
                passed=[]
            failures.extend([repeat,group,w] for w in workloads if w not in passed)
    run.dump(session/(label+"-status.json"),dict(phase=args.phase,groups=groups,workloads=workloads,
                                               repeats=reps,failures=failures))
    if not failures and (args.phase == "sensitivity" or args.phase.startswith("ablation")):
        from check_mechanisms import check
        if not check(session, args.phase, label):
            print("Mechanism verification failed; see phase-mechanisms.json", flush=True)
            raise SystemExit(2)
    raise SystemExit(int(bool(failures)))


if __name__=="__main__":
    main()
