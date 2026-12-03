"""Run and validate an isolated TokenFlow experiment session."""
import argparse
import csv
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import difflib
import re
import signal
import socket
import subprocess as sp
import sys
import time
from urllib.request import build_opener, ProxyHandler, Request

import psutil

REPO = Path(__file__).resolve().parents[2]
PYTHON = Path(sys.executable)
MODEL = REPO.parent / "models/Qwen2.5-0.5B-Instruct"
CONFIGS = REPO / "repro/configs"
GROUPS = ("baseline", "chunked_prefill", "tokenflow_paper_v1")
COMMON = json.loads((CONFIGS / "common.yaml").read_text())
PORT = COMMON["port"]
URL = f"http://127.0.0.1:{PORT}"
HTTP = build_opener(ProxyHandler({}))
ENV = dict(os.environ, HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
           NO_PROXY="localhost,127.0.0.1", no_proxy="localhost,127.0.0.1",
           CUDA_HOME="/usr/local/cuda-12.8", PATH=f"{PYTHON.parent}:/usr/local/cuda-12.8/bin:" + os.environ["PATH"],
           LD_LIBRARY_PATH="/usr/local/cuda-12.8/lib64:/usr/lib/wsl/lib",
           PYTHONPATH=str(REPO / "python") + os.pathsep + os.environ.get("PYTHONPATH", ""))
GPU_QUERY = "memory.used,memory.free,utilization.gpu,temperature.gpu,power.draw"
COMMIT = sp.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()


def now():
    return datetime.now(timezone.utc).isoformat()


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def api(path, data=None, timeout=2):
    body = json.dumps(data).encode() if data is not None else None
    req = Request(URL + path, data=body, headers={"Content-Type": "application/json"})
    with HTTP.open(req, timeout=timeout) as response:
        return response.read().decode()


def port_open():
    with socket.socket() as connection:
        connection.settimeout(.5)
        return connection.connect_ex(("127.0.0.1", PORT)) == 0


def gpu():
    output = sp.check_output(["nvidia-smi", f"--query-gpu={GPU_QUERY}",
                              "--format=csv,noheader,nounits"], text=True, timeout=5)
    return [part.strip() for part in output.splitlines()[0].split(",")]


def gpu_compute_processes():
    return sp.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                   "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5)


def stop(process):
    if process.poll() is not None:
        return
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=15)
    except sp.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def jsonlines(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def wait_ready(server, directory):
    for _ in range(180):
        if server.poll() is not None:
            raise RuntimeError(f"Server exited {server.returncode}")
        try:
            models = api("/v1/models")
            if str(MODEL) not in [m["id"] for m in json.loads(models)["data"]]:
                raise ValueError("Unexpected served model")
            result = api("/generate", {"text": "The capital of France is",
                         "sampling_params": {"max_new_tokens": 4, "temperature": 0}}, 30)
            if not json.loads(result)["text"]:
                raise ValueError("Empty response")
        except OSError:
            time.sleep(1)
            continue
        (directory / "models.json").write_text(models)
        (directory / "probe.json").write_text(result)
        return
    raise TimeoutError("Server readiness timed out")


def collect_metrics(destination, elapsed):
    try:
        metrics = api("/metrics", timeout=1)
    except OSError:
        return
    fields = [line for line in metrics.splitlines() if re.match(
        r"sglang:(num_queue_reqs|num_running_reqs|token_usage|queue_time_seconds_(sum|count)|.*cache.*|.*retract.*|evicted_tokens_total|load_back_tokens_total)\{",
        line)]
    destination.write(json.dumps(dict(elapsed_s=elapsed, metrics=fields)) + "\n")
    destination.flush()


def run_bench(session, server, server_dir, group, workload, repeat):
    count, concurrency, in_mean, out_mean, rate, speed = COMMON["workloads"][workload]
    # The upstream sampler is uniform on [0.2*upper, upper].
    input_cap, output_cap = (round(v / 0.6) for v in (in_mean, out_mean))
    tag = f"{group}-{workload}-r{repeat}"
    run = session / "raw" / server_dir.parent.name / tag
    run.mkdir(parents=True, exist_ok=False)
    workload_path = session / "requests" / f"{workload}.jsonl"
    cmd = [str(PYTHON), str(REPO / "repro/scripts/benchmark.py"),
           "--backend", "sglang", "--host", "127.0.0.1", "--port", str(PORT),
           "--model", str(MODEL), "--dataset-name", "random-ids", "--tokenize-prompt",
           "--num-prompts", str(count), "--request-rate", rate, "--max-concurrency", str(concurrency),
           "--random-input-len", str(input_cap), "--random-output-len", str(output_cap),
           "--random-range-ratio", "0.2", "--output-speed", str(speed), "--seed", str(COMMON["seed"]),
           "--warmup-requests", "0", "--disable-tqdm", "--flush-cache", "--tag", tag,
           "--output-details", "--save-request-outputs", "--output-file", str(run / "summary.jsonl"),
           "--request-outputs-file", str(run / "requests.jsonl")]
    record = dict(tag=tag, group=group, workload=workload, repeat=repeat, cmd=cmd, model=str(MODEL),
                  commit=COMMIT, start=now(), server_log=str(server_dir / "server.log"),
                  n=count, concurrency=concurrency, speed=speed, valid=False)
    dump(run / "run.json", record)
    server_log = server_dir / "server.log"
    log_start = server_log.stat().st_size
    begin = time.monotonic()
    client = None
    try:
        usage = gpu_compute_processes()
        record["before_client_gpu_compute_processes"] = usage.stdout.strip()
        record["before_client_gpu_compute_query_exit"] = usage.returncode
        allowed = {server.pid, *(child.pid for child in psutil.Process(server.pid).children(recursive=True))}
        if usage.returncode == 0:
            for line in usage.stdout.splitlines():
                pid = line.split(",", 1)[0].strip()
                if pid.isdigit() and int(pid) not in allowed:
                    raise RuntimeError(f"Unrelated GPU compute PID {pid} before benchmark")
        with (run / "client.log").open("wb") as client_log, \
             (run / "resources.csv").open("w") as resource_log, \
             (run / "prometheus.jsonl").open("w") as metrics_log:
            writer = csv.writer(resource_log)
            writer.writerow(["elapsed_s", "time_utc", "gpu_used_mib", "gpu_free_mib",
                             "gpu_util_pct", "gpu_temp_c", "gpu_power_w", "host_cpu_pct",
                             "host_available_mib", "host_used_mib", "server_rss_mib"])
            client = sp.Popen(cmd, cwd=REPO, env=dict(ENV, TOKENFLOW_WORKLOAD=str(workload_path),
                                           TOKENFLOW_BENCHMARK_OVERLAY=str(session / "environment/bench_serving.py")),
                              stdout=client_log, stderr=sp.STDOUT, start_new_session=True)
            while client.poll() is None:
                if server.poll() is not None:
                    raise RuntimeError(f"Server exited {server.returncode}")
                elapsed = time.monotonic() - begin
                if elapsed > 420:
                    raise TimeoutError("Benchmark exceeded 420 s")
                mem = psutil.virtual_memory()
                gpu_row = gpu()
                rss = 0
                for proc in [psutil.Process(server.pid), *psutil.Process(server.pid).children(recursive=True)]:
                    try:
                        rss += proc.memory_info().rss
                    except psutil.NoSuchProcess:
                        pass
                writer.writerow([elapsed, now(), *gpu_row, psutil.cpu_percent(),
                                 mem.available / 2**20, mem.used / 2**20, rss / 2**20])
                resource_log.flush()
                collect_metrics(metrics_log, elapsed)
                if mem.available < 1024**3 or (gpu_row[3].isdigit() and int(gpu_row[3]) >= 87):
                    raise RuntimeError("Resource safety threshold reached")
                time.sleep(1)
            if server.poll() is None:
                collect_metrics(metrics_log, time.monotonic() - begin)
        record["client_exit"] = client.returncode
        if client.returncode:
            raise RuntimeError(f"Client exited {client.returncode}")
        rows = jsonlines(run / "requests.jsonl")
        summary, = jsonlines(run / "summary.jsonl")
        plan = jsonlines(workload_path)
        if len(plan) != count or len(rows) != count or summary["completed"] != count:
            raise ValueError("Completion count mismatch")
        for i, (row, target) in enumerate(zip(rows, plan, strict=True)):
            if (not row["success"] or row["error"] or not row["generated_text"] or
                row["ttft"] <= 0 or row["output_len"] != target["output_len"] or
                row["prompt_len"] != target["input_len"]):
                raise ValueError(f"Invalid request {i}: output_len={row['output_len']} expected={target['output_len']}")
        record.update(valid=True, workload_sha256=hashlib.sha256(workload_path.read_bytes()).hexdigest(),
                      mean_ttft_ms=summary["mean_ttft_ms"], p99_ttft_ms=summary["p99_ttft_ms"],
                      output_tps=summary["output_throughput"], duration=summary["duration"])
    except Exception as exc:
        record["error"] = repr(exc)
    finally:
        if client is not None:
            stop(client)
            record["client_exit"] = client.returncode
        with server_log.open("rb") as source, (run / "server.log").open("wb") as out:
            source.seek(log_start)
            out.write(source.read())
        record["end"] = now()
        dump(run / "run.json", record)
        print(tag, "PASS" if record["valid"] else record.get("error"),
              record.get("duration"), flush=True)
    return record["valid"]


def group_runs(session, stage, group, workload_repeats):
    directory = session / "logs" / stage / group
    directory.mkdir(parents=True, exist_ok=False)
    config = json.loads((session / "configs" / f"{group}.yaml").read_text())
    cmd = [str(PYTHON.parent / "sglang"), "serve", "--model-path", str(MODEL),
           "--host", "127.0.0.1", "--port", str(PORT), *COMMON["server"], *config["server"]]
    launch = dict(cmd=cmd, overrides=config["env"], start=now(), before_gpu=gpu(),
                  before_host_available=psutil.virtual_memory().available)
    processes = gpu_compute_processes()
    launch["before_gpu_compute_processes"] = processes.stdout.strip()
    launch["before_gpu_compute_query_exit"] = processes.returncode
    if processes.returncode == 0 and processes.stdout.strip():
        dump(directory / "server.json", launch)
        raise RuntimeError("Another GPU compute process was reported before launch")
    if port_open():
        raise RuntimeError("Port already occupied")
    dump(directory / "server.json", launch)
    passed = []
    with (directory / "server.log").open("wb") as log:
        server = sp.Popen(cmd, cwd=directory, env=dict(ENV, **config["env"]), stdout=log,
                          stderr=sp.STDOUT, start_new_session=True)
        try:
            wait_ready(server, directory)
            for workload, repeat in workload_repeats:
                if not run_bench(session, server, directory, group, workload, repeat):
                    break
                passed.append(workload)
        except Exception as exc:
            launch["error"] = repr(exc)
            print(stage, group, repr(exc), flush=True)
        finally:
            stop(server)
            time.sleep(2)
            launch.update(end=now(), exit=server.returncode, after_gpu=gpu(), port_released=not port_open())
            dump(directory / "server.json", launch)
    return passed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("session", type=Path)
    parser.add_argument("--stage", choices=("ramp", "formal", "all"), default="all")
    parser.add_argument("--group", choices=GROUPS, action="append")
    parser.add_argument("--workload", choices=COMMON["workloads"], action="append")
    parser.add_argument("--label", default="first")
    args = parser.parse_args()
    session = args.session.resolve()
    (session / "requests").mkdir(exist_ok=True)
    (session / "configs").mkdir(exist_ok=True)
    for config in CONFIGS.glob("*.yaml"):
        dest = session / "configs" / config.name
        if not dest.exists():
            dest.write_bytes(config.read_bytes())
        elif config.name == "common.yaml" and config.read_bytes() != dest.read_bytes():
            raise RuntimeError("Common config differs from the recorded session")
    upstream_path = REPO / "python/sglang/bench_serving.py"
    upstream = upstream_path.read_text()
    old = 'path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")'
    new = 'path.with_name(f".{path.stem}.{uuid.uuid4().hex}.tmp{path.suffix}")'
    if "_serialize_request_outputs(temp_path, outputs, suffix=path.suffix)" in upstream:
        corrected = upstream
    elif upstream.count(old) == 1:
        corrected = upstream.replace(old, new)
    else:
        raise RuntimeError("Check the upstream serializer before applying this compatibility fix")
    target = session / "environment/bench_serving.py"
    target.parent.mkdir(exist_ok=True)
    if target.exists() and target.read_text() != corrected:
        raise RuntimeError("Recorded benchmark overlay differs")
    if not target.exists():
        target.write_text(corrected)
        (session / "environment/benchmark-serializer.diff").write_text(
            "".join(difflib.unified_diff(upstream.splitlines(True), corrected.splitlines(True),
                                        str(upstream_path), str(target))))
    groups = args.group or GROUPS
    ramp = ["smoke", "ramp1", "ramp2", "ramp3", "short", "long", "poisson1", "poisson2", "poisson4", "speed25", "speed30"]
    ramp_pass = {g: [] for g in groups}
    if args.stage in ("ramp", "all"):
        for group in groups:
            ramp_pass[group] = group_runs(session, args.label + "-ramp", group,
                                         [(w, 0) for w in (args.workload or ramp)])
    if args.stage in ("formal", "all"):
        if args.stage == "all":
            workloads = [w for w in (args.workload or ramp) if w != "smoke"
                         and all(w in ramp_pass[group] for group in groups)]
        else:
            workloads = args.workload or ["short"]
        if not workloads:
            raise SystemExit("No shared stable workload selected")
        formal_pass = {}
        for group in groups:
            formal_pass[group] = group_runs(session, args.label + "-formal", group,
                                          [(w, repeat) for w in workloads for repeat in (1, 2, 3)])
        with (session / f"{args.label}-formal-matrix.json").open("x") as file:
            json.dump(formal_pass, file, indent=2)
    if args.stage in ("ramp", "all"):
        with (session / f"{args.label}-matrix.json").open("x") as file:
            json.dump(ramp_pass, file, indent=2)


if __name__ == "__main__":
    main()
