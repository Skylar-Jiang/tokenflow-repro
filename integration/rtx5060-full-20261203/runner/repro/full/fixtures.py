"""Build frozen §7 fixture files with the teammate's length sampler."""
import csv
import hashlib
import json
from pathlib import Path
import random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "reproduction/scripts"))
from bench_paper import _paper_normal_lens

WORKLOADS = {
    "smoke": (8, 128, 128, None, 20), "short": (60, 512, 1024, None, 20),
    "long": (80, 1024, 2048, None, 20),
    "poisson2": (200, 512, 1024, 2, 20), "poisson4": (200, 512, 1024, 4, 20),
    "speed25": (60, 512, 1024, None, 25), "speed30": (60, 512, 1024, None, 30),
    "mixed": (60, 512, 1024, None, 20),
    "stress": (60, 512, 1024, None, 20),
}


def ids(rng, vocab, count):
    start = int(rng.integers(0, vocab))
    return [(start + pos) % vocab for pos in range(count)]


def rows(name, count, prompt, output, rate, speed, tok, sharegpt):
    from sglang.benchmark.datasets import random as official

    official.compute_random_lens = _paper_normal_lens
    np.random.seed(2026)
    random.seed(2026)
    prompts = official.sample_random_requests(prompt, output, count, .2, tok,
                                             str(sharegpt), sharegpt.is_file(), False)
    offsets = [0.0] * count if rate is None else np.r_[0.0, np.cumsum(np.random.exponential(1/rate, count-1))]
    speeds = [speed] * count
    if name == "mixed":
        slots = np.random.default_rng(2033).permutation(count)[:24]
        for index in slots:
            speeds[index] = 15
    if len(prompts) != count:
        raise ValueError("Insufficient prompts")
    offsets = [.9 if index >= 16 else 0.0 for index in range(count)] if name == "stress" else offsets
    return [dict(rid=f"{name}-{idx:04}", input_ids=list(map(int, req.prompt)),
                 output_len=int(req.output_len), arrival_offset_s=float(at), output_speed=sp)
            for idx, (req, at, sp) in enumerate(zip(prompts, offsets, speeds, strict=True))]


def trace_rows(path, vocab):
    windows = {}
    with path.open(encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            stamp = float(row["Timestamp"])
            ins, outs = int(row["Request tokens"]), int(row["Response tokens"])
            if not 0 < ins or not 0 < outs:
                continue
            origin = int(stamp // 1200)*1200
            windows.setdefault(origin, []).append((stamp-origin, ins, outs))
    if len(windows)<3:
        raise ValueError("Trace is truncated or mixed up")
    interior = sorted(windows)[1:-1]
    start = next(t for t in interior if 100 <= len(windows[t]) <= 280
                 and max(i+o for _,i,o in windows[t]) <= 24500
                 and sum(o for _,_,o in windows[t]) <= 180000)
    rng = np.random.default_rng(3026)
    result = [dict(rid=f"trace-{idx:04}", input_ids=ids(rng,vocab,n), output_len=o,
                   arrival_offset_s=t, output_speed=20)
              for idx,(t,n,o) in enumerate(sorted(windows[start]))]
    return start, result


def write(path, data):
    payload = "".join(json.dumps(row, separators=(",", ":")) + "\n" for row in data)
    if path.exists():
        if path.read_text() != payload:
            raise ValueError(f"Fixture drift: {path}")
    else:
        with path.open("x") as file:
            file.write(payload)
    return dict(n=len(data), sha256=hashlib.sha256(payload.encode()).hexdigest(),
                input_avg=np.mean([len(r["input_ids"]) for r in data]).item(),
                output_avg=np.mean([r["output_len"] for r in data]).item(),
                last_arrival=max(r["arrival_offset_s"] for r in data))


def main(root):
    from transformers import AutoTokenizer

    dataset = root / "datasets/ShareGPT.json"
    path = root / "requests"
    path.mkdir(exist_ok=True)
    tok = AutoTokenizer.from_pretrained(ROOT.parent / "models/Qwen2.5-0.5B-Instruct",local_files_only=True)
    info = dict(seed=2026, normal_std_fraction=.1, normal_clip_fraction=.2,
                prompts="ShareGPT token IDs" if dataset.is_file() else "synthetic token IDs", fixtures={})
    for name, parameters in WORKLOADS.items():
        info["fixtures"][name] = write(path / (name + ".jsonl"), rows(name,*parameters,tok,dataset))
    data = root / "datasets/BurstGPT_1.csv"
    if data.is_file():
        origin, trace = trace_rows(data, tok.vocab_size)
        info["trace"] = dict(dataset="BurstGPT_1.csv", window_start_s=origin,
                             window_length_s=1200, prompts="synthetic token IDs at original trace counts",
                             window_selection="first complete 20 min window with 100–280 nonempty requests, max total tokens 24500/request, total outputs <=180000",)
        info["fixtures"]["trace"] = write(path / "trace.jsonl", trace)
        # Calibrate on the first 120 seconds before replaying the full window.
        pilot = [r.copy() for r in trace if r["arrival_offset_s"] < 120]
        if pilot:
            info["fixtures"]["trace-pilot"] = write(path / "trace-pilot.jsonl", pilot)
    (path / "manifest.json").write_text(json.dumps(info,indent=2)+"\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
