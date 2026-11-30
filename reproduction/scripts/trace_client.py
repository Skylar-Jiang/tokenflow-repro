"""Tracing client: replays the same workload as bench_paper.py (same seed / length sampler / ShareGPT
prompts / arrival process) against /generate with streaming, and records for every request
  - arrival (send) time, every streamed chunk's receive time and cumulative completion_tokens,
  - meta_info.total_retractions (incremented by SGLang/TokenFlow on each preemption = reset_for_retract),
  - meta_info.cached_tokens (prefix tokens reused at the latest (re-)prefill: GPU radix hit + host load-back).
Output: requests.jsonl compatible with analyze_runs.py (start_time/send_time/ttft/itl/...) + trace fields.
"""
import argparse
import asyncio
import json
import os
import sys
import time

import aiohttp
import numpy as np


def build_requests(args):
    import random

    random.seed(args.seed)
    np.random.seed(args.seed)
    if os.environ.get("TF_LEN_DIST", "paper_normal") == "paper_normal":
        sys.path.insert(0, os.path.dirname(__file__))
        import bench_paper  # noqa
        import sglang.benchmark.datasets.common as common
        import sglang.benchmark.datasets.random as rnd

        common.compute_random_lens = bench_paper._paper_normal_lens
        rnd.compute_random_lens = bench_paper._paper_normal_lens
    from transformers import AutoTokenizer
    from sglang.benchmark.datasets.random import sample_random_requests

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    rows = sample_random_requests(input_len=args.input_len, output_len=args.output_len, num_prompts=args.num_prompts,
                                  range_ratio=args.range_ratio, tokenizer=tok, dataset_path=args.dataset_path)
    if args.request_rate == float("inf"):
        delays = np.zeros(len(rows))
    else:
        delays = np.cumsum(np.random.exponential(1.0 / args.request_rate, size=len(rows)))
        delays -= delays[0]
    speeds = [args.output_speed] * len(rows)
    if args.mixed_speeds:  # e.g. "15:0.4,20:0.6" (Fig.19)
        pairs = [(float(a), float(b)) for a, b in (x.split(":") for x in args.mixed_speeds.split(","))]
        rng = np.random.default_rng(args.seed + 7)
        speeds = list(rng.choice([p[0] for p in pairs], size=len(rows), p=[p[1] for p in pairs]))
    return rows, delays, speeds


async def one(session, url, row, delay, speed, t_bench, idx):
    await asyncio.sleep(delay)
    payload = {"text": row.prompt, "stream": True,
               "sampling_params": {"temperature": 0.0, "max_new_tokens": row.output_len, "ignore_eos": True,
                                   "output_speed": float(speed)}}
    rec = dict(idx=idx, prompt_len=row.prompt_len, target_output_len=row.output_len, output_speed=float(speed),
               send_time=delay, success=False, chunks=[], retractions=[], cached_tokens=[])
    st = time.perf_counter()
    rec["start_time"] = st
    try:
        async with session.post(url, json=payload) as resp:
            async for raw in resp.content:
                line = raw.strip()
                if not line or not line.startswith(b"data:"):
                    continue
                body = line[5:].strip()
                if body == b"[DONE]":
                    break
                d = json.loads(body)
                now = time.perf_counter()
                m = d.get("meta_info", {})
                n = m.get("completion_tokens", 0)
                if rec["chunks"] and n == rec["chunks"][-1][1]:
                    continue
                rec["chunks"].append((now, n))
                rec["retractions"].append(m.get("total_retractions", 0))
                rec["cached_tokens"].append(m.get("cached_tokens", 0))
        rec["success"] = bool(rec["chunks"])
    except Exception as e:  # noqa
        rec["error"] = repr(e)
    # analyzer-compatible fields: spread multi-token chunks evenly (as bench_serving does)
    if rec["chunks"]:
        t_first, n_first = rec["chunks"][0]
        rec["ttft"] = t_first - st
        itl, prev_t, prev_n = [], t_first, n_first
        itl += [0.0] * (n_first - 1)
        for t, n in rec["chunks"][1:]:
            k = n - prev_n
            itl += [(t - prev_t) / k] * k
            prev_t, prev_n = t, n
        rec["itl"] = itl
        rec["output_len"] = rec["chunks"][-1][1]
        rec["latency"] = rec["chunks"][-1][0] - st
    return rec


async def main_async(args):
    rows, delays, speeds = build_requests(args)
    url = f"http://{args.host}:{args.port}/generate"
    timeout = aiohttp.ClientTimeout(total=6 * 3600)
    async with aiohttp.ClientSession(timeout=timeout, read_bufsize=10 * 2**20) as s:
        t_bench = time.perf_counter()
        recs = await asyncio.gather(*[one(s, url, r, d, sp, t_bench, i)
                                      for i, (r, d, sp) in enumerate(zip(rows, delays, speeds))])
    with open(args.out, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    ok = sum(r["success"] for r in recs)
    pre = sum(max(r["retractions"] or [0]) for r in recs)
    print(f"trace done: {ok}/{len(recs)} ok, total preemptions(retractions)={pre}, out={args.out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=31000)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--dataset-path", required=True)
    ap.add_argument("--num-prompts", type=int, required=True)
    ap.add_argument("--input-len", type=int, required=True)
    ap.add_argument("--output-len", type=int, required=True)
    ap.add_argument("--range-ratio", type=float, default=0.2)
    ap.add_argument("--request-rate", type=float, default=float("inf"))
    ap.add_argument("--output-speed", type=float, default=20)
    ap.add_argument("--mixed-speeds", default=None)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", required=True)
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
