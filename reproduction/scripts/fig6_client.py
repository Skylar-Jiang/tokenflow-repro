"""Fig. 6-style controlled client (Track A, P0 mechanism check).

Sends phases of requests with exact prompt/output lengths (random token ids, fixed seed, no shared prefix),
streams every token from /generate and records per-chunk receive times, total_retractions and cached_tokens.
The workload fingerprint (SHA256 over prompts, output lengths, arrival offsets, speeds) is written to meta.

Phase spec: "N@T:IN/OUT" separated by commas, e.g. "8@0:512/1200,8@12:512/400"
  -> 8 requests at t=0 s (512 prompt tokens, 1200 output tokens), 8 requests at t=12 s.
"""
import argparse
import asyncio
import hashlib
import json
import time

import aiohttp
import numpy as np


def build(spec, seed, speed, vocab_lo=1000, vocab_hi=120000):
    rng = np.random.default_rng(seed)
    reqs = []
    for ph_idx, ph in enumerate(spec.split(",")):
        n_at, lens = ph.split(":")
        n, t = n_at.split("@")
        inp, out = lens.split("/")
        for _ in range(int(n)):
            ids = rng.integers(vocab_lo, vocab_hi, size=int(inp)).tolist()
            reqs.append(dict(phase=ph_idx, delay=float(t), input_ids=ids, output_len=int(out), speed=float(speed)))
    h = hashlib.sha256(json.dumps([(r["input_ids"], r["output_len"], r["delay"], r["speed"]) for r in reqs]).encode())
    return reqs, h.hexdigest()


async def one(session, url, idx, r, t0):
    await asyncio.sleep(max(0.0, t0 + r["delay"] - time.perf_counter()))
    payload = {"input_ids": r["input_ids"], "stream": True, "rid": f"fig6-{idx:03d}",
               "sampling_params": {"temperature": 0.0, "max_new_tokens": r["output_len"], "ignore_eos": True,
                                   "output_speed": r["speed"]}}
    rec = dict(idx=idx, rid=payload["rid"], phase=r["phase"], prompt_len=len(r["input_ids"]),
               target_output_len=r["output_len"], output_speed=r["speed"], send_offset=r["delay"],
               success=False, chunks=[], retractions=[], cached_tokens=[])
    rec["start_time"] = time.perf_counter()
    last_ids = None
    try:
        async with session.post(url, json=payload) as resp:
            async for raw in resp.content:
                line = raw.strip()
                if not line.startswith(b"data:"):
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
                if "output_ids" in d:          # non-incremental streaming: every chunk carries all ids so far
                    last_ids = d["output_ids"]
        rec["success"] = bool(rec["chunks"]) and rec["chunks"][-1][1] == r["output_len"]
        rec["output_ids"] = last_ids   # greedy decoding -> output-consistency check against an unpreempted reference
    except Exception as e:  # noqa
        rec["error"] = repr(e)
    return rec


async def main_async(a):
    reqs, fp = build(a.phases, a.seed, a.output_speed)
    url = f"http://{a.host}:{a.port}/generate"
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=3600), read_bufsize=10 * 2**20) as s:
        t0 = time.perf_counter() + 0.5
        recs = await asyncio.gather(*[one(s, url, i, r, t0) for i, r in enumerate(reqs)])
    with open(a.out, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    meta = dict(phases=a.phases, seed=a.seed, output_speed=a.output_speed, fingerprint=fp, t0=t0,
                n=len(reqs), ok=sum(r["success"] for r in recs))
    with open(a.out.replace(".jsonl", ".meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"fig6 client: {meta['ok']}/{meta['n']} ok, fingerprint {fp[:16]}, "
          f"retractions={sum(max(r['retractions'] or [0]) for r in recs)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=31000)
    ap.add_argument("--phases", default="8@0:512/1200,8@12:512/400")
    ap.add_argument("--output-speed", type=float, default=20)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--out", required=True)
    asyncio.run(main_async(ap.parse_args()))
