"""Replay immutable request fixtures and retain SSE token timestamps."""
import argparse
import asyncio
import json
from pathlib import Path
import time

import aiohttp
import numpy as np


async def request(session, url, row, origin, records):
    target = origin + row["arrival_offset_s"]
    await asyncio.sleep(max(0.0, target - time.perf_counter()))
    start = time.perf_counter()
    record = dict(rid=row["rid"], send_time=row["arrival_offset_s"], start_time=start,
                  actual_send_offset_s=start-origin, schedule_lag_s=start-target,
                  prompt_len=len(row["input_ids"]), target_output_len=row["output_len"],
                  output_speed=row["output_speed"], chunks=[], retractions=[],
                  cached_tokens=[], itl=[], ttft=0.0, output_len=0, success=False)
    payload = dict(rid=row["rid"], input_ids=row["input_ids"], stream=True,
                   sampling_params=dict(temperature=0, ignore_eos=True,
                                        max_new_tokens=row["output_len"], output_speed=row["output_speed"]))
    if "priority" in row:
        payload["priority"] = row["priority"]
        record["priority"] = row["priority"]
    done, finish = False, None
    try:
        async with session.post(url, json=payload) as response:
            response.raise_for_status()
            async for raw in response.content:
                if not raw.startswith(b"data:"):
                    continue
                body = raw[5:].strip()
                if body == b"[DONE]":
                    done = True
                    break
                obj = json.loads(body)
                if "error" in obj:
                    raise ValueError(str(obj["error"]))
                meta = obj.get("meta_info", {})
                if meta.get("finish_reason") is not None:
                    finish = meta["finish_reason"]
                n = meta.get("completion_tokens", 0)
                if n <= record["output_len"]:
                    continue
                when = time.perf_counter()
                gap = n - record["output_len"]
                if record["chunks"]:
                    diff = when - record["chunks"][-1][0]
                    record["itl"].extend([diff / gap] * gap)
                else:
                    record["ttft"] = when - start
                    record["itl"].extend([0.0] * (gap - 1))
                record["chunks"].append([when, n])
                record["retractions"].append(meta.get("total_retractions", 0))
                record["cached_tokens"].append(meta.get("cached_tokens", 0))
                record["output_len"] = n
                if meta.get("prompt_tokens") != record["prompt_len"]:
                    raise ValueError(f"Server prompt length {meta.get('prompt_tokens')} != fixture {record['prompt_len']}")
        record["success"] = done and record["output_len"] == row["output_len"] and bool(record["chunks"])
        if not record["success"]:
            record["error"] = f"Incomplete stream: done={done}, tokens={record['output_len']}, finish={finish}"
    except Exception as error:
        record["error"] = repr(error)
    record["latency"] = time.perf_counter() - start
    records.write(json.dumps(record) + "\n")
    records.flush()
    return record


async def replay(fixtures, output, base, speed, tag):
    rows = [json.loads(line) for line in fixtures.read_text().splitlines() if line]
    timeout = aiohttp.ClientTimeout(total=1200)
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=0)) as client:
        async with client.post(base + "/flush_cache", params={"timeout": 30}) as res:
            if res.status != 200:
                raise RuntimeError(f"Cache flush failed ({res.status}): {await res.text()}")
        with (output / "requests.jsonl").open("x") as file:
            origin = time.perf_counter()
            results = await asyncio.gather(*(request(client, base + "/generate", row, origin, file) for row in rows))
            duration = time.perf_counter() - origin
    good = [r for r in results if r["success"]]
    ttft = [r["ttft"] for r in good]
    itls = [v for r in good for v in r["itl"]]
    summary = dict(tag=tag, completed=len(good), num_prompts=len(rows), duration=duration, origin=origin,
                   output_speed=speed, output_throughput=sum(r["output_len"] for r in good)/duration,
                   mean_ttft_ms=1000*float(np.mean(ttft)) if ttft else None,
                   p99_ttft_ms=1000*float(np.quantile(ttft,.99)) if ttft else None,
                   mean_itl_ms=1000*float(np.mean(itls)) if itls else None,
                   p99_itl_ms=1000*float(np.quantile(itls,.99)) if itls else None)
    (output / "summary.jsonl").write_text(json.dumps(summary) + "\n")
    print(json.dumps(summary), flush=True)
    if len(good) != len(rows):
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("fixture", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("url")
    parser.add_argument("tag")
    parser.add_argument("--speed", type=float, default=20)
    args = parser.parse_args()
    asyncio.run(replay(args.fixture, args.output, args.url, args.speed, args.tag))
