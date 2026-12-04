"""Replay immutable request fixtures and retain SSE token timestamps."""
import argparse
import asyncio
import hashlib
import math
import re
import json
from pathlib import Path
import time

import aiohttp
import numpy as np


async def request(session, url, row, origin, records, on_token=None):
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
                if on_token is not None:
                    on_token(row["rid"], n)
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


def fingerprint(rows, compression):
    schedule = [(r["rid"], r["arrival_offset_s"], len(r["input_ids"]),
                 r["output_len"], r["output_speed"]) for r in rows]
    return hashlib.sha256(json.dumps([compression,schedule],separators=(",",":")).encode()).hexdigest()


async def sample_queues(client, base, origin, cadence, finish, output):
    patterns = {key:re.compile(r"^sglang:" + name + r"(?:[{].*?[}])? +([^ ]+)$",re.M)
                for key,name in (("waiting","num_queue_reqs"),("running","num_running_reqs"))}
    with output.open("x") as out:
        while True:
            try:
                async with client.get(base+"/metrics",timeout=2) as response:
                    response.raise_for_status()
                    body=await response.text()
                values={}
                for key,pat in patterns.items():
                    matches=pat.findall(body)
                    if matches:
                        values[key]=sum(map(float,matches))
                if len(values)==2:
                    out.write(json.dumps(dict(t=time.monotonic()-origin,**values))+"\n")
                    out.flush()
            except (aiohttp.ClientError, asyncio.TimeoutError):
                pass
            if finish.is_set():
                break
            try:
                await asyncio.wait_for(finish.wait(),cadence)
            except asyncio.TimeoutError:
                pass


async def replay(fixtures, output, base, speed, tag, compression=1., cadence=0.):

    rows = [json.loads(line) for line in fixtures.read_text().splitlines() if line]
    if not math.isfinite(compression) or compression<=0:
        raise ValueError("compression must be finite and positive")
    offsets=[r["arrival_offset_s"] for r in rows]
    if not rows or any(not math.isfinite(x) or x<0 for x in offsets) or offsets!=sorted(offsets):
        raise ValueError("fixture offsets must be nonempty and nondecreasing")
    if len({r["rid"] for r in rows})!=len(rows):
        raise ValueError("repeated request ID")
    signature=fingerprint(rows,compression)
    rows=[dict(r,arrival_offset_s=r["arrival_offset_s"]/compression) for r in rows]
    timeout = aiohttp.ClientTimeout(total=1200)
    async with aiohttp.ClientSession(timeout=timeout, connector=aiohttp.TCPConnector(limit=0)) as client:
        async with client.post(base + "/flush_cache", params={"timeout": 30}) as res:
            if res.status != 200:
                raise RuntimeError(f"Cache flush failed ({res.status}): {await res.text()}")
        with (output / "requests.jsonl").open("x") as file:
            origin = time.perf_counter()
            finish=asyncio.Event()
            sampling=asyncio.create_task(sample_queues(client, base, origin, cadence, finish, output/"queue.jsonl")) if cadence else None
            try:
                results = await asyncio.gather(*(request(client, base + "/generate", row, origin, file) for row in rows))
                duration = time.perf_counter() - origin
            finally:
                finish.set()
                if sampling:
                    await sampling
    good = [r for r in results if r["success"]]
    ttft = [r["ttft"] for r in good]
    itls = [v for r in good for v in r["itl"]]
    summary = dict(tag=tag, compression=compression, schedule_sha256=signature,
                   fixture_sha256=hashlib.sha256(fixtures.read_bytes()).hexdigest(), completed=len(good), num_prompts=len(rows), duration=duration, origin=origin,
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
    parser.add_argument("--compression",type=float,default=1.)
    parser.add_argument("--queue-cadence",type=float,default=0.)
    args = parser.parse_args()
    if not math.isfinite(args.queue_cadence) or args.queue_cadence<0:
        parser.error("queue cadence must be nonnegative")
    asyncio.run(replay(args.fixture, args.output, args.url, args.speed, args.tag,args.compression,args.queue_cadence))
