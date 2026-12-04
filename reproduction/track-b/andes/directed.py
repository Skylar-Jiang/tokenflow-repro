"""Trigger a high-urgency arrival after all incumbents have buffered tokens."""
import argparse
import asyncio
import json
from pathlib import Path
from random import Random
import sys
import time

import aiohttp

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"burstgpt"))
from replay import request


async def run(args):
    output=args.output
    output.mkdir()
    rng=Random(20261205)
    rows=[dict(rid=f"warm-{i}",input_ids=[rng.randrange(1000,8000) for _ in range(1024)],
               output_len=1000,arrival_offset_s=0,output_speed=20) for i in range(4)]
    late=dict(rid="urgent",input_ids=[rng.randrange(1000,8000) for _ in range(128)],
              output_len=128,arrival_offset_s=0,output_speed=20)
    if args.priority:
        for row in rows:
            row["priority"]=0
        late["priority"]=args.priority
    trigger=asyncio.Event()
    progress={}
    def observe(rid,n):
        progress[rid]=n
        if len(progress)==len(rows) and min(progress.values())>=args.trigger:
            trigger.set()
    async with aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=90)) as session:
        async with session.post(args.url+"/flush_cache",params={"timeout":30}) as response:
            response.raise_for_status()
        with (output/"requests.jsonl").open("x") as stream:
            origin=time.monotonic()
            warm=[asyncio.create_task(request(session,args.url+"/generate",row,origin,stream,observe))
                  for row in rows]
            await asyncio.wait_for(trigger.wait(),45)
            late["arrival_offset_s"]=time.monotonic()-origin
            (output/"trigger.json").write_text(json.dumps(dict(progress=progress,offset_s=late["arrival_offset_s"])))
            complete=await asyncio.gather(*warm,request(session,args.url+"/generate",late,origin,stream))
    assert all(row["success"] for row in complete),complete
    (output/"summary.json").write_text(json.dumps(dict(completed=len(complete),origin=origin,
        duration=time.monotonic()-origin, trigger_tokens=args.trigger))+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("url")
    p.add_argument("output",type=Path)
    p.add_argument("--trigger",type=int,default=650)
    p.add_argument("--priority",type=int,default=0)
    asyncio.run(run(p.parse_args()))
