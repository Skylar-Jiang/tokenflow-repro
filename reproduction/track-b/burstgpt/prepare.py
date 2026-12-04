"""Freeze a BurstGPT window as token IDs for an explicitly chosen tokenizer."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
from random import Random


def freeze(args):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=args.offline)
    special = set(tok.all_special_ids)
    vocabulary = sorted(set(tok.get_vocab().values()) - special)
    if not vocabulary:
        raise ValueError("empty usable vocabulary")
    rng = Random(args.seed)
    rows=[]
    with args.trace.open(newline="",encoding="utf-8-sig") as stream:
        for sequence, row in enumerate(csv.DictReader(stream)):
            t=float(row["Timestamp"])
            if not math.isfinite(t):
                raise ValueError(f"invalid timestamp in row {sequence}")
            if not args.start <= t < args.start+args.window:
                continue
            n,m=int(row["Request tokens"]),int(row["Response tokens"])
            if n<=0 or m<=0:
                continue
            rows.append((t,sequence,n,m))
    rows.sort(key=lambda row:row[:2])
    window_count = len(rows)
    if args.limit is not None:
        rows=rows[:args.limit]
    if not rows:
        raise ValueError("no completed requests in selected window")
    if any(n+m>args.context_limit for _,_,n,m in rows):
        raise ValueError("prompt plus output exceeds declared context limit")
    with args.output.open("x") as stream:
        for t,sequence,n,m in rows:
            ids=[rng.choice(vocabulary) for _ in range(n)]
            stream.write(json.dumps(dict(rid=f"burst-{sequence}",input_ids=ids,output_len=m,
                arrival_offset_s=t-args.start,output_speed=args.speed),separators=(",",":"))+"\n")
    digest=hashlib.sha256(args.output.read_bytes()).hexdigest()
    manifest=dict(sha256=digest,tokenizer=args.tokenizer,seed=args.seed,requests=len(rows),
                  eligible_requests=window_count, start=args.start,window=args.window,
                  speed=args.speed, order="timestamp then source order",
                  prompt_source="synthetic IDs from tokenizer vocabulary")
    args.output.with_suffix(".manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("trace",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--tokenizer",required=True)
    p.add_argument("--start",type=float,required=True)
    p.add_argument("--window",type=float,required=True)
    p.add_argument("--limit",type=int)
    p.add_argument("--context-limit",type=int,required=True)
    p.add_argument("--speed",type=float,default=20)
    p.add_argument("--seed",type=int,default=20261205)
    p.add_argument("--offline",action="store_true")
    args=p.parse_args()
    if not all(math.isfinite(x) and x>0 for x in (args.window,args.speed,args.context_limit)):
        p.error("window, speed and context limit must be positive")
    if args.limit is not None and args.limit<=0:
        p.error("limit must be positive")
    freeze(args)
