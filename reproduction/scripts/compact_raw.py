"""Make Git-friendly copies of raw run directories.
- requests.jsonl  -> requests.compact.jsonl.gz  (all timing fields; generated_text dropped)
- summary.jsonl   -> summary.compact.json       (aggregate metrics only; per-request detail arrays dropped)
Full originals are kept outside Git (path recorded in reproduction/results/RAW_DATA_LOCATION.md with SHA256).
Usage: compact_raw.py SRC_RAW_DIR DST_RAW_DIR
"""
import gzip
import json
import shutil
import sys
from pathlib import Path

DROP_REQ = {"generated_text", "text", "output_ids"}
DROP_SUM = {"generated_texts", "itls", "ttfts", "input_lens", "output_lens", "send_times", "errors", "server_info"}
SMALL = {"meta.json", "monitor.csv", "bench.log", "warmup.log", "server.log.gz", "candidate_map.jsonl.gz",
         "gpu_foreign.log", "flush_cache.txt", "gpustat_before.txt", "gpustat_after.txt", "free_before.txt",
         "external_server_dir.txt", "DONE", "server_args.txt", "started", "healthy"}

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
for d in sorted(p for p in src.rglob("*") if p.is_dir()):
    rel = d.relative_to(src)
    files = {f.name for f in d.iterdir() if f.is_file()}
    if not files:
        continue
    out = dst / rel
    out.mkdir(parents=True, exist_ok=True)
    for name in files & SMALL:
        shutil.copy2(d / name, out / name)
    if "trace.jsonl" in " ".join(files):
        for f in d.glob("trace.jsonl*"):
            with open(f, "rb") as fi, gzip.open(out / (f.name + ".gz"), "wb") as fo:
                shutil.copyfileobj(fi, fo)
    if "requests.jsonl" in files:
        with open(d / "requests.jsonl", encoding="utf-8") as fi, gzip.open(out / "requests.compact.jsonl.gz", "wt") as fo:
            for line in fi:
                if line.strip():
                    r = json.loads(line)
                    fo.write(json.dumps({k: v for k, v in r.items() if k not in DROP_REQ}) + "\n")
    if "summary.jsonl" in files and (d / "summary.jsonl").read_text(encoding="utf-8").strip():
        s = json.loads((d / "summary.jsonl").read_text(encoding="utf-8").strip().splitlines()[-1])
        (out / "summary.compact.json").write_text(json.dumps({k: v for k, v in s.items() if k not in DROP_SUM}, indent=1))
print("compacted", src, "->", dst)
