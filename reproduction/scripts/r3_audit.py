"""Round-3 data audit: validity, code version, configuration and raw-data checksums of every run.

For every run directory <RAW>/<job dir>/<run id>/ (meta.json present):
  finished (DONE), requests ok / total, host, GPU, KV pool (max_total_tokens), script snapshot commit (src_commit),
  Python tree of the server (PYTHONPATH in the server's server_env.txt, e.g. tffix_a6891546a / official TokenFlow),
  server crash markers ("Scheduler hit an exception", "memory leak detected", AssertionError) in the run's own
  server.log and in its external server's log, SHA-256 of requests.jsonl and meta.json.
Outputs (OUT_DIR): r3_audit_runs.csv, r3_audit_summary.md (per job directory), r3_raw_sha256.txt (sha256sum format,
paths relative to RAW).
Usage: python r3_audit.py RAW OUT_DIR [--dirs r3_p1c,r3_t2fix3,...]   (default: every r3_* directory)
"""
import argparse
import gzip
import hashlib
import json
import re
from pathlib import Path

import pandas as pd

CRASH = re.compile(rb"Scheduler hit an exception|memory leak detected|AssertionError")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def read_log(p):
    if not p.exists():
        return b""
    return gzip.open(p).read() if p.suffix == ".gz" else p.read_bytes()


def server_dir(run, job):
    p = run / "external_server_dir.txt"
    if p.exists():
        return job / "_servers" / Path(p.read_text().strip()).name
    return None


def tree_of(sd, run):
    for p in ([sd / "server_env.txt"] if sd else []) + [run / "server_env.txt"]:
        if p.exists():
            m = re.search(r"PYTHONPATH=(\S+)", p.read_text(errors="replace"))
            if m:
                parts = [x for x in m.group(1).split(":") if x]
                names = [Path(x).parent.name if Path(x).name == "python" else Path(x).name for x in parts]
                return ",".join(names)
    return ""


def fig6_rows(job, run, m, raw, sums):
    sd = run / "server"
    crash = bool(CRASH.search(read_log(sd / "server.log")) or CRASH.search(read_log(sd / "server.log.gz")))
    sums.append(f"{sha(run / 'meta.json')}  {(run / 'meta.json').relative_to(raw).as_posix()}")
    out = []
    for req in sorted(run.glob("requests_r*.jsonl")):
        recs = [json.loads(l) for l in req.read_text(encoding="utf-8").splitlines() if l.strip()]
        ok = sum(bool(r.get("success", r.get("error") in (None, ""))) for r in recs)
        sums.append(f"{sha(req)}  {req.relative_to(raw).as_posix()}")
        out.append(dict(job=job.name, run=f"{run.name}/{req.stem}", system=m.get("system"), tag=m.get("cap"),
                        workload="fig6_" + str(m.get("cap")), rep=int(req.stem.split("_r")[-1]), host=m.get("host"),
                        gpu="", kv_pool=m.get("max_total_tokens"), snapshot="", tree=tree_of(sd, run),
                        done=(run / "DONE").exists(), requests=len(recs), ok=ok, server_crash=crash,
                        server=f"{run.name}/server"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("raw")
    ap.add_argument("out")
    ap.add_argument("--dirs", default=None)
    a = ap.parse_args()
    raw, out = Path(a.raw), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [raw / d for d in a.dirs.split(",")] if a.dirs else sorted(p for p in raw.glob("r3_*") if p.is_dir())
    rows, sums = [], []
    for job in jobs:
        crash_cache = {}
        for meta_p in sorted(job.glob("*/meta.json")):
            run = meta_p.parent
            m = json.loads(meta_p.read_text())
            if "cap" in m:  # Fig. 6 harness: one directory per cap x system, requests_r<k>.jsonl per rep
                rows.extend(fig6_rows(job, run, m, raw, sums))
                continue
            req = run / "requests.jsonl"
            n = ok = 0
            if req.exists():
                for line in req.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        n += 1
                        ok += bool(json.loads(line).get("success"))
                sums.append(f"{sha(req)}  {req.relative_to(raw).as_posix()}")
            sums.append(f"{sha(meta_p)}  {meta_p.relative_to(raw).as_posix()}")
            sd = server_dir(run, job)
            key = str(sd)
            if key not in crash_cache:
                crash_cache[key] = bool(sd and (CRASH.search(read_log(sd / "server.log")) or
                                                CRASH.search(read_log(sd / "server.log.gz"))))
            own = bool(CRASH.search(read_log(run / "server.log")))
            rows.append(dict(job=job.name, run=run.name, system=m.get("system"), tag=m.get("extra_tag") or "",
                             workload=m.get("workload"), rep=m.get("rep"), host=m.get("gpu_host"),
                             gpu=m.get("gpu_name"), kv_pool=m.get("max_total_tokens"),
                             snapshot=m.get("src_commit"), tree=tree_of(sd, run), done=(run / "DONE").exists(),
                             requests=n, ok=ok, server_crash=crash_cache[key] or own,
                             server=sd.name if sd else ""))
    df = pd.DataFrame(rows)
    df.to_csv(out / "r3_audit_runs.csv", index=False)
    (out / "r3_raw_sha256.txt").write_text("\n".join(sums) + "\n")
    g = df.groupby("job")
    summ = pd.DataFrame(dict(
        runs=g.size(), done=g.done.sum(), not_done=g.done.apply(lambda s: int((~s).sum())),
        requests_failed=g.apply(lambda x: int((x.requests - x.ok).sum())),
        runs_on_crashed_server=g.server_crash.sum(),
        hosts=g.host.agg(lambda h: ",".join(sorted(set(map(str, h))))),
        kv_pools=g.kv_pool.agg(lambda h: ",".join(sorted(set(map(str, h))))),
        trees=g.tree.agg(lambda h: ",".join(sorted(set(t for t in h if t)))),
        snapshots=g.snapshot.agg(lambda h: ",".join(sorted(set(map(str, h)))))))
    with open(out / "r3_audit_summary.md", "w", encoding="utf-8") as f:
        f.write(summ.reset_index().to_markdown(index=False))
        bad = df[(~df.done) | df.server_crash | (df.ok < df.requests)]
        f.write("\n\n### Runs not finished, with failed requests, or on a server that crashed\n\n")
        f.write(bad[["job", "run", "done", "requests", "ok", "server_crash", "server", "tree"]].to_markdown(index=False))
    print(summ.to_string())


if __name__ == "__main__":
    main()
