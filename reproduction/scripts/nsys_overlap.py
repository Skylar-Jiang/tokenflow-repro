"""Physical compute / KV-transfer overlap from an Nsight Systems SQLite export (TokenFlow §5 profiling).

Reads CUPTI_ACTIVITY_KIND_KERNEL and CUPTI_ACTIVITY_KIND_MEMCPY (GPU timestamps, ns) and classifies every activity:
  transfer-memcpy  : memcpy HtoD / DtoH (io backend "direct", pinned host <-> device)
  transfer-kernel  : kernels whose name matches KV I/O (sgl-kernel kvcacheio "transfer_kv_*", io backend "kernel")
  compute          : every other kernel (attention, GEMM, sampling, ...)
Reported (all physical GPU time, not CPU submission):
  * busy time of each class (union of intervals), bytes and achieved bandwidth of memcpys;
  * overlap of each transfer class / stream with compute = |union(transfer) ∩ union(compute)| / |union(transfer)|;
  * load-evict overlap = |union(H2D) ∩ union(D2H)|;
  * per-stream totals and top kernel names per stream (to check the classification);
  * a 100 ms timeline CSV (compute busy, H2D busy, D2H busy, transfer-kernel busy per stream).
CPU-side submission overlap (the code issuing loads on a side stream while the forward runs) is a different quantity:
it is visible as transfer intervals that start while compute is queued; only the GPU-time intersection above shows
whether the copy engine and SMs actually ran concurrently.
Usage: python nsys_overlap.py PROF.sqlite OUT_PREFIX
"""
import json
import re
import sqlite3
import sys
from collections import defaultdict

XFER = re.compile(r"hicache_transfer|transfer_kv|kvcacheio|transfer_page|io_kernel", re.I)   # sgl-kernel HiCache: hicache_transfer_all_layer / _per_layer


def union(iv):
    iv = sorted(iv)
    out = []
    for s, e in iv:
        if out and s <= out[-1][1]:
            if e > out[-1][1]:
                out[-1][1] = e
        else:
            out.append([s, e])
    return out


def length(u):
    return sum(e - s for s, e in u)


def inter(a, b):
    i = j = 0
    tot = 0
    while i < len(a) and j < len(b):
        s = max(a[i][0], b[j][0])
        e = min(a[i][1], b[j][1])
        if e > s:
            tot += e - s
        if a[i][1] < b[j][1]:
            i += 1
        else:
            j += 1
    return tot


def main():
    db, prefix = sys.argv[1], sys.argv[2]
    con = sqlite3.connect(db)
    names = dict(con.execute("SELECT id, value FROM StringIds"))
    tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'")}
    kern = con.execute("SELECT start, end, streamId, shortName, demangledName FROM CUPTI_ACTIVITY_KIND_KERNEL").fetchall() \
        if "CUPTI_ACTIVITY_KIND_KERNEL" in tables else []
    mem = con.execute("SELECT start, end, streamId, bytes, copyKind FROM CUPTI_ACTIVITY_KIND_MEMCPY").fetchall() \
        if "CUPTI_ACTIVITY_KIND_MEMCPY" in tables else []
    comp, xk = [], defaultdict(list)
    per_stream = defaultdict(lambda: dict(kernels=0, kernel_ns=0, memcpy=0, memcpy_ns=0, bytes=0))
    top = defaultdict(lambda: defaultdict(int))
    t_min = min([k[0] for k in kern] + [m[0] for m in mem]) if (kern or mem) else 0
    t_max = max([k[1] for k in kern] + [m[1] for m in mem]) if (kern or mem) else 0
    for s, e, st, sn, dn in kern:
        n = names.get(sn) or names.get(dn) or "?"
        ps = per_stream[st]
        ps["kernels"] += 1
        ps["kernel_ns"] += e - s
        top[st][n[:80]] += e - s
        (xk[st] if XFER.search(n) else comp).append((s, e))
    # copyKind: 1 = HtoD, 2 = DtoH, 8 = DtoD (CUPTI enum)
    h2d, d2h = [], []
    bytes_k = defaultdict(int)
    ns_k = defaultdict(int)
    for s, e, st, b, ck in mem:
        ps = per_stream[st]
        ps["memcpy"] += 1
        ps["memcpy_ns"] += e - s
        ps["bytes"] += b
        bytes_k[ck] += b
        ns_k[ck] += e - s
        if ck == 1:
            h2d.append((s, e))
        elif ck == 2:
            d2h.append((s, e))
    uc, uh, ud = union(comp), union(h2d), union(d2h)
    out = dict(window_s=(t_max - t_min) / 1e9, compute_busy_s=length(uc) / 1e9,
               h2d=dict(n=len(h2d), busy_s=length(uh) / 1e9, bytes=bytes_k[1],
                        bw_gbps=bytes_k[1] / ns_k[1] if ns_k[1] else None,
                        overlap_with_compute=inter(uh, uc) / length(uh) if uh else None),
               d2h=dict(n=len(d2h), busy_s=length(ud) / 1e9, bytes=bytes_k[2],
                        bw_gbps=bytes_k[2] / ns_k[2] if ns_k[2] else None,
                        overlap_with_compute=inter(ud, uc) / length(ud) if ud else None),
               load_evict_overlap_s=inter(uh, ud) / 1e9,
               transfer_kernels={str(st): dict(n=len(v), busy_s=length(union(v)) / 1e9,
                                               overlap_with_compute=inter(union(v), uc) / length(union(v)))
                                 for st, v in xk.items()},
               per_stream={str(k): v for k, v in per_stream.items()},
               top_kernels={str(st): sorted(d.items(), key=lambda x: -x[1])[:6] for st, d in top.items()})
    # transfer-kernel streams against each other (load vs write streams when io backend = kernel)
    ks = list(xk)
    out["transfer_kernel_stream_pair_overlap_s"] = {f"{a}-{b}": inter(union(xk[a]), union(xk[b])) / 1e9
                                                    for i, a in enumerate(ks) for b in ks[i + 1:]}
    with open(prefix + "_overlap.json", "w") as f:
        json.dump(out, f, indent=1)
    # 100 ms timeline
    step = 100_000_000
    nb = int((t_max - t_min) // step) + 1 if t_max > t_min else 0
    series = {"compute": uc, "h2d": uh, "d2h": ud, **{f"xk_{st}": union(v) for st, v in xk.items()}}
    with open(prefix + "_timeline.csv", "w") as f:
        f.write("t_s," + ",".join(series) + "\n")
        for i in range(nb):
            w = [[t_min + i * step, t_min + (i + 1) * step]]
            f.write(f"{i * 0.1:.1f}," + ",".join(f"{inter(u, w) / step:.3f}" for u in series.values()) + "\n")
    print(json.dumps({k: v for k, v in out.items() if k not in ("per_stream", "top_kernels")}, indent=1))


if __name__ == "__main__":
    main()
