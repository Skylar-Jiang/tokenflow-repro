"""Verify two-way transfers and compare event-clock overlap for each repeated run."""
import argparse
import json
from pathlib import Path
from statistics import median


def overlap(transfers):
    stack = {"h2d": 0, "d2h": 0}
    boundaries = sorted(
        (e[timestamp], e["direction"], direction)
        for e in transfers
        for timestamp, direction in (("gpu_begin_ms", 1), ("gpu_end_ms", -1))
    )
    elapsed = previous = 0.0
    for timestamp, direction, delta in boundaries:
        if all(stack.values()):
            elapsed += timestamp - previous
        stack[direction] += delta
        previous = timestamp
    return elapsed


def inspect(session, stage):
    rows = []
    for path in sorted(session.glob(f"raw/{stage}-repeat*/*/meta.json")):
        meta = json.loads(path.read_text())
        if not meta["valid"]:
            continue
        summary = json.loads((path.parent / "summary.jsonl").read_text())
        lo, hi = summary["origin"], summary["origin"] + summary["duration"] + 1
        events = []
        for log in Path(meta["server_dir"]).glob("events.*"):
            with log.open() as stream:
                events.extend(e for line in stream if lo <= (e := json.loads(line))["t"] <= hi)
        transfers = [e for e in events if e["ev"] == "kv_transfer"]
        rows.append(dict(group=meta["group"], workload=meta["workload"], repeat=meta["repeat"],
                         duration_s=summary["duration"],
                         h2d_bytes=sum(e["bytes"] for e in transfers if e["direction"] == "h2d"),
                         d2h_bytes=sum(e["bytes"] for e in transfers if e["direction"] == "d2h"),
                         serialized_transfers=sum(e["serialized"] for e in transfers),
                         proactive_writes=sum(e["ev"] == "d2h_write" and not e["write_back"] for e in events),
                         eviction_writes=sum(e["ev"] == "d2h_write" and e["write_back"] for e in events),
                         overlap_ms=overlap(transfers)))
    full = [r for r in rows if r["group"] == "wall1000"]
    serial = [r for r in rows if r["group"] == "nooverlap"]
    positive = [r for r in full if r["overlap_ms"] > .03 and r["h2d_bytes"] and r["d2h_bytes"]]
    no_overlap = bool(serial) and all(r["overlap_ms"] < .03 and r["serialized_transfers"] > 0
                                     and r["h2d_bytes"] and r["d2h_bytes"] for r in serial)
    complete_pair = {(r["workload"],r["repeat"]) for r in full} == {(r["workload"],r["repeat"]) for r in serial}
    complete = bool(full and complete_pair and no_overlap and positive)
    results = dict(stage=stage, rows=rows, passed=complete,
                   median_observed_overlap_ms=median([r["overlap_ms"] for r in positive]) if positive else 0,
                   matching_serial_group=no_overlap)
    path = session / "analysis" / f"{stage}-overlap.json"
    path.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results))
    return complete


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("session", type=Path)
    parser.add_argument("stage")
    args = parser.parse_args()
    raise SystemExit(int(not inspect(args.session, args.stage)))
