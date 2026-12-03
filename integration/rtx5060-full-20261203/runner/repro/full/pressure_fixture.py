"""Create a cache-reuse diagnostic fixture when a frozen normal burst does not reload KV."""
from copy import deepcopy
import json
from pathlib import Path
import sys

from fixtures import write


def main(session):
    directory = session/"requests"
    manifest = json.loads((directory/"manifest.json").read_text())
    origin = [json.loads(s) for s in (directory/"long.jsonl").read_text().splitlines()]
    # Prime a set of prefixes, exceed the GPU cache with a disjoint set,
    # then re-read the original prefixes. Retain the paper-normal lengths.
    groups = [(0.0,origin[:16]), (14.0,origin[16:48]), (39.0,origin[:16])]
    diagnostics = []
    for wave, (stamp, inputs) in enumerate(groups):
        for i,row in enumerate(inputs):
            item=deepcopy(row)
            item.update(rid=f"migration-{wave}-{i:03}",arrival_offset_s=stamp)
            diagnostics.append(item)
    manifest["fixtures"]["migration"] = write(directory/"migration.jsonl",diagnostics)
    manifest["migration"] = dict(source="long.jsonl", warm=16, disjoint=32, replay=16,
                                  offsets_s=[0,14,39])
    trace = [json.loads(s) for s in (directory/"trace.jsonl").read_text().splitlines()]
    starts = range(120,1081,30)
    start = max(starts,key=lambda t:sum(r["output_len"] for r in trace
                                      if t <= r["arrival_offset_s"] < t+120))
    heldout = [dict(r,arrival_offset_s=r["arrival_offset_s"]-start) for r in trace
               if start <= r["arrival_offset_s"] < start+120]
    manifest["fixtures"]["trace-innovation"] = write(directory/"trace-innovation.jsonl",heldout)
    manifest["trace"]["innovation_slice"] = dict(start_offset_s=start,duration_s=120,
                                                 selection="max output-token demand among non-pilot 120 s windows")
    (directory/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")


if __name__=="__main__":
    main(Path(sys.argv[1]))
