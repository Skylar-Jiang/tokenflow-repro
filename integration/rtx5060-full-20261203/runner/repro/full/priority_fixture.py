"""Exercise the explicit priority branch separately from paper workloads."""
import argparse
import json
from pathlib import Path

from fixtures import write


def build(session):
    path = session / "requests"
    rows = [json.loads(row) for row in (path / "short.jsonl").read_text().splitlines()]
    fixture = []
    for index, source in enumerate(rows[:24]):
        late = index >= 16
        row = dict(source, rid=f"priority-probe-{index:02d}",
                   input_ids=source["input_ids"][:128], output_len=1024 if not late else 512,
                   arrival_offset_s=0 if not late else 2.35 + (index >= 20) * 1.0,
                   priority=1_000_000 if late else 0)
        fixture.append(row)
    manifest = path / "manifest.json"
    info = json.loads(manifest.read_text())
    info["fixtures"]["priority-diagnostic"] = write(path / "priority-diagnostic.jsonl", fixture)
    # A gap of 11 crosses SGLang's threshold of 10 but stays within the resident-KV margin.
    near = [dict(r, rid=r["rid"].replace("priority-probe", "priority-near"),
                 priority=11 if r["priority"] else 0) for r in fixture]
    info["fixtures"]["priority-near"] = write(path / "priority-near.jsonl", near)
    manifest.write_text(json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("session", type=Path)
    build(parser.parse_args().session)
