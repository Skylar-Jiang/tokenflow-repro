"""Check all requests and the transfer/write-policy invariants of Table 2."""
import hashlib
import json
from pathlib import Path
import sys


def read(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def main(root):
    fixture = root / "fixture.jsonl"
    expected = {r["rid"]: r["output_len"] for r in read(fixture)}
    results = {}
    for name in ("full", "nooffload", "nowritethrough", "nooverlap"):
        folder = root / name
        rows = read(folder / "requests.jsonl")
        assert len(rows) == len(expected)
        assert all(r["success"] for r in rows)
        assert {r["rid"]: r["output_len"] for r in rows} == expected
        events = [e for f in folder.glob("events.*.jsonl") for e in read(f)]
        transfers = [e for e in events if e["event"] in ("d2h", "h2d")]
        backs = [e for e in events if e["event"] == "host_backup"]
        data = dict(completed=len(rows), proactive=sum(not e["write_back"] for e in backs),
                    eviction_writes=sum(e["write_back"] for e in backs),
                    h2d_bytes=sum(e["bytes"] for e in transfers if e["event"]=="h2d"),
                    d2h_bytes=sum(e["bytes"] for e in transfers if e["event"]=="d2h"),
                    fenced=sum(e["serialized"] for e in transfers))
        if name == "nooffload":
            assert not transfers and not backs
        else:
            assert data["h2d_bytes"] > 0 and data["d2h_bytes"] > 0, (name,data)
            assert all(e["serialized"] == (name=="nooverlap") for e in transfers)
        if name == "nowritethrough":
            assert data["proactive"] == 0 and data["eviction_writes"] > 0
        elif name != "nooffload":
            assert data["proactive"] > 0
        results[name] = data
    print(json.dumps(dict(fixture_sha256=hashlib.sha256(fixture.read_bytes()).hexdigest(),
                         cases=results),indent=2))


if __name__=="__main__":
    main(Path(sys.argv[1]))
