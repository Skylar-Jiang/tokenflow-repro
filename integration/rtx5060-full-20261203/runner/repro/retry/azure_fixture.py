"""Freeze an untouched Azure production burst from the public CSV byte prefix."""
import csv
from datetime import datetime, timedelta
import hashlib
import io
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "full"))
from fixtures import ids, write


def build(session, source):
    from transformers import AutoTokenizer

    original = source.read_bytes()
    complete, separator, _ = original.rpartition(b"\n")
    if not separator:
        raise ValueError("The CSV prefix has no complete lines")
    records = list(csv.DictReader(io.StringIO(complete.decode("utf-8-sig"))))
    stamp = [datetime.fromisoformat(row["TIMESTAMP"]) for row in records]
    if not stamp or any(a > b for a, b in zip(stamp, stamp[1:])):
        raise ValueError("Azure timestamp order cannot be verified")
    start = stamp[0].replace(microsecond=0)
    end = start + timedelta(seconds=5)
    if stamp[-1] < end:
        raise ValueError("The response does not cover the complete first 5-second burst")
    selected = [(ts, int(row["ContextTokens"]), int(row["GeneratedTokens"]))
                for ts, row in zip(stamp, records, strict=True) if start <= ts < end]
    if not selected or not all(i > 0 and o > 0 and i+o < 24576 for _, i, o in selected):
        raise ValueError("Azure source burst does not fit the common model budget")
    model = Path.home() / "TokenFlow_Project/models/Qwen2.5-0.5B-Instruct"
    vocab = AutoTokenizer.from_pretrained(model, local_files_only=True).vocab_size
    rng = np.random.default_rng(5732)
    requests = [dict(rid=f"azure-{n:04}", input_ids=ids(rng, vocab, i), output_len=o,
                     arrival_offset_s=(ts-start).total_seconds(), output_speed=20)
                for n, (ts, i, o) in enumerate(selected)]
    path = session / "requests"
    manifest = path / "manifest.json"
    data = json.loads(manifest.read_text())
    data["fixtures"]["azure-production"] = write(path / "azure-production.jsonl", requests)
    data["azure-production"] = dict(source="AzureLLMInferenceTrace_conv_1week.csv", asset_id=436401563,
                                    prefix_sha256=hashlib.sha256(original).hexdigest(),
                                    prefix_bytes=len(original), start_utc=start.isoformat(),
                                    end_utc=end.isoformat(), seed=5732, time_scale=1.0,
                                    dropped_requests=0, prompt_content="deterministic synthetic token IDs")
    manifest.write_text(json.dumps(data, indent=2) + "\n")
    print(json.dumps(data["fixtures"]["azure-production"]))


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
