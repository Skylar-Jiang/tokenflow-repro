# BurstGPT fixed-workload replay

Dependencies are Python, aiohttp, numpy, matplotlib and transformers. The target is any compatible SGLang streaming server. Start it with `--enable-metrics` for queue graphs. `prepare.py` expects the BurstGPT CSV columns `Timestamp`, `Request tokens`, and `Response tokens` and an installed tokenizer when using `--offline`.

```sh
python "$TRACK_B/burstgpt/prepare.py" BurstGPT_1.csv trace.jsonl \
  --tokenizer /path/to/model --offline --start 40800 --window 1200 --context-limit 8192
mkdir replay-1x
python "$TRACK_B/burstgpt/replay.py" trace.jsonl replay-1x http://127.0.0.1:31000 tf-1x \
  --compression 1 --queue-cadence .25
python "$TRACK_B/burstgpt/plot.py" charts replay-1x --require-queue
```

A compression factor of 2 halves each arrival offset. Arrival order is timestamp then input row order. Simultaneous arrivals keep that order at submission. A frozen fixture includes deterministic synthetic IDs from the selected tokenizer, exact token lengths, and a SHA-256 over fixture bytes. The replay also records a schedule fingerprint that includes the compression factor. Use the same fixture and compression across compared groups. Completion counts and token lengths are checked. `--limit` selects a prefix for calibration. Requests without positive input or output are excluded, and oversized requests stop fixture creation.

The plotting tool accepts multiple run directories and emits a merged waiting/running timeline, TTFT and rebuffer CDFs, throughput over time, and a machine-readable summary. Waiting/running values reflect Prometheus's last reported values on each scrape. SSE token timestamps reflect client receipt. Effective consumption starts at the first token. Report event cadence and distinguish TTFT from rebuffer time after playback starts.

Start 8B at the original timing, use a short prefix, inspect capacity and queue behavior, then raise compression or extend the window. Record the exact fixture and schedule fingerprints before comparative runs. The 5060 smoke used six requests, 20× compression and 24 queue samples. That setting is a tool check. [Evidence](verified-5060.json)
