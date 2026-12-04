"""[repro] Minimal event tracer for the TokenFlow reproduction (debug runs only).

Disabled unless SGLANG_REPRO_TRACE_FILE is set; then each call appends one JSON line
{"t": time.perf_counter(), "ev": <event>, ...}. perf_counter is CLOCK_MONOTONIC on Linux, so
timestamps are comparable with the benchmark client running on the same host.
Not used in performance runs.
"""
import json
import os
import time

_PATH = os.environ.get("SGLANG_REPRO_TRACE_FILE")
ENABLED = bool(_PATH)
_f = None


def trace(ev: str, **kw):
    global _f
    if not ENABLED:
        return
    if _f is None:
        _f = open(f"{_PATH}.{os.getpid()}", "a", buffering=1)  # line-buffered: servers are killed, not closed
    kw["t"] = time.perf_counter()
    kw["ev"] = ev
    _f.write(json.dumps(kw) + "\n")
