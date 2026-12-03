"""Opt-in single-GPU extensions for the local paper experiments."""
import os
import time

from sglang.srt import repro_trace


def enabled(name):
    return os.environ.get(name, "0") == "1"


PAPER_BUFFER = enabled("SGLANG_REPRO_PAPER_BUFFER")
WRITE_BACK = enabled("SGLANG_REPRO_WRITE_BACK")
SERIAL_IO = enabled("SGLANG_REPRO_SERIAL_KV_IO")
HYSTERESIS_S = float(os.environ.get("SGLANG_REPRO_HYSTERESIS_MS", "0")) / 1000
AGING_S = float(os.environ.get("SGLANG_REPRO_AGING_S", "0"))


def drain(buffer, rate, elapsed):
    remaining = buffer-rate*max(elapsed, 0.0)
    return max(remaining, 0.0), max(-remaining, 0.0)/rate


def age_bonus(waited, period):
    # Bounded to keep policy objectives finite even during prolonged overload.
    return 0.0 if period <= 0 else 200.0*min(max(waited, 0.0)/period, 8.0)


def protection(active_s, resident_tokens, priority_gap, threshold, minimum_s):
    if minimum_s <= 0:
        return False
    migration_margin = 24.0 * min(max(resident_tokens, 0) / 1024.0, 4.0)
    return active_s < minimum_s or priority_gap <= threshold + migration_margin


class TransferTrace:
    """Time asynchronous transfers on the GPU clock and optionally serialize directions."""

    def __init__(self, device):
        self.device = device
        self.tail = None
        self.pending = []
        self.epoch = None
        if repro_trace.ENABLED:
            self.epoch = device.Event(enable_timing=True)
            self.epoch.record()

    def start(self, stream):
        if SERIAL_IO and self.tail is not None:
            self.tail.wait(stream)
        if self.epoch is None:
            return None
        self.epoch.wait(stream)
        start = self.device.Event(enable_timing=True)
        start.record(stream)
        return start

    def end(self, direction, stream, start, tokens, bytes_per_token, final):
        if start is not None:
            stop = self.device.Event(enable_timing=True)
            stop.record(stream)
            self.pending.append((direction, start, stop, tokens, bytes_per_token))
        if SERIAL_IO:
            # Keep a fence after the timing endpoint and avoid reusing layer events.
            self.tail = self.device.Event()
            self.tail.record(stream)
        self.flush()

    def flush(self):
        if not self.pending:
            return
        live = []
        for direction, start, stop, tokens, bytes_per_token in self.pending:
            if stop.query():
                repro_trace.trace("kv_transfer", direction=direction,
                                  gpu_begin_ms=self.epoch.elapsed_time(start),
                                  gpu_end_ms=self.epoch.elapsed_time(stop),
                                  tokens=tokens, bytes=tokens*bytes_per_token,
                                  serialized=SERIAL_IO)
            else:
                live.append((direction,start,stop,tokens,bytes_per_token))
        self.pending = live


def queue_sample(scheduler):
    if not repro_trace.ENABLED:
        return
    clock = time.perf_counter()
    if clock - getattr(scheduler,"_repro_queue_sample",0.0) < .05:
        return
    scheduler._repro_queue_sample = clock
    repro_trace.trace("queue", waiting=len(scheduler.waiting_queue),
                      running=len(scheduler.running_batch.reqs))
