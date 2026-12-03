"""Build a separate source snapshot for opt-in paper mechanisms."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]


def main(out):
    source = out/"paper-adapted-source"
    shutil.copytree(ROOT/"python",source/"python",ignore=shutil.ignore_patterns("__pycache__"))
    old_root = ROOT/"python/sglang/srt"
    tree = source/"python/sglang/srt"
    changes = {}

    def patch(name, replacements):
        dest = tree/name
        before = dest.read_text()
        text = before
        for old,new in replacements:
            if text.count(old)!=1:
                raise ValueError(f"Source expectation failed for {name}: {old!r}")
            text = text.replace(old,new)
        dest.write_text(text)
        changes[name] = dict(upstream_sha256=hashlib.sha256((old_root/name).read_bytes()).hexdigest(),
                             adapted_sha256=hashlib.sha256(dest.read_bytes()).hexdigest())

    shutil.copy2(Path(__file__).with_name("policy_ext.py"),tree/"full_repro.py")
    patch("managers/schedule_policy.py",[
        ("from sglang.srt import repro_trace as _repro_trace",
         "import time\nfrom sglang.srt import full_repro as _full\nfrom sglang.srt import repro_trace as _repro_trace"),
        ("        token_value = self.alpha * (",
         """        extra_aging = 0.0
        if mode == "resume" and _full.AGING_S > 0:
            queued = req.time_stats.wait_queue_entry_time
            if queued > 0:
                extra_aging = _full.age_bonus(time.perf_counter() - queued, _full.AGING_S)
        token_value = extra_aging + self.alpha * ("""),
        ("        predicted_buffer = buffer_tokens - extra_delay * max(output_speed, 0.0)",
         """        if _full.PAPER_BUFFER and snapshot is not None:
            extra_delay *= snapshot.buffer_conservativeness
        predicted_buffer = buffer_tokens - extra_delay * max(output_speed, 0.0)"""),
        ("        for running_req in sorted_valid_running_reqs:",
         """        check_time = time.perf_counter() if _full.HYSTERESIS_S > 0 else 0.0
        for running_req in sorted_valid_running_reqs:"""),
        ("            if priority_diff > self.priority_scheduling_preemption_threshold:\n                preemptible_reqs.append(running_req)",
         """            if priority_diff > self.priority_scheduling_preemption_threshold:
                if _full.HYSTERESIS_S > 0 and _full.protection(
                    check_time - running_req.time_stats.last_forward_entry_time,
                    len(running_req.origin_input_ids) + len(running_req.output_ids),
                    priority_diff, self.priority_scheduling_preemption_threshold, _full.HYSTERESIS_S
                ):
                    if _repro_trace.ENABLED:
                        _repro_trace.trace("hysteresis_hold", victim=running_req.rid, by=req.rid)
                    continue
                preemptible_reqs.append(running_req)"""),
        ("                    i, len(self.running_batch.reqs) - release_counter, server_args\n                )",
         """                    i, len(self.running_batch.reqs) - release_counter, server_args,
                    cache_preempted=_full.PAPER_BUFFER and server_args.enable_hierarchical_cache,
                    release_reason="priority_preempt",
                )"""),
    ])
    patch("managers/schedule_batch.py",[
        ("    def release_req(self, idx: int, remaing_req_count: int, server_args: ServerArgs):",
         """    def release_req(self, idx: int, remaing_req_count: int, server_args: ServerArgs,
                    *, cache_preempted: bool = False, release_reason: str = "memory_retraction"):"""),
        ("        release_kv_cache(req, self.tree_cache, is_insert=False)",
         """        from sglang.srt import repro_trace
        if repro_trace.ENABLED:
            repro_trace.trace("release", rid=req.rid, reason=release_reason, tokens=len(req.output_ids))
        release_kv_cache(req, self.tree_cache, is_insert=cache_preempted)"""),
    ])
    patch("managers/scheduler.py",[
        ("from sglang.srt import repro_trace as _repro_trace",
         "from sglang.srt import full_repro as _full\nfrom sglang.srt import repro_trace as _repro_trace"),
        ("        self.last_kv_offload_buffer_decay_tick: int = 0",
         "        self.last_kv_offload_buffer_decay_tick: int = 0\n        self._full_consumption_started = {}"),
        ("        self.offload_request_buffer_tokens[req.rid] += float(token_count)",
         """        if _full.PAPER_BUFFER:
            self._full_consumption_started.setdefault(req.rid, time.perf_counter())
        self.offload_request_buffer_tokens[req.rid] += float(token_count)"""),
        ("            next_buffer = cur_buffer - elapsed * output_speed",
         """            if _full.PAPER_BUFFER:
                last = self._full_consumption_started.get(rid)
                if last is None:
                    continue
                self._full_consumption_started[rid] = now
                remaining, stalled = _full.drain(cur_buffer, output_speed, now-last)
                self.offload_request_buffer_tokens[rid] = remaining
                self.offload_request_rebuffer_times[rid] += stalled
                continue
            next_buffer = cur_buffer - elapsed * output_speed"""),
        ("                self.offload_request_rebuffer_times.pop(rid, None)",
         """                self.offload_request_rebuffer_times.pop(rid, None)
                self._full_consumption_started.pop(rid, None)"""),
        ("        decision = self.offload_reschedule_policy.compute(snapshot)",
         """        decision_start = time.perf_counter() if _repro_trace.ENABLED else 0.0
        decision = self.offload_reschedule_policy.compute(snapshot)"""),
        ("                workload=workload_snapshot,",
         """                workload=workload_snapshot, speeds=self.offload_request_output_speeds,
                decision_ms=(time.perf_counter()-decision_start)*1000,
                conservative=snapshot.buffer_conservativeness,"""),
        ('        set_time_batch(can_run_list, "set_forward_entry_time")',
         """        set_time_batch(can_run_list, "set_forward_entry_time")
        if _repro_trace.ENABLED:
            for req in can_run_list:
                _repro_trace.trace("admit", rid=req.rid, queued_at=req.time_stats.wait_queue_entry_time,
                                    produced=len(req.output_ids), host_hit=req.host_hit_length)
""".rstrip()),
        ("        self.schedule_tick += 1",
         """        self.schedule_tick += 1
        _full.queue_sample(self)"""),
    ])
    patch("mem_cache/sync_cache.py",[
        ("from sglang.srt.mem_cache.hiradix_cache import", "from sglang.srt.full_repro import WRITE_BACK\nfrom sglang.srt.mem_cache.hiradix_cache import"),
        ('            hicache_write_policy="write_through",',
         '            hicache_write_policy="write_back" if WRITE_BACK else "write_through",'),
    ])
    patch("managers/cache_controller.py",[
        ("    def start_writing(self) -> None:",
         """    def _repro_io(self):
        from sglang.srt.full_repro import TransferTrace
        if not hasattr(self, "_full_transfer_trace"):
            self._full_transfer_trace = TransferTrace(device_module)
        return self._full_transfer_trace

    def start_writing(self) -> None:"""),
        ("            start_event.wait(self.write_stream)\n            self.mem_pool_host.backup_from_device_all_layer(",
         """            start_event.wait(self.write_stream)
            trace = self._repro_io()
            bench_start = trace.start(self.write_stream)
            self.mem_pool_host.backup_from_device_all_layer("""),
        ("            finish_event.record()\n            # NOTE: We must save the host indices",
         """            finish_event.record()
            trace.end("d2h", self.write_stream, bench_start, len(device_indices),
                      self.mem_pool_host.size_per_token, finish_event)
            # NOTE: We must save the host indices"""),
        ("            producer_event.start_event.wait(self.load_stream)\n            for i in range(self.layer_num):",
         """            producer_event.start_event.wait(self.load_stream)
            trace = self._repro_io()
            bench_start = trace.start(self.load_stream)
            for i in range(self.layer_num):"""),
        ("                producer_event.complete(i)\n            # NOTE:",
         """                producer_event.complete(i)
            trace.end("h2d", self.load_stream, bench_start, len(device_indices),
                      self.mem_pool_host.size_per_token, producer_event.finish_event)
            # NOTE:"""),
    ])
    patch("mem_cache/hiradix_cache.py",[
        ("    def check_hicache_events(self):",
         """    def check_hicache_events(self):
        trace = getattr(self.cache_controller, "_full_transfer_trace", None)
        if trace is not None:
            trace.flush()"""),
    ])
    (out/"environment/adaptation.json").write_text(json.dumps(changes,indent=2)+"\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
