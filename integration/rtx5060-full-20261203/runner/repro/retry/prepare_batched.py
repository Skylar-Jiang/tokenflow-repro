"""Allow backed pages to be batched briefly and dispatch both I/O streams together."""
from pathlib import Path
import shutil
import sys

from prepare_hybrid import patch


def main(session):
    target = session / "paper-hybrid-batched-source"
    shutil.copytree(session / "paper-hybrid-source", target, ignore=shutil.ignore_patterns("__pycache__"))
    srt = target / "python/sglang/srt"
    diff = patch(srt / "managers/cache_controller.py", [
        ('''        self.write_queue.append(
            CacheOperation(host_indices, device_indices, node_id, priority)
        )
        self.start_writing()
        return host_indices''', '''        from sglang.srt import mapped_host

        if mapped_host.ENABLED and not self.write_queue:
            self._repro_first_queued_write = time.perf_counter()
        self.write_queue.append(
            CacheOperation(host_indices, device_indices, node_id, priority)
        )
        if not mapped_host.ENABLED:
            self.start_writing()
        return host_indices

    def flush_expired_repro_writes(self, required):
        from sglang.srt import mapped_host

        if mapped_host.ENABLED and self.write_queue and (
            required or time.perf_counter() - self._repro_first_queued_write >= 0.006
        ):
            self.start_writing()'''),
        ('''        producer_event = self.layer_done_counter.events[producer_id]
        producer_event.start_event.record()''', '''        # Only confirmed Host pages enter the load queue. Pending writes use separate pages.
        self.flush_expired_repro_writes(required=True)
        producer_event = self.layer_done_counter.events[producer_id]
        producer_event.start_event.record()'''),
    ])
    diff += patch(srt / "mem_cache/hiradix_cache.py", [
        ('''    def writing_check(self, write_back=False):
        if write_back:''', '''    def writing_check(self, write_back=False):
        self.cache_controller.flush_expired_repro_writes(required=write_back)
        if write_back:''')
    ])
    (session / "environment/mapped-batching.diff").write_text(diff)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
