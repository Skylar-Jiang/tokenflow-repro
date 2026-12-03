"""Make a second, immutable source snapshot with loss-resistant traces."""
import hashlib
import json
from pathlib import Path
import shutil
import sys


def main(session):
    original=session/"paper-adapted-source"
    target=session/"paper-profiled-source"
    shutil.copytree(original,target,ignore=shutil.ignore_patterns("__pycache__"),dirs_exist_ok=True)
    srt=target/"python/sglang/srt"
    trace=srt/"repro_trace.py"
    s=trace.read_text()
    assert s.count('buffering=1 << 16')==1
    trace.write_text(s.replace('buffering=1 << 16','buffering=1'))
    scheduler=srt/"managers/scheduler.py"
    src=scheduler.read_text()
    needle='''        ret = self._get_new_batch_prefill_raw(
            prefill_delayer_single_pass=prefill_delayer_single_pass
        )'''
    assert src.count(needle)==1
    scheduler.write_text(src.replace(needle,'''        profile_prefill = _repro_trace.ENABLED and self.waiting_queue and self.schedule_tick % 8 == 0
        started = time.perf_counter() if profile_prefill else 0.0
        ret = self._get_new_batch_prefill_raw(
            prefill_delayer_single_pass=prefill_delayer_single_pass
        )
        if profile_prefill:
            _repro_trace.trace("prefill_overhead", tick=self.schedule_tick,
                                decision_ms=(time.perf_counter()-started)*1000,
                                waiting=len(self.waiting_queue), admitted=ret is not None)'''))
    policy=srt/"managers/schedule_policy.py"
    src=policy.read_text()
    needle="                req.prefix_indices = torch.cat([req.prefix_indices, new_indices])"
    assert src.count(needle)==1
    policy.write_text(src.replace(needle, needle+"""
                if _repro_trace.ENABLED and len(new_indices):
                    _repro_trace.trace("host_resume", rid=req.rid, node=req.last_node.id,
                                        tokens=len(new_indices))
""".rstrip()))
    changed = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in (trace,scheduler,policy)}
    (session/"environment/profiling-sha256.json").write_text(json.dumps(changed,indent=2)+"\n")


if __name__=="__main__":
    main(Path(sys.argv[1]).resolve())
