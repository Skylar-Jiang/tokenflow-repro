"""Unit tests for the Fixed TokenFlow policy (python/sglang/srt/tokenflow_fix.py), CPU only.

Run: python -m pytest reproduction/tests/test_tokenflow_fix.py -q
The module is loaded by file path so that neither torch nor the sglang package is needed.
"""
import importlib.util
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SRC = Path(__file__).resolve().parents[2] / "python/sglang/srt/tokenflow_fix.py"


def load(env=None):
    old = {}
    for k, v in (env or {}).items():
        old[k] = os.environ.get(k)
        os.environ[k] = v
    try:
        spec = importlib.util.spec_from_file_location("tokenflow_fix_under_test", SRC)
        m = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = m          # dataclasses resolve the module by name
        spec.loader.exec_module(m)
        return m
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


class R:
    """Minimal request: prompt length p, generated n tokens, max_new m."""

    def __init__(self, rid, p=512, n=0, m=1024, done=False):
        self.rid, self.origin_input_ids, self.output_ids = rid, [0] * p, [0] * n
        self.sampling_params = SimpleNamespace(max_new_tokens=m)
        self.priority, self._done = None, done

    def finished(self):
        return self._done


def policy(m, clock, **cfg):
    c = m.Config()
    c.enabled = True
    c.conservativeness = float("nan")
    for k, v in cfg.items():
        setattr(c, k, v)
    p = m.FixPolicy(c, bytes_per_token=131072, sync_cache=True, host_tokens=200_000, gpu_tokens=37_215,
                    clock=clock)
    p.rate_fn = lambda req: getattr(req, "rate", 20.0)
    return p


def produce(p, clock, req, tokens, rate=20.0):
    req.output_ids = [0] * (len(req.output_ids) + tokens)
    p.on_tokens(req.rid, tokens, rate)


@pytest.fixture
def m():
    return load()


# ---------------------------------------------------------------------------------------------------- tracker (I3)
def test_buffer_drains_in_wall_clock_from_first_token(m):
    clk = Clock(); p = policy(m, clk)
    p.tracker.ensure("a", 20.0, clk())
    clk.t += 5                       # waiting: no playback yet -> no drain
    p.tracker.advance(clk())
    assert p.tracker.s["a"].buffer == 0 and p.tracker.s["a"].last is None
    p.on_tokens("a", 100, 20.0)      # first tokens: playback starts now
    clk.t += 2
    p.tracker.advance(clk())
    assert p.tracker.s["a"].buffer == pytest.approx(60.0)
    clk.t += 10                      # 200 tokens of demand, 60 in buffer -> 7 s stall, buffer floored at 0
    p.tracker.advance(clk())
    assert p.tracker.s["a"].buffer == 0.0
    assert p.tracker.s["a"].stall_s == pytest.approx(7.0)


def test_drain_independent_of_call_frequency(m):
    clk = Clock(); p1 = policy(m, clk); p2 = policy(m, clk)
    for p in (p1, p2):
        p.on_tokens("a", 200, 20.0)
    for _ in range(1000):            # many scheduler ticks (the official code drained 1 s per tick)
        clk.t += 0.001
        p1.tracker.advance(clk())
    p2.tracker.advance(clk())
    assert p1.tracker.s["a"].buffer == pytest.approx(p2.tracker.s["a"].buffer) == pytest.approx(180.0)


# ---------------------------------------------------------------------------------------------- utility (I1, I5)
def test_utility_decreases_with_buffer_and_new_requests_rank_first(m):
    clk = Clock(); p = policy(m, clk)
    p.tracker.ensure("new", 20.0, clk())
    us = []
    for i, tok in enumerate([0, 20, 60, 200, 400]):
        rid = f"r{i}"
        p.on_tokens(rid, tok or 1, 20.0) if tok else p.tracker.ensure(rid, 20.0, clk())
        us.append(p.utility(rid, clk(), False))
    assert all(a >= b for a, b in zip(us, us[1:]))
    assert p.utility("new", clk(), True) == pytest.approx(us[0])
    assert us[0] == pytest.approx(1 + p.cfg.gamma)


def test_higher_rate_request_is_more_urgent_for_same_tokens(m):
    clk = Clock(); p = policy(m, clk)
    p.on_tokens("slow", 60, 15.0)
    p.on_tokens("fast", 60, 20.0)
    assert p.utility("fast", clk(), False) > p.utility("slow", clk(), False)   # Fig. 19 differentiation


def test_refresh_assigns_priorities_to_waiting_and_running(m):
    clk = Clock(); p = policy(m, clk)
    run, new = R("run", n=0), R("new")
    produce(p, clk, run, 300)
    p.refresh([new], [run])
    assert new.priority > run.priority and new.priority == p.to_priority(1 + p.cfg.gamma)


# -------------------------------------------------------------------------------------- victim selection (I2, I9)
def setup_running(m, clk, buffers_tokens, **cfg):
    p = policy(m, clk, **cfg)
    reqs = []
    for i, b in enumerate(buffers_tokens):
        r = R(f"v{i}")
        produce(p, clk, r, b)
        reqs.append(r)
    inc = R("inc")
    p.refresh([inc], reqs)
    return p, reqs, inc


def test_largest_buffer_first_and_only_safe_victims(m):
    clk = Clock()
    p, reqs, inc = setup_running(m, clk, [10, 400, 200, 30])     # 0.5 s, 20 s, 10 s, 1.5 s
    vs = p.select_victims(inc, reqs, need_tokens=1)
    assert [v.rid for v in vs] == ["v1"]
    vs = p.select_victims(inc, reqs, need_tokens=2000)
    assert [v.rid for v in vs] == ["v1", "v2"]
    assert p.select_victims(inc, reqs, need_tokens=10_000) is None   # never partial preemption
    assert p.counters["preempt_denied_unsafe"] > 0                    # v0, v3 below mu*(t_ev+t_load+dt)


def test_conservativeness_changes_safety(m):
    clk = Clock()
    p, reqs, inc = setup_running(m, clk, [60], conservativeness=1.0)   # 3 s of buffer
    assert p.select_victims(inc, reqs, 1)
    p, reqs, inc = setup_running(m, clk, [60], conservativeness=20.0)
    assert p.select_victims(inc, reqs, 1) is None


def test_prefill_only_and_finished_requests_are_never_victims(m):
    clk = Clock(); p = policy(m, clk)
    pre, done = R("pre"), R("done", done=True)
    produce(p, clk, done, 400)
    p.tracker.ensure("pre", 20.0, clk())
    inc = R("inc"); p.refresh([inc], [pre, done])
    assert p.select_victims(inc, [pre, done], 1) is None


def test_rate_limit_one_round_per_interval_but_many_victims_per_pass(m):
    clk = Clock()
    p, reqs, inc = setup_running(m, clk, [400, 400, 400], interval_s=1.0)
    vs = p.select_victims(inc, reqs, 1); p.commit(inc, vs, True)
    inc2 = R("inc2"); p.tracker.ensure("inc2", 20.0, clk())
    assert p.select_victims(inc2, [r for r in reqs if r not in vs], 1)      # same pass: allowed
    clk.t += 0.5; p.refresh([inc2], reqs)
    assert p.select_victims(inc2, reqs, 1) is None                           # next pass within dt: denied
    clk.t += 0.6; p.refresh([inc2], reqs)
    assert p.select_victims(inc2, reqs, 1)


def test_working_set_cap_blocks_new_admission_by_preemption(m):
    clk = Clock()
    p, reqs, inc = setup_running(m, clk, [400, 400])
    p.gpu_tokens, p.host_tokens = 3000, 0      # W_static = floor(3000 / ~1700) = 1 < 2 running
    assert p.select_victims(inc, reqs, 1) is None and p.counters["preempt_denied_ws"] == 1


# -------------------------------------------------------------------------------------------- I7 retraction order
def test_retract_order_pops_largest_buffer(m):
    clk = Clock()
    p, reqs, _ = setup_running(m, clk, [10, 400, 200])
    idx = sorted(range(3), key=lambda i: p.retract_key(reqs[i]))
    assert reqs[idx.pop()].rid == "v1"


# --------------------------------------------------------------------------------------------------- innovation
def test_hysteresis_margin_blocks_small_gains(m):
    clk = Clock()
    p, reqs, inc = setup_running(m, clk, [400], hysteresis=10.0)
    assert p.select_victims(inc, reqs, 1) is None and p.counters["preempt_denied_hyst"] == 1


def test_cooldown_protects_recently_resumed(m):
    clk = Clock()
    p, reqs, inc = setup_running(m, clk, [400], cooldown_s=5.0)
    st = p.tracker.s["v0"]; st.n_preempt, st.preempted_at = 1, clk() - 10
    p.on_admitted([reqs[0]])                  # resumed now
    assert p.select_victims(inc, reqs, 1) is None
    clk.t += 6; p.refresh([inc], reqs)
    p.tracker.s["v0"].buffer = 400            # keep it safe
    assert p.select_victims(inc, reqs, 1)


def test_cost_aware_requires_gain_above_switch_cost(m):
    clk = Clock()
    p, reqs, inc = setup_running(m, clk, [400], cost_aware=1e6)
    assert p.select_victims(inc, reqs, 1) is None and p.counters["preempt_denied_cost"] == 1


def test_aging_raises_preempted_waiting_request(m):
    clk = Clock(); p = policy(m, clk, aging_per_s=0.5, aging_cap=2.0)
    p.on_tokens("w", 400, 20.0)
    st = p.tracker.s["w"]; st.n_preempt, st.queued_since = 1, clk()
    u0 = p.utility("w", clk(), True)
    clk.t += 2
    u1 = p.utility("w", clk(), True)
    clk.t += 100
    assert u1 > u0 and p.utility("w", clk(), True) <= p.utility("w", clk(), False) + 2.0 + 1e-9


def test_schedulability_fallback_is_fcfs_without_preemption(m):
    clk = Clock()
    p, reqs, inc = setup_running(m, clk, [400, 400], schedulability=True)
    p.gen_capacity_tps = 30.0               # 2 x 20 tok/s > 30 -> overloaded
    p.tracker.s["inc"].arrival += 5.0       # the incoming request arrived later than the running ones
    p.refresh([inc], reqs)
    assert p.fcfs_mode and p.select_victims(inc, reqs, 1) is None
    assert reqs[0].priority > inc.priority  # earlier arrival first


# ------------------------------------------------------------------------------------------------------- config
def test_config_from_env_and_validation():
    mm = load({"SGLANG_TF_FIX": "1", "SGLANG_TF_FIX_CONS": "2", "SGLANG_TF_FIX_INTERVAL_S": "0.5"})
    assert mm.ENABLED and mm.CFG.conservativeness == 2 and mm.CFG.interval_s == 0.5
    with pytest.raises(ValueError):
        load({"SGLANG_TF_FIX_HYST": "-1"})
    assert not load({}).ENABLED or os.getenv("SGLANG_TF_FIX") == "1"


# ------------------------------------------------------------------------------------------------- overhead (§7.6)
def test_overhead_timer_splits_idle_calls_and_dumps(m, tmp_path):
    import json
    out = tmp_path / "oh.jsonl"
    oh = m.Overhead(str(out))

    class S:
        def step(self, busy):
            return object() if busy else None
    s = S()
    oh.wrap(s, "step", "sched", split_none=True)
    for i in range(10):
        s.step(i % 5 == 0)
    oh.dump()
    rec = json.loads(out.read_text().splitlines()[-1])["components"]
    assert rec["sched:value"]["calls"] == 2 and rec["sched:none"]["calls"] == 8
    m.Overhead(str(tmp_path / "empty.jsonl")).dump()      # nothing wrapped -> no file
    assert not (tmp_path / "empty.jsonl").exists()


# --------------------------------------------------------------------------- regression: round-3 crash at resume
class TensorLike:
    """Mimics a multi-element torch tensor: len() works, truth-testing raises."""
    def __init__(self, n):
        self.n = n

    def __len__(self):
        return self.n

    def __bool__(self):
        raise RuntimeError("Boolean value of Tensor with more than one value is ambiguous")


def test_resume_trace_with_tensor_prefix_does_not_raise(m, tmp_path):
    import json
    clk = Clock()
    p, reqs, inc = setup_running(m, clk, [400], trace_path=str(tmp_path / "t.jsonl"))
    p._trace = open(p.cfg.trace_path, "a", buffering=1)
    vs = p.select_victims(inc, reqs, 1); p.commit(inc, vs, False)
    v = vs[0]; v.prefix_indices = TensorLike(700); v.host_hit_length = 300
    clk.t += 3; p.refresh([v], [inc]); p.on_admitted([v])
    ev = [json.loads(l) for l in (tmp_path / "t.jsonl").read_text().splitlines()]
    res = [e for e in ev if e["ev"] == "resume"]
    assert res and res[0]["prefix"] == 700 and res[0]["host_hit"] == 300 and res[0]["paused_s"] == pytest.approx(3.0)
    assert p.counters["trace_errors"] == 0


def test_trace_errors_are_counted_not_raised(m, tmp_path):
    clk = Clock(); p = policy(m, clk)
    p._trace = open(tmp_path / "t.jsonl", "a")
    p.trace_safe(lambda: dict(ev="x", bad=bool(TensorLike(3))))
    assert p.counters["trace_errors"] == 1


def test_sync_pending_writes_waits_for_events_then_releases_locks(m):
    calls = []

    class Ev:
        def synchronize(self):
            calls.append("sync")

    class TC:
        cache_controller = SimpleNamespace(ack_write_queue=[(0, Ev(), [1]), (1, Ev(), [2])])

        def writing_check(self, write_back=False):
            calls.append(("check", write_back))
    p = policy(m, Clock())
    m.sync_pending_writes(TC(), p)
    assert calls == ["sync", "sync", ("check", False)] and p.counters["sync_evict_calls"] == 1
    m.sync_pending_writes(SimpleNamespace(), p)           # plain radix cache: no-op
    assert p.counters["sync_evict_calls"] == 1


def test_preempt_locks_waiting_prefix_while_victims_are_released(m, monkeypatch):
    """I11: release_req evicts from the tree; the waiting request's matched prefix must be locked meanwhile."""
    monkeypatch.setitem(sys.modules, "sglang.srt.managers.schedule_policy", SimpleNamespace(CLIP_MAX_NEW_TOKENS=4096))
    monkeypatch.setitem(sys.modules, "sglang.srt", SimpleNamespace(repro_trace=SimpleNamespace(ENABLED=False)))
    clk = Clock()
    p, reqs, inc = setup_running(m, clk, [10, 400, 200, 30])
    inc.last_node, inc.extend_input_len = "prefix-node", 512

    class TC:
        locks = 0
        log = []

        def inc_lock_ref(self, node):
            assert node == "prefix-node"
            TC.locks += 1

        def dec_lock_ref(self, node):
            TC.locks -= 1

    class Batch:
        def __init__(self, rs):
            self.reqs = list(rs)

        def release_req(self, i, remaining, sa, cache_preempted=False):
            TC.log.append((self.reqs[i].rid, TC.locks))      # lock state at the moment of the eviction

        def filter_batch(self, keep_indices):
            self.reqs = [self.reqs[i] for i in keep_indices]

    adder = SimpleNamespace(rem_total_tokens=0, rem_total_token_offset=0, new_token_ratio=0.5, preempt_list=[],
                            running_batch=Batch(reqs), tree_cache=TC(), can_run_list=[],
                            _get_running_request_total_token_offset=lambda r: 100)
    assert m.preempt(p, adder, inc, None, memory_path=True)
    assert TC.log and all(lk == 1 for _, lk in TC.log)        # locked during every release
    assert TC.locks == 0                                      # and unlocked afterwards
    assert [r.rid for r in adder.preempt_list] == [rid for rid, _ in TC.log]
    # count path: the scheduler re-matches the prefix after preemption, nothing to lock
    p2, reqs2, inc2 = setup_running(m, clk, [10, 400, 200, 30])
    inc2.last_node, inc2.extend_input_len, TC.log = "prefix-node", 512, []
    adder.running_batch, adder.preempt_list = Batch(reqs2), []
    assert m.preempt(p2, adder, inc2, None, memory_path=False)
    assert TC.log and all(lk == 0 for _, lk in TC.log)
    # switch off -> no lock (ablation / regression reproduction)
    m.CFG.lock_prefix = False
    try:
        assert m.lock_prefix(TC(), inc) is None
    finally:
        m.CFG.lock_prefix = True


def test_preempt_refuses_a_request_already_admitted_in_this_pass(m, monkeypatch):
    """I12: add_one_req can admit a request and still return NO_TOKEN (budget exhausted); no preemption for it."""
    monkeypatch.setitem(sys.modules, "sglang.srt.managers.schedule_policy", SimpleNamespace(CLIP_MAX_NEW_TOKENS=4096))
    clk = Clock()
    p, reqs, inc = setup_running(m, clk, [10, 400, 200, 30])
    inc.extend_input_len = 512
    released = []
    batch = SimpleNamespace(reqs=list(reqs), release_req=lambda *a, **k: released.append(a[0]),
                            filter_batch=lambda keep_indices: None)
    adder = SimpleNamespace(rem_total_tokens=0, rem_total_token_offset=0, new_token_ratio=0.5, preempt_list=[],
                            running_batch=batch, tree_cache=SimpleNamespace(), can_run_list=[inc])
    assert m.preempt(p, adder, inc, None, memory_path=True) is False
    assert released == [] and adder.preempt_list == []
    assert p.counters["preempt_skip_admitted"] == 1
