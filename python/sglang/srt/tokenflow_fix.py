"""Fixed TokenFlow: buffer-aware preemptive scheduling as described in the paper (Track A, round 3).

Everything here is OFF unless SGLANG_TF_FIX=1. The official `paper_v1` code path is untouched and stays the
immutable baseline; this module replaces its *decisions* only when enabled (see `notes/tf_fix_design.md`).

Fixes of the official implementation (issue ids from `notes/p0_preemption_mechanism.md`):
  I1  priority = buffer-aware utility U = v(b) + gamma * exp(-b_pred)  (b in seconds of buffered playback):
      small buffer -> high priority; the paper's text gives U = v*t - gamma*phi(b) with phi growing as the
      buffer empties, which would *penalise* urgent requests; we use the reading consistent with Fig. 6/7 and
      §4.2.2 ("requests with nearly empty buffers receive higher priority").
  I2  preemption is also tried when admission fails for KV memory (NO_TOKEN), not only at the request-count limit.
  I3  buffer drains in wall-clock time from the first token (reuses Track B's BufferClock semantics: start at first
      production, floor at 0, stalls accumulate).
  I4  proactive preemption rounds are rate-limited by a wall-clock interval (Delta t, seconds).
  I5  every waiting request gets a utility-based priority before each admission pass (new requests: empty buffer).
  I6  priority-preempted KV is inserted into the radix tree (HiCache write-through / host tier) instead of freed.
  I7  decode-OOM retraction picks the request with the largest buffer first (instead of the shortest output).
  I8  the fixed system always runs with SGLANG_ENABLE_SYNC_CACHE=1 (configs/systems.env); recorded in meta.
  I9  buffer conservativeness mu is used: a victim is safe only if b >= mu * (t_evict + t_load + Delta t).
Paper mechanisms added here: working-set cap W_static = floor(M / beta) (§4.2.1), safe-victim admission
(§4.2.1), largest-buffer-first victim order (Fig. 6), switch cost min(t_IO, t_recompute) (§3.3, §4.2.3),
optional schedulability test with FCFS fallback (§4.3).

Innovation switches (all default off; evaluated separately): hysteresis margin, minimum residency, waiting aging,
victim cooldown after resume, cost-aware preemption gain.

Pure Python: the policy objects take plain request-like objects so that `test/test_tokenflow_fix.py` can test them
without a GPU.
"""
from __future__ import annotations

import atexit
import collections
import json
import math
import os
import time
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional


def _f(name, default):
    v = os.getenv(name)
    if v is None or v == "":
        return float(default)
    x = float(v)
    if not math.isfinite(x):
        raise ValueError(f"{name} must be finite")
    return x


def _b(name, default):
    v = os.getenv(name)
    return default if v is None or v == "" else v not in ("0", "false", "False")


@dataclass
class Config:
    enabled: bool = False
    interval_s: float = 1.0          # Delta t between proactive preemption rounds (I4)
    conservativeness: float = 1.0    # mu (I9); overrides --kv-offload-buffer-conservativeness if set
    gamma: float = 4.0               # stall-penalty weight
    tau_s: float = 2.0               # buffer (seconds) below which a token has full value
    alpha: float = 0.25              # value decay per second of buffer above tau
    mem_preempt: bool = True         # I2
    retract_by_buffer: bool = True   # I7
    insert_preempted: bool = True    # I6
    lock_prefix: bool = True         # I11: lock the waiting request's prefix while victims are released
    sync_evict: bool = False         # memory path: wait for pending write-through copies so freed KV is usable now
    working_set: bool = True         # W_static cap
    schedulability: bool = False     # §4.3 FCFS fallback (optional, see design note)
    sched_slack: float = 1.0
    pcie_bytes_per_s: float = 20e9   # profiled constant (H2D/D2H, x16 Gen4)
    prefill_s_per_token: float = 1e-4  # profiled constant (8B, RTX 4090)
    unsynced_tokens: float = 512.0   # SyncCache decode sync granularity (tokens not yet on host)
    # innovation (default off)
    hysteresis: float = 0.0          # extra utility margin a challenger must exceed
    min_run_s: float = 0.0           # minimum residency after (re)admission before a request may be a victim
    aging_per_s: float = 0.0         # waiting bonus per second for preempted requests
    aging_cap: float = 0.0
    cooldown_s: float = 0.0          # a resumed request is not a victim for this long
    cost_aware: float = 0.0          # kappa: require gain > hysteresis + kappa * t_switch(victim)
    trace_path: str = ""

    @staticmethod
    def from_env() -> "Config":
        c = Config()
        c.enabled = _b("SGLANG_TF_FIX", False)
        c.interval_s = _f("SGLANG_TF_FIX_INTERVAL_S", c.interval_s)
        c.conservativeness = _f("SGLANG_TF_FIX_CONS", float("nan")) if os.getenv("SGLANG_TF_FIX_CONS") else float("nan")
        if math.isfinite(c.conservativeness) and c.conservativeness <= 0:
            raise ValueError("SGLANG_TF_FIX_CONS must be > 0")
        c.gamma = _f("SGLANG_TF_FIX_GAMMA", c.gamma)
        c.tau_s = _f("SGLANG_TF_FIX_TAU_S", c.tau_s)
        c.alpha = _f("SGLANG_TF_FIX_ALPHA", c.alpha)
        c.mem_preempt = _b("SGLANG_TF_FIX_MEMPREEMPT", True)
        c.retract_by_buffer = _b("SGLANG_TF_FIX_RETRACT_BUFFER", True)
        c.insert_preempted = _b("SGLANG_TF_FIX_INSERT_PREEMPTED", True)
        c.sync_evict = _b("SGLANG_TF_FIX_SYNC_EVICT", False)
        c.lock_prefix = _b("SGLANG_TF_FIX_LOCK_PREFIX", True)
        c.working_set = _b("SGLANG_TF_FIX_WORKING_SET", True)
        c.schedulability = _b("SGLANG_TF_FIX_SCHEDULABILITY", False)
        c.sched_slack = _f("SGLANG_TF_FIX_SCHED_SLACK", c.sched_slack)
        c.pcie_bytes_per_s = _f("SGLANG_TF_FIX_PCIE_BPS", c.pcie_bytes_per_s)
        c.prefill_s_per_token = _f("SGLANG_TF_FIX_PREFILL_S_PER_TOKEN", c.prefill_s_per_token)
        c.unsynced_tokens = _f("SGLANG_TF_FIX_UNSYNCED_TOKENS", c.unsynced_tokens)
        c.hysteresis = _f("SGLANG_TF_FIX_HYST", 0.0)
        c.min_run_s = _f("SGLANG_TF_FIX_MIN_RUN_S", 0.0)
        c.aging_per_s = _f("SGLANG_TF_FIX_AGING_PER_S", 0.0)
        c.aging_cap = _f("SGLANG_TF_FIX_AGING_CAP", 0.0)
        c.cooldown_s = _f("SGLANG_TF_FIX_COOLDOWN_S", 0.0)
        c.cost_aware = _f("SGLANG_TF_FIX_COST_AWARE", 0.0)
        c.trace_path = os.getenv("SGLANG_TF_FIX_TRACE", "")
        for k in ("interval_s", "gamma", "tau_s", "alpha", "hysteresis", "min_run_s", "aging_per_s", "aging_cap",
                  "cooldown_s", "cost_aware", "pcie_bytes_per_s", "prefill_s_per_token", "unsynced_tokens"):
            if getattr(c, k) < 0:
                raise ValueError(f"SGLANG_TF_FIX option {k} must be >= 0")
        return c


CFG = Config.from_env()
ENABLED = CFG.enabled
INSTANCE: Optional["FixPolicy"] = None   # set by the scheduler (single rank, TP=1)


# ----------------------------------------------------------------------------------------------------------------
# Request tracker (paper §3.1): per-request virtual playback buffer in wall-clock time
# ----------------------------------------------------------------------------------------------------------------
@dataclass
class ReqState:
    rate: float
    arrival: float
    buffer: float = 0.0          # unread tokens on the client side (server-side model)
    last: Optional[float] = None  # wall time of the last drain; None until the first token (playback start)
    stall_s: float = 0.0
    produced: int = 0
    admitted_at: Optional[float] = None
    preempted_at: Optional[float] = None
    resumed_at: Optional[float] = None
    n_preempt: int = 0
    queued_since: Optional[float] = None  # when it (re)entered the waiting queue


class Tracker:
    def __init__(self):
        self.s: Dict[str, ReqState] = {}

    def ensure(self, rid: str, rate: float, now: float) -> ReqState:
        st = self.s.get(rid)
        if st is None:
            st = ReqState(rate=max(rate, 1e-6), arrival=now, queued_since=now)
            self.s[rid] = st
        return st

    def _drain(self, st: ReqState, now: float):
        if st.last is None:
            return
        elapsed = max(0.0, now - st.last)
        bal = st.buffer - elapsed * st.rate
        st.buffer = max(0.0, bal)
        if bal < 0:
            st.stall_s += -bal / st.rate
        st.last = max(st.last, now)

    def on_tokens(self, rid: str, n: int, rate: float, now: float):
        st = self.ensure(rid, rate, now)
        st.rate = max(rate, 1e-6)
        self._drain(st, now)
        if st.last is None:      # playback starts at the first token
            st.last = now
        st.buffer += n
        st.produced += n

    def advance(self, now: float):
        for st in self.s.values():
            self._drain(st, now)

    def buffer_s(self, rid: str) -> float:
        st = self.s.get(rid)
        return 0.0 if st is None else st.buffer / st.rate

    def forget(self, live: Iterable[str]):
        live = set(live)
        for rid in [r for r in self.s if r not in live]:
            del self.s[rid]


# ----------------------------------------------------------------------------------------------------------------
# Overhead accounting (paper §7.6): cumulative wall time per component; independent of SGLANG_TF_FIX
# ----------------------------------------------------------------------------------------------------------------
class Overhead:
    def __init__(self, path: str):
        self.path = path
        self.acc: Dict[str, List[float]] = {}   # name -> [calls, total_s, max_s]
        self.t0 = time.perf_counter()
        self.last_dump = self.t0
        atexit.register(self.dump)

    def wrap(self, obj, name: str, label: str, dump: bool = False, split_none: bool = False):
        """Time obj.name. split_none: separate accumulators for calls returning None (idle loop iterations) and
        calls returning a value (label + ':none' / ':value'), so that idle polling does not dilute the mean."""
        fn = getattr(obj, name)
        accs = ((self.acc.setdefault(label + ":none", [0, 0.0, 0.0]), self.acc.setdefault(label + ":value", [0, 0.0, 0.0]))
                if split_none else None)
        acc1 = None if split_none else self.acc.setdefault(label, [0, 0.0, 0.0])
        clock = time.perf_counter

        def timed(*a, **k):
            t = clock()
            r = None
            try:
                r = fn(*a, **k)
                return r
            finally:
                d = clock() - t
                acc = acc1 if accs is None else accs[r is not None]
                acc[0] += 1
                acc[1] += d
                if d > acc[2]:
                    acc[2] = d
                if dump and t - self.last_dump >= 30.0:
                    self.dump()
        setattr(obj, name, timed)

    def maybe_dump(self, every_s: float = 30.0):
        now = time.perf_counter()
        if now - self.last_dump >= every_s:
            self.dump()

    def dump(self):
        self.last_dump = time.perf_counter()
        if not self.path or not self.acc:   # processes that wrapped nothing (tokenizer, detokenizer) write nothing
            return
        rec = {"wall": time.time(), "pid": os.getpid(), "uptime_s": self.last_dump - self.t0,
               "components": {k: {"calls": v[0], "total_s": v[1], "max_ms": v[2] * 1e3,
                                  "mean_us": (v[1] / v[0] * 1e6) if v[0] else 0.0} for k, v in self.acc.items()}}
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")


OVERHEAD_PATH = os.getenv("SGLANG_TF_OVERHEAD_FILE", "")
OVERHEAD: Optional[Overhead] = Overhead(OVERHEAD_PATH) if OVERHEAD_PATH else None


# ----------------------------------------------------------------------------------------------------------------
# Policy
# ----------------------------------------------------------------------------------------------------------------
def _kv_len(req) -> int:
    return len(req.origin_input_ids) + len(req.output_ids)


def _len(x) -> int:
    """len() of a list or tensor that may be None (never truth-test a tensor: multi-element tensors raise)."""
    return 0 if x is None else len(x)


class FixPolicy:
    def __init__(self, cfg: Config, bytes_per_token: float, sync_cache: bool, host_tokens: int, gpu_tokens: int,
                 default_conservativeness: float = 1.0, clock=time.monotonic, clip_max_new_tokens: int = 4096):
        self.cfg = cfg
        self.mu = cfg.conservativeness if math.isfinite(cfg.conservativeness) else max(default_conservativeness, 1e-6)
        self.bytes_per_token = float(bytes_per_token)
        self.sync_cache = sync_cache
        self.host_tokens = host_tokens
        self.gpu_tokens = gpu_tokens
        self.clock = clock
        self.clip = clip_max_new_tokens
        self.tracker = Tracker()
        self.last_round: float = -1e18
        self.round_now: Optional[float] = None
        self.counters = collections.Counter(preempt_rounds=0, preempt_victims=0, preempt_mem=0, preempt_count=0,
                             preempt_denied_unsafe=0, preempt_denied_rate=0, preempt_denied_ws=0,
                             preempt_denied_sched=0, preempt_denied_cost=0, preempt_denied_cooldown=0,
                             preempt_denied_hyst=0, retract_buffer_order=0, victim_tokens=0)
        self._trace = open(cfg.trace_path, "a", buffering=1) if cfg.trace_path else None
        self._last_counters: Optional[tuple] = None
        self._last_counters_t = -1e18
        self.fcfs_mode = False
        self.rate_fn = lambda req: 20.0     # scheduler sets its output-speed resolver
        self.pass_now: float = clock()      # one timestamp per scheduling pass
        self.waiting_started = 0

    # -- tracing --------------------------------------------------------------------------------------------
    def trace(self, ev: str, **kw):
        if self._trace is not None:
            self._trace.write(json.dumps({"ev": ev, "t": self.clock(), **kw}) + "\n")

    def trace_safe(self, build):
        """Instrumentation must never break scheduling (round-3 crash: truth-testing a tensor in a trace argument):
        the event dict is built inside the try; failures are only counted."""
        if self._trace is None:
            return
        try:
            kw = build()
            self.trace(kw.pop("ev"), **kw)
        except Exception:  # noqa: BLE001
            self.counters["trace_errors"] += 1

    # -- tracker hooks --------------------------------------------------------------------------------------
    def on_tokens(self, rid: str, n: int, rate: float):
        self.tracker.on_tokens(rid, n, rate, self.clock())

    # -- cost model (§3.3, §4.2.3) ----------------------------------------------------------------------------
    def t_evict(self, kv_len: int) -> float:
        unsynced = min(kv_len, self.cfg.unsynced_tokens) if self.sync_cache else kv_len
        return unsynced * self.bytes_per_token / self.cfg.pcie_bytes_per_s

    def t_load(self, kv_len: int) -> float:
        t_io = kv_len * self.bytes_per_token / self.cfg.pcie_bytes_per_s
        t_re = kv_len * self.cfg.prefill_s_per_token
        return min(t_io, t_re)

    def switch_cost(self, kv_len: int) -> float:
        return self.t_evict(kv_len) + self.t_load(kv_len)

    # -- utility (§3.3 / §4.2.2) ------------------------------------------------------------------------------
    def utility(self, rid: str, now: float, waiting: bool) -> float:
        st = self.tracker.s.get(rid)
        b = 0.0 if st is None else st.buffer / st.rate
        b_pred = max(b - self.cfg.interval_s, 0.0)
        v = 1.0 if b_pred <= self.cfg.tau_s else max(0.0, 1.0 - self.cfg.alpha * (b_pred - self.cfg.tau_s))
        u = v + self.cfg.gamma * math.exp(-b_pred)
        if waiting and self.cfg.aging_per_s > 0 and st is not None and st.n_preempt > 0 and st.queued_since:
            bonus = self.cfg.aging_per_s * max(0.0, now - st.queued_since)
            u += min(bonus, self.cfg.aging_cap) if self.cfg.aging_cap > 0 else bonus
        return u

    @staticmethod
    def to_priority(u: float) -> int:
        return int(round(u * 1000))

    # -- per-pass refresh (I5): priorities for every live request -----------------------------------------------
    def refresh(self, waiting: List, running: List, extra_live: Iterable = ()):
        now = self.pass_now = self.clock()
        self.tracker.advance(now)
        if self._trace is not None and now - self._last_counters_t >= 10.0:
            # servers are stopped with SIGTERM (atexit may not run): write changed counters every 10 s
            cur = tuple(sorted(self.counters.items()))
            if cur != self._last_counters:
                self.trace("counters", **dict(cur))
                self._last_counters = cur
            self._last_counters_t = now
        live = [r.rid for r in waiting] + [r.rid for r in running] + [r.rid for r in extra_live if r is not None]
        self.tracker.forget(live)
        for r in waiting:
            st = self.tracker.ensure(r.rid, self.rate_fn(r), now)
            if st.queued_since is None:
                st.queued_since = now
            r.priority = self.to_priority(self.utility(r.rid, now, True))
        for r in running:
            self.tracker.ensure(r.rid, self.rate_fn(r), now)
            r.priority = self.to_priority(self.utility(r.rid, now, False))
        self.waiting_started = sum(1 for r in waiting if self.tracker.s[r.rid].produced > 0)
        if self.cfg.schedulability:
            self.fcfs_mode = self._overloaded(running, waiting)
            if self.fcfs_mode:   # §4.3 fallback: arrival order, no proactive preemption
                for r in list(waiting) + list(running):
                    st = self.tracker.s[r.rid]
                    r.priority = -int(st.arrival * 1000)

    def _overloaded(self, running, waiting) -> bool:
        ws = [r for r in running] + [r for r in waiting if self.tracker.s.get(r.rid) and self.tracker.s[r.rid].n_preempt > 0]
        demand = sum(self.tracker.s[r.rid].rate for r in ws if r.rid in self.tracker.s)
        cap = getattr(self, "gen_capacity_tps", 0.0)
        return cap > 0 and demand > self.cfg.sched_slack * cap

    def on_admitted(self, reqs: Iterable):
        now = self.pass_now
        for r in reqs:
            st = self.tracker.ensure(r.rid, self.rate_fn(r), now)
            if st.n_preempt > 0 and st.preempted_at is not None and (st.resumed_at or -1) < st.preempted_at:
                st.resumed_at = now
                self.trace_safe(lambda: dict(ev="resume", rid=r.rid, buffer_s=round(st.buffer / st.rate, 3),
                                             paused_s=round(now - st.preempted_at, 3),
                                             prefix=_len(getattr(r, "prefix_indices", None)), kv_len=_kv_len(r),
                                             host_hit=int(getattr(r, "host_hit_length", 0) or 0)))
            st.admitted_at = now
            st.queued_since = None

    # -- victim selection ---------------------------------------------------------------------------------------
    def _working_set_full(self, running, waiting_started: int) -> bool:
        if not self.cfg.working_set or not running:
            return False
        beta = sum(_kv_len(r) + min(max(r.sampling_params.max_new_tokens - len(r.output_ids), 0), self.clip)
                   for r in running) / len(running)
        w_static = int((self.gpu_tokens + self.host_tokens) // max(beta, 1.0))
        return len(running) + waiting_started >= w_static

    def select_victims(self, incoming, running: List, need_tokens: float, token_ratio: float = 1.0) -> Optional[List]:
        """Return the victims to preempt for `incoming` (largest buffer first), or None."""
        now = self.pass_now
        waiting_started = self.waiting_started
        if self.fcfs_mode:
            self.counters["preempt_denied_sched"] += 1
            return None
        in_st = self.tracker.s.get(incoming.rid)
        new_request = in_st is None or in_st.produced == 0
        if new_request and self._working_set_full(running, waiting_started):
            self.counters["preempt_denied_ws"] += 1
            return None
        # rate limit (I4): one round per Delta t; several victims/incomers inside the same pass are one round
        if self.round_now != now and now - self.last_round < self.cfg.interval_s:
            self.counters["preempt_denied_rate"] += 1
            return None
        u_in = self.utility(incoming.rid, now, True)
        cands = []
        for r in running:
            if r.finished() or getattr(r, "_tf_skip", False):
                continue
            st = self.tracker.s.get(r.rid)
            if st is None or st.produced == 0:
                continue          # still in prefill: nothing buffered, never a victim
            b = st.buffer / st.rate
            kv = _kv_len(r)
            if b < self.mu * (self.t_evict(kv) + self.t_load(kv) + self.cfg.interval_s):
                self.counters["preempt_denied_unsafe"] += 1
                continue
            if self.cfg.cooldown_s > 0 and st.resumed_at is not None and now - st.resumed_at < self.cfg.cooldown_s:
                self.counters["preempt_denied_cooldown"] += 1
                continue
            if self.cfg.min_run_s > 0 and st.admitted_at is not None and now - st.admitted_at < self.cfg.min_run_s:
                self.counters["preempt_denied_hyst"] += 1
                continue
            gain = u_in - self.utility(r.rid, now, False)
            margin = self.cfg.hysteresis + self.cfg.cost_aware * self.switch_cost(kv)
            if gain <= margin:
                if self.cfg.cost_aware > 0 and gain > self.cfg.hysteresis:
                    self.counters["preempt_denied_cost"] += 1
                elif self.cfg.hysteresis > 0 and gain > 0:
                    self.counters["preempt_denied_hyst"] += 1
                continue
            freed = kv + min(max(r.sampling_params.max_new_tokens - len(r.output_ids), 0), self.clip) * token_ratio
            cands.append((b, freed, r))
        cands.sort(key=lambda x: -x[0])        # largest buffer first (Fig. 6)
        chosen, got = [], 0.0
        for b, freed, r in cands:
            chosen.append(r)
            got += freed
            if got >= need_tokens:
                return chosen
        return None

    def commit(self, incoming, victims: List, memory_path: bool):
        now = self.pass_now
        if self.round_now != now:
            self.counters["preempt_rounds"] += 1
        self.round_now = now
        self.last_round = now
        self.counters["preempt_victims"] += len(victims)
        self.counters["preempt_mem" if memory_path else "preempt_count"] += 1
        for r in victims:
            st = self.tracker.s[r.rid]
            st.n_preempt += 1
            st.preempted_at = now
            st.queued_since = now
            self.counters["victim_tokens"] += _kv_len(r)
        self.trace_safe(lambda: dict(ev="preempt", by=incoming.rid, mem=memory_path,
                                     victims=[dict(rid=r.rid, buffer_s=round(self.tracker.buffer_s(r.rid), 3),
                                                   kv=_kv_len(r), n=self.tracker.s[r.rid].n_preempt) for r in victims],
                                     by_buffer_s=round(self.tracker.buffer_s(incoming.rid), 3)))

    # -- I7: retraction order (pop() takes the last element -> sort ascending by buffer) ----------------------
    def retract_key(self, req):
        self.counters["retract_buffer_order"] += 1
        return (self.tracker.buffer_s(req.rid), len(req.output_ids))

    def snapshot(self) -> dict:
        return dict(counters=dict(self.counters), mu=self.mu, cfg=self.cfg.__dict__.copy())


# ----------------------------------------------------------------------------------------------------------------
# Glue used by scheduler.py (kept here so that the scheduler diff stays small)
# ----------------------------------------------------------------------------------------------------------------
def create(scheduler) -> Optional[FixPolicy]:
    global INSTANCE
    if not ENABLED:
        return None
    sa = scheduler.server_args
    if sa.tp_size != 1 or sa.pp_size != 1 or sa.dp_size != 1:
        raise ValueError("SGLANG_TF_FIX supports TP=PP=DP=1 only (wall-clock state on one rank)")
    if not scheduler.enable_priority_scheduling:
        raise ValueError("SGLANG_TF_FIX needs --enable-priority-scheduling")
    try:
        kv = scheduler.token_to_kv_pool_allocator.get_kvcache()
        bpt = float(kv.get_kv_size_bytes()[0] + kv.get_kv_size_bytes()[1]) / max(kv.size, 1)
    except Exception:
        bpt = 131072.0   # Llama-3-8B bf16: 32 layers x 8 kv heads x 128 x 2 (K,V) x 2 bytes
    host_tokens = 0
    try:
        host_tokens = int(scheduler.tree_cache.cache_controller.mem_pool_host.size)
    except Exception:
        pass
    from sglang.srt.managers.schedule_policy import CLIP_MAX_NEW_TOKENS
    INSTANCE = FixPolicy(CFG, bpt, sync_cache=os.getenv("SGLANG_ENABLE_SYNC_CACHE") == "1",
                         host_tokens=host_tokens, gpu_tokens=int(scheduler.max_total_num_tokens),
                         default_conservativeness=float(getattr(sa, "kv_offload_buffer_conservativeness", 1.0) or 1.0),
                         clip_max_new_tokens=CLIP_MAX_NEW_TOKENS)
    INSTANCE.trace("config", **INSTANCE.snapshot(), bytes_per_token=bpt, host_tokens=host_tokens,
                   gpu_tokens=int(scheduler.max_total_num_tokens))
    atexit.register(lambda: INSTANCE.trace("final", **INSTANCE.snapshot()))
    return INSTANCE


def preempt(policy: FixPolicy, adder, req, server_args, memory_path: bool) -> bool:
    """Buffer-aware replacement of PrefillAdder.preempt_to_schedule (count path) and the new NO_TOKEN path."""
    from sglang.srt.managers.schedule_policy import CLIP_MAX_NEW_TOKENS
    if any(r is req for r in adder.can_run_list):
        # I12: already admitted in this pass (add_one_req returns NO_TOKEN after admitting when the budget runs out);
        # preempting for it again would admit it twice (duplicate in the batch, double release, lock leak)
        policy.counters["preempt_skip_admitted"] += 1
        return False
    need = (req.extend_input_len + min(max(req.sampling_params.max_new_tokens - len(req.output_ids), 0),
                                       CLIP_MAX_NEW_TOKENS) - adder.rem_total_tokens + 1)
    running = [r for r in adder.running_batch.reqs if r not in adder.preempt_list and not r.finished()]
    if not memory_path:
        need = max(need, 1)      # count limit: one slot is enough
    elif need <= 0:
        return False
    victims = policy.select_victims(req, running, need, adder.new_token_ratio)
    if not victims:
        return False
    policy.commit(req, victims, memory_path)
    from sglang.srt import repro_trace as _rt   # same event as the official path, so fig6_analyze.py counts both
    if _rt.ENABLED:
        _rt.trace("preempt", by=req.rid, by_priority=req.priority, path="mem" if memory_path else "count",
                  victims=[(r.rid, r.priority, len(r.output_ids)) for r in victims])
    vset = set(victims)
    keep, released = [], 0
    # I11: release_req evicts from the tree right away. On the memory path the waiting request's prefix was matched
    # just before (req.init_next_round_input) but is not locked; without the lock it could be evicted here and the
    # retried add_one_req would admit stale prefix slots (KV accounting leak -> "memory leak detected" abort, seen in
    # jobs 1937411 and 1937620). The count path runs before the scheduler re-matches the prefix, so it needs no lock.
    node = lock_prefix(adder.tree_cache, req) if memory_path else None
    try:
        for i, r in enumerate(adder.running_batch.reqs):
            if r in vset:
                adder.rem_total_token_offset -= adder._get_running_request_total_token_offset(r)
                released += 1
                adder.running_batch.release_req(i, len(adder.running_batch.reqs) - released, server_args,
                                                cache_preempted=policy.cfg.insert_preempted)
            else:
                keep.append(i)
    finally:
        unlock_prefix(adder.tree_cache, node)
    adder.running_batch.filter_batch(keep_indices=keep)
    adder.preempt_list.extend(victims)
    if memory_path and policy.cfg.sync_evict:
        sync_pending_writes(adder.tree_cache, policy)
    return True


def lock_prefix(tree_cache, req):
    """Protect the request's matched prefix path while victims are released (I11). Returns the locked node or None."""
    if not CFG.lock_prefix:
        return None
    node = getattr(req, "last_node", None)
    if node is None or not hasattr(tree_cache, "inc_lock_ref"):
        return None
    tree_cache.inc_lock_ref(node)
    return node


def unlock_prefix(tree_cache, node):
    if node is not None:
        tree_cache.dec_lock_ref(node)


def sync_pending_writes(tree_cache, policy: FixPolicy):
    """HiRadix write-through locks a node until its D2H copy completes (hiradix_cache.write_backup / writing_check),
    so a victim's freshly inserted KV is not evictable in the same scheduling pass. Wait for the queued write events
    (CPU-side wait, the compute stream keeps running) and let writing_check release the locks. TP = 1 only."""
    cc = getattr(tree_cache, "cache_controller", None)
    if cc is None or not hasattr(tree_cache, "writing_check"):
        return
    t = time.perf_counter()
    for _, ev, _ in list(cc.ack_write_queue):
        ev.synchronize()
    tree_cache.writing_check()
    policy.counters["sync_evict_calls"] += 1
    policy.counters["sync_evict_us"] += int((time.perf_counter() - t) * 1e6)
