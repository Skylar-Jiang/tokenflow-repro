"""Connect the published Andes QoE tracker and selector to SGLang admission."""
import os
import time

from sglang.srt import repro_trace
from sglang.srt.andes_reference.knapsack_solver import KnapSack
from sglang.srt.andes_reference.qoe_tracker import QoETracker

ENABLED = os.environ.get("SGLANG_REPRO_ANDES") == "1"


class Candidate:
    def __init__(self, req, arrival, target_rate):
        self.req = req
        self.arrival = arrival
        prompt = len(req.origin_input_ids)
        sla = {"ttft": max(1.0, prompt / 5000), "latency": 1 / target_rate, "output_length": -1}
        self.tracker = QoETracker(sla, prompt)

    def observe(self, now):
        old = len(self.tracker.token_timestamp)
        for _ in range(len(self.req.output_ids) - old):
            self.tracker.add(now - self.arrival)

    def get_len(self):
        return len(self.req.origin_input_ids) + len(self.req.output_ids)

    def get_slack(self, now):
        return self.tracker.get_slack(now - self.arrival)

    def get_value(self, now, token_latency, delta_t, running):
        return self.tracker.get_value(now - self.arrival, token_latency, delta_t, running)


class Controller:
    def __init__(self, capacity):
        block = 16
        self.solver = KnapSack(block_size=block, total_available_blocks=capacity // block)
        self.items = {}
        self.next_decision = 0.0

    def step(self, scheduler):
        now = time.monotonic()
        active = [r for r in scheduler.running_batch.reqs if not r.finished()]
        pending = scheduler.waiting_queue
        observed = {}
        for req in [*active, *pending]:
            candidate = self.items.get(req.rid)
            if candidate is None:
                entered = req.time_stats.wait_queue_entry_time or now
                rate = scheduler._resolve_kv_offload_output_speed(req)
                candidate = Candidate(req, min(entered, now), rate)
            observed[req.rid] = candidate
            candidate.observe(now)
        changed = any(req.rid not in self.items for req in pending)
        self.items = observed
        if not pending or (now < self.next_decision and not changed):
            return
        self.next_decision = now + 0.5
        # Current GPU occupancy excludes freely evictable radix pages.
        _, usage, _, _ = scheduler._get_token_info()
        start = time.perf_counter()
        waiting = [observed[r.rid] for r in pending]
        running = [observed[r.rid] for r in active]
        admitted, _, victim_candidates = self.solver.schedule_requests(
            budget=None, running=running, waiting=waiting, swapped=[],
            utilization=usage, latency_function=None,
        )
        victims = {c.req.rid for c in victim_candidates}
        allow = {c.req.rid for c in admitted}
        order = [c.req for c in admitted]
        order.extend(req for req in pending if req.rid not in allow)
        # If the candidate selector cannot find an admissible replacement, retain
        # normal SGLang admission so an empty replacement plan cannot deadlock.
        for i, req in enumerate(order):
            req.priority = float(len(order) - i)
            req._andes_victim = False
            req._andes_can_replace = req.rid in allow and bool(victims)
        for req in active:
            req._andes_victim = req.rid in victims
            req.priority = -1.0 if req._andes_victim else float(len(order) + 1)
        scheduler.waiting_queue = order
        if repro_trace.ENABLED:
            repro_trace.trace("andes_policy", waiting=len(waiting), running=len(running),
                              occupancy=usage, chosen=[c.req.rid for c in admitted],
                              proposed_victims=sorted(victims),
                              decision_ms=(time.perf_counter() - start) * 1000)
