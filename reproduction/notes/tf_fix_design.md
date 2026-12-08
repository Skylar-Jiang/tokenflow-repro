# Fixed TokenFlow (Track A, round 3): design, source diff, mechanism status

Status: implemented and unit-tested on CPU (17 tests). GPU validation (Fig. 6 harness: count, mem, memtight) and formal runs
are tracked in `track-a-status.md`. **The official tree stays the immutable baseline.** On HPC it lives in
`$REPRO_ROOT/TokenFlow/python` and is never modified. The fixed tree is a separate snapshot (`$TFFIX_SRC`). With
`SGLANG_TF_FIX` unset, the patched tree behaves exactly like the official one: every hook is guarded by `self._tf is not
None` or by a default argument that keeps the upstream value.

## 1. Source diff (vs `bef46fabe`, official tree = upstream `2f2ec646a` + Track A trace hooks)

| File | Change | Guard |
|---|---|---|
| `python/sglang/srt/tokenflow_fix.py` (new, ~490 lines, stdlib only) | Config, wall-clock buffer tracker, utility, victim selection, preemption executor, overhead timers | `SGLANG_TF_FIX=1`; overhead timers: `SGLANG_TF_OVERHEAD_FILE` |
| `managers/scheduler.py` | create policy; feed produced tokens; `refresh()` before `calc_priority`; count path → `preempt(memory_path=False)`; **new** NO_TOKEN path → `preempt(memory_path=True)` and one retry of `add_one_req`; `on_admitted`; re-queue victims when nothing was admitted (I10); overhead wrappers | `self._tf is not None` |
| `managers/schedule_batch.py` | `release_req(..., cache_preempted=False)` → `release_kv_cache(is_insert=cache_preempted)`; `retract_decode` sorts by `(buffer_s, len(output))` so `pop()` retracts the largest buffer | default `False`; `INSTANCE is not None and CFG.retract_by_buffer` |
| `reproduction/tests/test_tokenflow_fix.py` (new) | 23 CPU tests, module loaded by path (no torch) | – |
| `mem_cache/hiradix_cache.py` (I13, commits 70176e29d, c007c77db) | write-back safety: (a) `load_back` protects the host nodes it is loading (`protect_host`) while it evicts; (b) write-back `evict()` drops a node whose write found no host room instead of queueing a phantom write-back; (c) `evict_host` skips a host leaf that is no longer attached to its parent (no second free) instead of asserting | `SGLANG_TF_FIX_WB_SAFE`, default on only with `SGLANG_TF_FIX=1` |
| `managers/cache_controller.py` (ablation switch, commit 70176e29d) | "w/o load–evict overlap": `start_loading` waits on the last write's event, `start_writing` on the last load's event (GPU fences); compute overlap unchanged | `SGLANG_TF_FIX_SERIAL_KV_IO=1`, default off |
| `reproduction/tests/test_hiradix_wb_safe.py`, `test_serial_kv_io.py` (new) | 7 + 3 CPU tests that run the real methods (extracted with `ast`) against fake trees / streams; each reproduces the official failure with the switch off | – |

Full diff: `git diff bef46fabe -- python/` on the Track A branch.

Fixed TokenFlow runs **without** `--kv-offload-policy paper_v1`; the server refuses to start if both are on. Server
flags are `--enable-hierarchical-cache --enable-priority-scheduling` with `SGLANG_ENABLE_SYNC_CACHE=1` (write-through,
as in the paper). The official `paper_v1` scheduler (objective, tick-based decay and gate) is not used.

## 2. Mapping of the audited issues (I1–I9, `p0_preemption_mechanism.md` §4) and the new I10

| Issue | Official behaviour | Fix | Switch |
|---|---|---|---|
| I1 objective sign/scale | large buffer ranked *higher*; buffer term ≤ 1.5 vs ±1000 progress terms | utility `u = v(b_pred) + γ·e^{−b_pred}` with `b_pred = max(b − Δt, 0)` and `v` the Eq. 1 token weight. It decreases in buffer and is on one scale for all requests. The paper's printed sign of the φ term contradicts its text; we follow the text (low buffer = urgent). | always (core) |
| I2 no preemption on KV shortage | `preempt_to_schedule` only on the running-count limit | NO_TOKEN → buffer-aware victim selection → release → one retry | `SGLANG_TF_FIX_MEMPREEMPT` (1) |
| I3 1 tick = 1 s decay | buffer −14 k tokens under load | wall-clock drain from the first token, floored at 0, with stall accounting (same semantics as Track B `PAPER_BUFFER`) | core |
| I4 gate in ticks | policy never runs under load | priorities refreshed every scheduling pass. Preemption rounds are rate-limited by wall-clock `Δt = SGLANG_TF_FIX_INTERVAL_S`, and several victims may be taken within one pass. | core |
| I5 new requests at −maxsize | until the next policy run | every waiting request gets a utility at each pass. A new request (b = 0) gets `1+γ`, the maximum. | core |
| I6 preempted KV discarded | `is_insert=False`: resume recomputes | insert committed KV into the (Hi)Radix tree (Track B's `cache_preempted`). It becomes evictable and is offloaded by HiCache; on resume the prefix match hits GPU or host. | `SGLANG_TF_FIX_INSERT_PREEMPTED` (1) |
| I7 OOM retraction by length | ignores buffer | retract the largest buffer first | `SGLANG_TF_FIX_RETRACT_BUFFER` (1) |
| I8 SyncCache implicit | – | `system_tf_fix*` set `SGLANG_ENABLE_SYNC_CACHE=1`; `create()` records it in the config dump | – |
| I9 conservativeness unused | `extra_delay` = interval value | safety rule `b ≥ μ·(τ_evict + τ_load + Δt)` with μ from `SGLANG_TF_FIX_CONS` or `--kv-offload-buffer-conservativeness` | `SGLANG_TF_FIX_CONS` |
| **I10** (found in this round) | if victims are released and the incoming request is still not admitted, `get_new_batch_prefill` returns before `preempt_list` is re-queued: **victims are lost**. This is latent in upstream's count path too. | re-queue victims before the early return; counter `requeue_without_admission`; retry outcomes counted as `mem_retry_*` | active with fix |

`priority = −buffered_seconds` (the `tf_diag` diagnostic from round 2) is **not** this algorithm. The fix adds the Eq. 1
weight, the predicted buffer, the safety rule, the switch-cost model, the working-set cap, all-or-nothing selection and
KV reuse.

## 3. Paper mechanisms: implementation status in Fixed TokenFlow

| Mechanism (paper section) | Status | Notes |
|---|---|---|
| Buffer tracking in wall-clock time (§3.2) | **complete** | per request, rate = consumption speed (`--kv-offload-default-output-speed` or per-request) |
| Utility / urgency (§4.2.2, Eq. 1) | **complete (re-interpreted sign)** | γ, τ, α configurable |
| Working set `W_static = ⌊M/β⌋` (§4.2.1) | **partial** | `M` = GPU + host token capacity, β = mean live request footprint. Blocks admitting *new* requests by preemption once running ≥ W_static. The dynamic `W_sched` (λ) shrink is not implemented. |
| Buffer-safety admission `b ≥ μ·r·(τ_evict+τ_load+τ_sched)` (§4.2.3) | **complete** | the rule uses seconds, so it equals the paper's token form divided by r |
| Greedy victim selection (§4.2.3) | **complete** | largest buffer first among safe candidates; all-or-nothing (never a partial preemption) |
| Local search (adjacent swap) | **missing** | the greedy order is already sorted by the only score used, so a swap pass would change nothing without a second objective term. Recorded rather than faked. |
| I/O vs recompute (`t_overhead = min(t_IO, t_recompute)`) | **partial** | used in the *cost model* (safety, cost-aware variant). At resume, SGLang always loads the host prefix through HiRadix; recomputation is not chosen explicitly. |
| Schedulability test `Σ r_i ≤ Γ`, FCFS fallback (§4.3) | **partial, off by default** | logic implemented and tested. Γ (generation capacity) is not measured online, so `SGLANG_TF_FIX_SCHEDULABILITY=0` in formal runs unless Γ is calibrated. |
| Write-through (SyncCache) (§5) | **complete (upstream)** | `SGLANG_ENABLE_SYNC_CACHE=1` |
| Synchronous chunked writing, dynamic chunk sizing (§5) | **missing in fix / as in official** | not changed; profiled separately (§5 profiling task) |
| Buffer-aware write prioritization (§5) | **missing** | write order is HiCache's |
| Load–evict overlap (§5) | **as in official** | HiCache streams; measured, not modified |

## 4. Innovation variants (same module, off by default)

| Variant | Switch | Effect |
|---|---|---|
| Hysteresis | `SGLANG_TF_FIX_HYST` (utility units) | preempt only if `u_in − u_victim > H` |
| Minimum run time | `SGLANG_TF_FIX_MIN_RUN_S` | a request admitted < T s ago is not a victim |
| Waiting aging | `SGLANG_TF_FIX_AGING_PER_S`, `_AGING_CAP` | preempted waiting requests gain utility over time (anti-starvation) |
| Victim cooldown | `SGLANG_TF_FIX_COOLDOWN_S` | a resumed victim is protected for T s (anti ping-pong) |
| Cost-aware | `SGLANG_TF_FIX_COST_AWARE` (utility per second) | the gain must exceed `k · (t_evict + t_load)` |

Relation to Track B's `20-innovation.patch`: same ideas (BufferClock = our tracker, aging bonus, hysteresis margin). Her
patch is built on `paper_v1` and keeps the official objective. Ours sits on the fixed selection path. Both are
reported; parameters are chosen once from calibration runs and then frozen for formal evaluation.

## 5. Observability

- `SGLANG_TF_FIX_TRACE=<file>` writes JSONL events: `preempt` (incoming, victims with buffer, KV length, switch cost, path),
  `resume`, `config`, `final` (counters).
- `SGLANG_TF_OVERHEAD_FILE=<file>` gives per-function perf_counter accumulators (calls, total, max) every 30 s. It works for
  official, SGLang and fix runs, for §7.6. Tracing overhead is measured by running with and without it.

## 6. Known limits

- TP = PP = DP = 1 only (asserted). Priority scheduling must be on.
- `bytes_per_token` is read from the KV pool. If unavailable, it falls back to 131072 (Llama-3-8B fp16: 32 layers × 8 KV heads ×
  128 dim × 2 (K, V) × 2 B).
- The resume path relies on HiRadix prefix matching. If the host pool evicts the inserted prefix before resume, the victim
  recomputes. This is visible as `cached_tokens` < KV length at resume.

## 7. Incidents (kept for the reliability record)

| Date | What | Effect | Fix |
|---|---|---|---|
| 2026-12-08 00:08 (job 1937312, tree `tffix_72f7d1800`) | Scheduler exception at the first victim **resume**: trace code evaluated `prefix_indices or []`; `prefix_indices` is a multi-element tensor → `RuntimeError: Boolean value of Tensor ... ambiguous` | server died in rep 0 of `count tf_fix` (1/16 ok; reps 1–2 had no server). The preemption itself had worked: 8 victims with 20.7–22.1 s of server buffer. All `tf_fix*` runs of that job are **invalid** (`results/r3_fig6/INVALID_tf_fix_runs.txt` on HPC); job cancelled after 16 min | `ac892eaf5`: `_len()` helper, every trace event built inside `trace_safe` (errors only counted as `trace_errors`), regression tests with a tensor-like object. Rerun on tree `tffix_ac892eaf5` (job 1937411) |
| 2026-12-08 00:14 (job 1937394) | list parameters with spaces lost in `submit.sh`'s command line → `count: command not found` | failed after 0 s, no cost | comma-separated list parameters (`6cd3109e6`) |

- **I11 — KV accounting leak on the memory path (jobs 1937411 `mem tf_fix_noinsert`, 1937620 `burst_short tf_fix`,
  trees `tffix_7112d0480` and older).** The scheduler aborted with `token_to_kv_pool_allocator memory leak detected`
  (protected 1,025 / 1,546 tokens at idle). Cause: on the NO_TOKEN path the waiting request's prefix is matched
  (`init_next_round_input`) but not locked; `release_req` of the victims evicts from the tree right away, so the
  prefix could be evicted and the retried `add_one_req` admitted stale prefix slots. Fix: lock `req.last_node` while
  victims are released (`lock_prefix`, switch `SGLANG_TF_FIX_LOCK_PREFIX`, default on; unit test
  `test_preempt_locks_waiting_prefix_while_victims_are_released`). The count path is unaffected (the scheduler
  re-matches the prefix after it). All Fixed TokenFlow results from earlier trees are kept but labelled "pre-I11";
  the formal Fixed TokenFlow results are rerun on the corrected tree.

- **I12 — duplicate admission on the memory path (the real cause of the aborts; I11 was a wrong diagnosis).**
  Jobs 1937671, 1937691, 1937695, 1937714 on `tffix_75c994771` still aborted: `memory leak detected` at idle and
  `AssertionError: Only MambaRadixCache allow freeing before alloc` in `release_req` of a victim. Evidence: the
  server log of the no-offload abort shows `#new-seq: 2, #new-token: 2, #cached-token: 2492` = the same request
  (prefix 1,246) admitted twice in one prefill batch, and the KV of such a request grew at ~2× the decode rate
  until its next preemption released it twice. Cause: `PrefillAdder.add_one_req` appends the request and then
  returns `budget_state()`, which is `NO_TOKEN` when the token budget is used up after this admission. The
  memory-path hook treated that `NO_TOKEN` as "not admitted", preempted victims and called `add_one_req` again,
  which admitted the request a second time. Fix: preempt on the memory path only if the request was not appended
  (`len(can_run_list)` unchanged, scheduler) and refuse in `tokenflow_fix.preempt` if it is already in
  `can_run_list` (counter `preempt_skip_admitted`, test `test_preempt_refuses_a_request_already_admitted_in_this_pass`).
  The I11 prefix lock is kept (harmless, avoids evicting the prefix that the retry is about to reuse) but it did
  not cause the aborts.
  Impact check on earlier data: a duplicated request always aborted the server within ~1 s (KV-growth check over
  all fix traces: rates ≈ 2× the median occur only right before an abort). Servers without an abort (tf_fix,
  h05, μ/Δt sweep, rates, memtight tf_fix) have `mem_retry_OTHER` = 0. At most ~10 % of their victims were
  re-queued in a pass that admitted something, which is the upper bound for needless preemptions. These results
  are kept, labelled pre-I12, and checked against a same-node tf_fix reference rerun on the I12 tree.

### I13 — write-back crash in the official HiCache (2026-12-08)

- **Symptom.** `AssertionError: parent does not have child key` in `HiRadixCache.evict_host`, called from
  `load_back → evict → write_backup(write_back=True)`. It occurred only with `--hicache-write-policy write_back`, on
  burst_long:
  - job 1939793, key 315;
  - job 1944409, key 2038, after I13 a/b.
- **Cause found (a).** `load_back` locked only the device ancestor. Its own `evict()` writes victims back to host and
  can call `evict_host`, which may free exactly the host nodes being loaded. The freed node keeps its `parent`
  pointer, later re-enters `evictable_host_leaves`, and the next `evict_host` asserts. Reproduced in
  `test_official_write_back_frees_the_host_nodes_being_loaded`.
- **Latent failure (b).** When `write_backup` finds no host room it returns 0, but the node was still queued for
  write-back, and `assert node.backuped` would fail.
- **Remaining source (c).** Job 1944409 crashed again with (a) and (b) in place, so another path leaves stale entries
  in `evictable_host_leaves`; it is not identified. `evict_host` now checks attachment before freeing and skips a
  detached entry. It is counted and logged as `[TF_FIX] evict_host: skip detached host leaf`.
- **Validation.**
  - Write-back on memtight (nsys job 1944396): no crash.
  - Burst_long × 3 (job 1944989): no crash; the guard fired once.
  - burst_short / memtight write-back runs were unaffected before and after.
- **Scope.** I13 does not touch the scheduler. Write-through behaviour is unchanged: the CPU test runs it with the
  switch on and off. No main-result system uses write-back.
