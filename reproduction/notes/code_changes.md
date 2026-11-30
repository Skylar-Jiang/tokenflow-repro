# Changes to upstream source (relative to SJTU-RTEAS/TokenFlow@2f2ec646a)

`git diff 2f2ec646a..HEAD -- python/` shows exactly these. No change touches the scheduling algorithm or the
KV-cache logic used in the performance runs.

| Commit | Files | Change | Why | Affects Stage-4 performance runs? |
| --- | --- | --- | --- | --- |
| `5b308c95e` fix(bench) | `python/sglang/bench_serving.py` | `_serialize_request_outputs` takes the format from the final file suffix instead of the `.tmp` temp file | Upstream bug: `--save-request-outputs` always failed ("Unsupported request outputs file extension: .tmp"), so per-request outputs (needed for effective throughput) were never written | Benchmark client only (enables the output file) |
| `3a543df98` debug(repro) | new `python/sglang/srt/repro_trace.py`; guarded hooks in `mem_cache/hiradix_cache.py` (`write_backup`, `_evict_backuped`, `_evict_regular`, `load_back`), `managers/schedule_policy.py` (`preempt_to_schedule`), `managers/scheduler.py` (after `policy.compute`) | Append JSON events to `$SGLANG_REPRO_TRACE_FILE.<pid>` | Stage-5 evidence for preemption and KV migration | No: every hook is `if _repro_trace.ENABLED:` and the env var is unset in Stage 4 (only a module-level boolean check) |
| `4c105892f` experiment(variant) | `managers/scheduler.py` | With `SGLANG_REPRO_WALLCLOCK_DECAY=1`: buffer decays by real elapsed seconds; reschedule interval read as milliseconds (gating and prediction horizon) | Test whether the tick-unit decay (Stage 0/5 finding) explains the missing gains; labelled extension `tokenflow_wallclock` | No: off unless the env var is set (only in the extension system) |

Upstream configuration/tooling issues worked around **without** code changes:
- `--enable-metrics` + priority scheduling (forced by `paper_v1`) crashes the scheduler (`ValueError: Incorrect label
  names` in `metrics_collector`) → `--enable-metrics` not used for any system.
- `--enable-hierarchical-cache` silently disables piecewise CUDA graphs → disabled for all systems.
- The official `random` dataset draws lengths uniformly from [0.2·L, L] → `scripts/bench_paper.py` swaps in a
  normal sampler (paper text) by monkey-patching at runtime, leaving `bench_serving` itself unchanged.
- Upstream `.gitignore` hides `env/`, `*.log`, `*.csv`, … → `reproduction/.gitignore` re-includes them.
