# Scheduling mechanism probes

Use a clean TokenFlow worktree at `2f2ec646a0ab495df9262d961c5ad30743bf49b4`. Dependencies are the native CUDA/SGLang environment, TP=1 and FCFS priority scheduling. Replay and analysis use aiohttp, numpy and matplotlib.

```sh
git apply --check "$TRACK_B/patches/20-innovation.patch"
git apply "$TRACK_B/patches/20-innovation.patch"
export PYTHONPATH="$PWD/python"
python "$TRACK_B/innovation/test_controls.py"
ENGINE="$PWD" MODEL=/path/to/local-small-model OUTPUT=/tmp/tb-controls \
  bash "$TRACK_B/innovation/run-directed.sh"
python "$TRACK_B/innovation/measure.py" /tmp/tb-controls
```

- `SGLANG_TB_HYSTERESIS_MARGIN` adds a minimum gap to the native priority threshold. The trace records holds inside the margin and committed replacements.
- `SGLANG_TB_AGING_PER_S` and `SGLANG_TB_AGING_CAP` add a bounded waiting bonus to FCFS ranking and admission. The cap leaves large priority gaps intact, so it cannot guarantee starvation freedom.
- `SGLANG_TB_WALL_BUFFER=1` accounts elapsed monotonic time per request after first production. It drains each interval once, floors buffer occupancy at zero and accumulates the remainder as rebuffer time. The scheduler tick interval stays fixed.

The directed fixture submits an urgent priority-11 request after four incumbents reach 650 generated tokens. The native threshold is 10. A long policy interval isolates explicit priorities. The [initial pilot](initial-probe-5060.json) used a shorter interval and recorded no hysteresis holds. The [recheck](verified-5060.json) records the isolated intervention. The fixture and quotas target the local Qwen model.

Measured outcomes include committed victims, CPU time in the native preemption handler, victim delay to the next SSE token, submitted KV transfer bytes, P99 TTFT, rebuffer time, worst completion time and Jain's index for incumbent completion rates. The client gap includes queue wait, recompute and delivery. Four incumbents are a functional fairness probe. Repeated 8B burst and sustained-load tests are needed for performance and starvation claims.

For native Linux Llama-3-8B, start with the calibrated BF16 serving command and enable one set of variables per comparison cell. The patch applies independently of Table 2 and Andes.
