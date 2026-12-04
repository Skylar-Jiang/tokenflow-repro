# Portable Table 2 controls

Apply against official TokenFlow commit `2f2ec646a0ab495df9262d961c5ad30743bf49b4`. Use a clean worktree and the existing CUDA/SGLang environment. The same patch applies to the team's corresponding official code; check before applying on a divergent checkout.

```sh
git worktree add --detach /tmp/tokenflow-table2 2f2ec646a0ab495df9262d961c5ad30743bf49b4
cd /tmp/tokenflow-table2
git apply --check "$TRACK_B/patches/01-host-pool.patch" "$TRACK_B/patches/02-table2.patch"
git apply "$TRACK_B/patches/01-host-pool.patch" "$TRACK_B/patches/02-table2.patch"
# Optional functional tracing, with an absolute writable output prefix on every rank
git apply "$TRACK_B/patches/03-table2-observability.patch"
export PYTHONPATH="$PWD/python" MODEL=/path/to/Llama-3-8B-Instruct
# Use the same HPC token capacity and other launch options across all four groups.
bash "$TRACK_B/table2/launch.sh" full --dtype bfloat16
bash "$TRACK_B/table2/launch.sh" nooffload --dtype bfloat16
bash "$TRACK_B/table2/launch.sh" nowritethrough --dtype bfloat16
bash "$TRACK_B/table2/launch.sh" nooverlap --dtype bfloat16
```

Run commands sequentially, restarting the server between groups. Set `PYTHON`, `PORT`, `HICACHE_BACKEND` and `HICACHE_RATIO` as needed. Use identical scheduler, request stream, memory budget, chunk size and I/O backend. Confirm actual KV capacity in the logs. The launcher explicitly selects SyncCache in cache-enabled groups and leaves the official tick-based scheduler in all groups.

| Group | Mechanism | Required functional evidence |
| --- | --- | --- |
| full | SyncCache periodic write-through with two streams | Proactive Host backups and H2D cache hits |
| nooffload | Omit hierarchical cache, retain paper_v1 and GPU radix | No Host KV transfer; eviction can require recomputation |
| nowritethrough | SyncCache records radix state; Host writes occur on eviction/retraction | Zero proactive writes; write-back and H2D observed |
| nooverlap | Same write-through and cache policy, event fence between transfer streams | Cross-direction operations wait for the preceding transfer |

The `01` patch separately fixes stale host eviction candidates and failed write-back allocation handling. `02` changes the switches alone. `03` records CPU-side successful submission and backup events, not GPU occupation or elapsed transfer time. Use Nsight Systems/CUPTI on the native Linux card to verify actual H2D/D2H overlap in full and its removal in nooverlap. These ablations implement the paper's intended controls at the public SyncCache layer. The paper's original partial-block eviction pipeline is not published at this upstream revision. No WSL mapped allocation, wall-clock scheduler or experimental scoring is needed.

Functional test on a free GPU, with aiohttp and numpy in the existing environment and a writable parent for OUTPUT

```sh
ENGINE=/tmp/tokenflow-table2 OUTPUT=/tmp/table2-check MODEL=/path/to/model \
  bash "$TRACK_B/table2/smoke.sh" full nooffload nowritethrough nooverlap
python "$TRACK_B/table2/check.py" /tmp/table2-check
```

The bundled smoke fixture uses local Qwen-friendly token IDs and an intentionally small 4096-token budget. On RTX 4090 use a calibrated model-appropriate workload and confirm actual active migration before collecting three repeats. Keep tracing disabled for formal timing after validating the switches.

[TokenFlow §5 and §7.6](https://arxiv.org/html/2510.02758v1#S7.SS6)
