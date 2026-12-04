# Andes on SGLang

This independent patch targets TokenFlow `2f2ec646a0ab495df9262d961c5ad30743bf49b4`. It embeds the Apache-licensed scoring and context-block helpers from [Andes 3cc5c845](https://github.com/AmberLJC/vllm-0.6.1/tree/3cc5c8458bd2a2744b8392ab6aa311c645105655). It uses the existing SGLang CUDA environment. No additional serving framework is required.

```sh
git apply --check "$TRACK_B/patches/10-andes.patch"
git apply "$TRACK_B/patches/10-andes.patch"
export PYTHONPATH="$PWD/python" MODEL=/path/to/Llama-3-8B-Instruct
export TOKENFLOW_TRACK_B_TRACE=/tmp/andes-events
bash "$TRACK_B/andes/launch.sh" --dtype bfloat16 --max-running-requests 16
```

Set KV capacity, chunking and prefill through the launch options used by the other native Linux groups. The port retains the existing recomputation path in `PrefillAdder.preempt_to_schedule`. Use TP=1 for the test procedure. Disable event recording for formal performance measurements.

## Audit and change

The prior 2,208 decision samples yielded zero victim proposals. A wider scan including smoke found 221 decisions with waiting work and occupancy of at least 0.9. The adapter's refiner can prohibit replacements when low-percentile slack is exhausted. Its former reference solver was block-budgeted, so it could keep every incumbent even though the SGLang running-slot cap prevented admission. Native prefill has a second feasibility check based on the incoming context and estimated generation reservation. The old logs recorded proposals only, so they cannot establish individual prefill shortfalls.

The adapter keeps the reference QoE estimator and slack/cost budget. It ranks QoE gain per block once, protects incumbents outside the refiner's reconsideration set, and packs with both slot and cache bounds. Slot saturation can trigger scheduling below 90% KV occupancy. The official approximation also models batch-dependent latency and all-request overhead. The local adapter keeps the reference latency proxy and the reference refiner heuristic. It records planning, proposed victims, native admission shortfalls and committed preemptions separately. Waiting-order changes remain possible below the pressure thresholds.

## Directed check

For the local Qwen-sized test, launch with `--dtype half --max-running-requests 4 --max-total-tokens 8192 --chunked-prefill-size 512`. With aiohttp and numpy installed, run

```sh
python "$TRACK_B/andes/directed.py" http://127.0.0.1:31000 /tmp/andes-directed
```

Four incumbents generate 650 tokens before the urgent request arrives. Five streams must complete with exact lengths. Inspect `andes_plan`, `andes_rejected` and `andes_preempt` in the optional trace. The [local evidence](verified-5060.json) records two committed preemptions and all five completed streams. For Llama-3-8B, use the same directed structure after calibrating memory and slot limits. Capture any plan rejected by prefill before running the formal matrix.

[Andes §4](https://arxiv.org/html/2404.16283v2#S4)
