#!/usr/bin/env bash
# BurstGPT trace replay on one persistent server (Track A, 8B). Uses Track B's replay tool UNMODIFIED
# ($TRACKB_TOOLS/burstgpt/replay.py, commit 8070c0f) with fixtures frozen by her prepare.py for the Llama-3 tokenizer.
# Usage: burstgpt_block.sh SYSTEM "FIXTURE_NAMES" "REPS" [COMPRESSION] [TAG]
#   FIXTURE_NAMES: basenames in $BURST_FIXTURES (e.g. "winA winB"); COMPRESSION default 1 (original timing)
# Per run: meta.json, requests.jsonl/summary.jsonl (replay), server.log segment (queue/running timeline from the
# scheduler's batch log lines, decode retractions), monitor.csv (1 Hz GPU/host), gpu_foreign.log, DONE.
# --enable-metrics is deliberately NOT used: it kills the scheduler when priority scheduling is on (Stage 2).
set -uo pipefail
SYSTEM=$1; FIXES=$2; REPS=$3; COMP=${4:-1}; TAG=${5:-}
REPO="${REPO:-$REPRO_ROOT/TokenFlow}"; R="$REPO/reproduction"
source "$R/configs/common.env"; source "$R/configs/systems.env"
log() { echo "[$(date -Is)] $*"; }
: "${BURST_FIXTURES:?}" "${TRACKB_TOOLS:?}" "${RAW_DIR:?}"
PY="$ENV_PREFIX/bin/python"
todo=0
for f in $FIXES; do for rep in $REPS; do
  [[ -f "$RAW_DIR/burst_${f}__${SYSTEM}__r${rep}${TAG:+__$TAG}/DONE" ]] || todo=1; done; done
(( todo )) || { log "skip $SYSTEM $TAG (done)"; exit 0; }
SD="$RAW_DIR/_servers/${SYSTEM}${TAG:+_$TAG}_$(date +%H%M%S)"
log "start server $SYSTEM $TAG"
bash "$R/scripts/server_ctl.sh" start "$SYSTEM" "$SD" || { bash "$R/scripts/server_ctl.sh" stop "$SD"; exit 3; }
SP=$(cat "$SD/server.pid")
grep -a -m1 "max_total_num_tokens" "$SD/server.log" || { log "no KV pool line in our server log -> not our server, abort"; bash "$R/scripts/server_ctl.sh" stop "$SD"; exit 3; }
kill -0 "$SP" 2>/dev/null || { log "server process gone -> abort"; exit 3; }
# identical KV budget on every node: 23 GB-variant 4090 nodes give a smaller pool at the same MEM_FRAC (job 1926271)
grep -a -q "max_total_num_tokens=$MAX_TOTAL_TOKENS," "$SD/server.log" || { log "KV pool != $MAX_TOTAL_TOKENS -> abort block"; bash "$R/scripts/server_ctl.sh" stop "$SD"; exit 6; }
# warm-up fixture: 8 short requests at t=0 (synthetic ids), then the replay flushes the cache itself
WARM="$RAW_DIR/_warm.jsonl"
[[ -f "$WARM" ]] || "$PY" -c "
import json,random; r=random.Random(7)
with open('$WARM','w') as f:
  for i in range(8): f.write(json.dumps(dict(rid=f'warm-{i}',input_ids=[r.randrange(1000,100000) for _ in range(256)],output_len=64,arrival_offset_s=0,output_speed=20))+'\n')"
for f in $FIXES; do for rep in $REPS; do
  RUN_ID="burst_${f}__${SYSTEM}__r${rep}${TAG:+__$TAG}"; RD="$RAW_DIR/$RUN_ID"
  [[ -f "$RD/DONE" ]] && { log "skip $RUN_ID"; continue; }
  kill -0 "$SP" 2>/dev/null || { log "server died -> stop block"; break 2; }
  avail=$(free -m | awk '/^Mem:/{print $7}'); (( avail >= 25000 )) || { log "host available ${avail} MiB -> stop block"; break 2; }
  rm -rf "$RD"; mkdir -p "$RD"; cd "$RD"
  mkdir -p "$RD/warm_out" && "$PY" "$TRACKB_TOOLS/burstgpt/replay.py" "$WARM" "$RD/warm_out" "http://127.0.0.1:$PORT" warm > warmup.log 2>&1 || true
  rm -rf "$RD/warm_out"; mkdir -p "$RD/replay"
  LOG_OFF=$(stat -c %s "$SD/server.log")
  ( echo "ts,gpu_mem_used_mib,gpu_util,host_used_mib,host_avail_mib"
    while [[ ! -f "$RD/.stop" ]]; do
      g=$(nvidia-smi -i "$GPU_ID" --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits | tr -d ' ')
      h=$(free -m | awk '/^Mem:/{print $3","$7}'); echo "$(date +%s.%N),$g,$h"; sleep 1; done ) > monitor.csv &
  MON=$!
  ( while [[ ! -f "$RD/.stop" ]]; do
      echo "$(date +%s) $(bash "$R/scripts/gpu_guard.sh" "$(ps -o pgid= -p "$SP" | tr -d ' ')" 2>/dev/null)"; sleep 5; done ) > gpu_foreign.log &
  FG=$!
  FIX="$BURST_FIXTURES/$f.jsonl"
  cat > meta.json <<EOF
{"run_id": "$RUN_ID", "system": "$SYSTEM", "workload": "burst_$f", "rep": $rep, "extra_tag": "$TAG",
 "fixture": "$f", "fixture_sha256": "$(sha256sum "$FIX" | cut -d' ' -f1)", "compression": $COMP,
 "gpu_host": "$(hostname)", "gpu_id": "$GPU_ID", "gpu_name": "$(nvidia-smi -i "$GPU_ID" --query-gpu=name,memory.total --format=csv,noheader)",
 "model": "$MODEL_NAME", "dtype": "$DTYPE", "output_speed": 20, "seed": $SEED,
 "mem_frac": $MEM_FRAC, "max_total_tokens": $MAX_TOTAL_TOKENS, "max_running": $MAX_RUNNING,
 "server_args": "$(tr '\n' ' ' < "$SD/server_args.txt")", "pythonpath": "${PYTHONPATH:-}",
 "src_commit": "$(cat "$REPO/REPRO_SRC_COMMIT" 2>/dev/null)", "replay_tool": "track-b 8070c0f replay.py",
 "wall_start": "$(date +%s.%N)", "started": "$(date -Is)"}
EOF
  log "$RUN_ID"
  "$PY" "$TRACKB_TOOLS/burstgpt/replay.py" "$FIX" "$RD/replay" "http://127.0.0.1:$PORT" "$RUN_ID" --compression "$COMP" > replay.log 2>&1
  rc=$?
  touch "$RD/.stop"; wait $MON $FG 2>/dev/null
  tail -c +$((LOG_OFF + 1)) "$SD/server.log" > server.log
  mv replay/requests.jsonl replay/summary.jsonl . 2>/dev/null; rmdir replay 2>/dev/null
  echo "$(date -Is) rc=$rc" > replay_rc.txt
  # replay.py exits 1 if any stream is incomplete. Keep the run if every fixture request has a record (failures are
  # counted by the analysis as n_failed and reported); no records at all (e.g. server gone) -> no DONE.
  nrec=$(grep -c . requests.jsonl 2>/dev/null || echo 0); nfix=$(grep -c . "$FIX")
  nfail=$(grep -c '"success": false' requests.jsonl 2>/dev/null || echo 0)
  echo "records=$nrec fixture=$nfix failed=$nfail" >> replay_rc.txt
  if (( nrec == nfix )) && kill -0 "$SP" 2>/dev/null; then date -Is > DONE; else log "replay incomplete for $RUN_ID (kept, no DONE)"; fi
  tail -1 replay.log | cut -c1-300
done; done
bash "$R/scripts/server_ctl.sh" stop "$SD"; gzip -f "$SD/server.log" 2>/dev/null
