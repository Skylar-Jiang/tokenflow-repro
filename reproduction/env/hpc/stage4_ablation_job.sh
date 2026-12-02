#!/usr/bin/env bash
# HPC: ablation + chunked baseline on the true 24 GB card (same protocol as stage4_job.sh)
export SYSTEMS="sglang_priority sglang_chunked"
exec bash "$REPRO_ROOT/TokenFlow/reproduction/env/hpc/stage4_job.sh"
