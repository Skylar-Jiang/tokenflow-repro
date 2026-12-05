#!/usr/bin/env bash
# Submit one billed job following D:\research-competitions\hpc\README.md: hold the shared lock, register a
# 'reserved' row with the worst-case cost in jobs.tsv, submit, then record the Job ID ('submitted').
# Usage (WSL): submit.sh TIME_LIMIT(HH:MM:SS) BALANCE_CNY DESCRIPTION -- COMMAND...
set -euo pipefail
TL="$1"; BAL="$2"; DESC="$3"; shift 4
HPC=/mnt/d/research-competitions/hpc; P=/data/run01/scxn595/tokenflow-repro
IFS=: read -r h m s <<<"$TL"; hours=$(python3 -c "print(round(int('$h')+int('$m')/60+int('$s')/3600,4))")
cost=$(python3 -c "print(round($hours*2.52,2))")
exec 9>"$HPC/.submission.lock"; flock -x 9
now=$(date -u +%Y-%m-%dT%H:%M:%SZ)
row_prefix="$now	TokenFlow-repro:$DESC	OS-course-TokenFlow	bscc-n56r5"
printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$row_prefix" "PENDING" "reserved" \
  "1x RTX 4090; 6 CPU; default 250GB RAM" "$TL" "$cost" "$BAL" "$now (HPC use requested by user in chat; balance figure is a ledger estimate)" "" "" "" "" "$P/logs" >> "$HPC/jobs.tsv"
jid=$(papp_cloud ssh scxn595@bscc-n56r5 "cd $P && sbatch --parsable --time=$TL ${SBATCH_EXTRA:-} TokenFlow/reproduction/env/hpc/job.sbatch $*" 2>/dev/null | grep -E '^[0-9]+$' | tail -1 || true)
if [[ -n "$jid" ]]; then
  sed -i "s#^$now\tTokenFlow-repro:$DESC\(.*\)\tPENDING\treserved#$now\tTokenFlow-repro:$DESC\1\t$jid\tsubmitted#" "$HPC/jobs.tsv"
  echo "submitted $jid (max $cost CNY)"
else
  sed -i "s#^$now\tTokenFlow-repro:$DESC\(.*\)\tPENDING\treserved#$now\tTokenFlow-repro:$DESC\1\tNONE\tsubmit_failed_released#" "$HPC/jobs.tsv"
  echo "submit failed"
fi
flock -u 9
tail -1 "$HPC/jobs.tsv"
