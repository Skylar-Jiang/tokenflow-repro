#!/usr/bin/env bash
# HPC login-node probe (no Slurm job, no cost)
hostname; df -h ~ | tail -1; ls ~
which conda python3 2>/dev/null; python3 --version
module avail 2>&1 | grep -i -E "anaconda|miniconda|conda|cuda|python" | head -20
for u in https://repo.huaweicloud.com/repository/pypi/simple/pip/ https://www.modelscope.cn https://hf-mirror.com https://pypi.org/simple/pip/; do
  echo "$u $(curl -s -o /dev/null -m 10 -w '%{http_code} %{time_total}' $u)"; done
sinfo -p gpu_4090 -o "%P %a %D %T %G" | head -5
squeue -u "$USER"
quota -s 2>/dev/null | tail -3
