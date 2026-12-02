# Stage 4 on a true 24 GB RTX 4090 (Paratera HPC, personal account) — 2026-12-02

**Platform**: Paratera BSCC-N56R5 `gpu_4090` partition, one exclusive RTX 4090 per job (6 CPU, 60 000 MB RAM),
PCIe Gen4 x16. Same software (lab conda env shipped as a tarball, TokenFlow source via `PYTHONPATH`, a trimmed CUDA
12.4 toolkit for JIT kernels — compute nodes have no internet/nvcc), same model (SHA256-verified), same workloads,
seed, warmup + `flush_cache` protocol and analysis as the lab runs (`notes/stage4_results.md`).

**KV budget**: on a 24,564-MiB card SGLang's own default is `mem_fraction_static=0.847` → **37,215** KV tokens
(job 1903726), which validates the lab emulation (37,225 tokens, 0.03 % apart). Some nodes expose only 23,028 MiB
(default → 26,869 tokens, job 1907657), so all HPC runs use `--mem-fraction-static 0.875 --max-total-tokens 37215`;
every job's smoke run asserts `max_total_num_tokens=37215` before measuring. TokenFlow host pool 32 GiB.

## Results: SGLang vs TokenFlow (job 1907914, 3 reps each, no foreign GPU process)

| workload | system | Eff. thpt (tok/s) | Raw thpt (tok/s) | Mean TTFT (s) | P50 TTFT (s) | P99 TTFT (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Burst short (60) | SGLang | 304.7 ± 1.1 | 1002.2 ± 2.7 | 15.6 | 23.9 | 28.1 |
| | TokenFlow | **345.4 ± 5.5 (+13.4 %)** | 1051.8 (+4.9 %) | 13.3 (−14.9 %) | **2.8 (−88.2 %)** | 30.8 (+9.9 %) |
| Burst long (80) | SGLang | 233.7 ± 1.4 | 621.8 ± 2.3 | 84.2 | 92.6 | 189.7 |
| | TokenFlow | **262.3 ± 2.8 (+12.2 %)** | 637.2 (+2.5 %) | 67.4 (−19.9 %) | 56.2 (−39.2 %) | **151.3 (−20.3 %)** |
| Poisson λ=2 (200) | SGLang | 416.5 ± 6.7 | 1085.8 | 24.8 | 20.3 | 58.4 |
| | TokenFlow | 423.1 ± 17.5 (+1.6 %) | 1096.3 (+1.0 %) | 26.1 (+5.0 %) | 20.2 | 63.4 (+8.5 %) |
| Poisson λ=4 (200) | SGLang | 452.5 ± 0.1 | 1105.2 | 41.6 | 38.9 | 95.2 |
| | TokenFlow | 448.9 ± 3.9 (−0.8 %) | 1114.3 (+0.8 %) | 45.6 (+9.6 %) | 45.9 (+18.0 %) | 101.3 (+6.4 %) |

## Comparison with the lab (24 GB-equivalent) runs

| | lab: TokenFlow vs SGLang | HPC true 24 GB: TokenFlow vs SGLang |
| --- | --- | --- |
| Burst short, eff. thpt / P50 TTFT | +32.0 % / −89 % | +13.4 % / −88 % |
| Burst long, eff. thpt / P99 TTFT | +10.3 % / −20.7 % | +12.2 % / −20.3 % |
| Poisson λ=2 / λ=4, eff. thpt | −0.2 % / +2.3 % | +1.6 % / −0.8 % |

The conclusions hold on the paper's hardware: clear gains for bursts (especially median TTFT and long bursts),
no gain under Poisson arrivals. The smaller burst-short gain comes from the baseline: SGLang ran in its
"fast mode" in all three HPC repetitions (raw ≈ 1000 tok/s, P99 TTFT 28 s; seen in 1 lab run), the bimodal
behaviour already noted in `stage6_results.md`.

## Pending
- Job 1912173 (SGLang + priority scheduling ablation, SGLang-chunked baseline; ≤ 6.30 CNY) was running when the
  papp_cloud login expired; its results are to be pulled after re-login. Raw HPC data will then be compacted into
  `results/hpc4090/`.
