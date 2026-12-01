
### burst_long/wallclock

| system | reps | Eff. thpt (tok/s) | Raw thpt (tok/s) | Mean TTFT (s) | P50 TTFT (s) | P99 TTFT (s) | Mean ITL (ms) | Client stall (s, sum) | Req. with stall>100ms | Frac. req. gen<rate | Completed | Failed | Output tokens | GPU mem peak (MiB) | Server RSS peak (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tokenflow_wallclock | 3 | 261.2 ± 3.2 | 676.5 ± 4.9 | 64.0 ± 0.0 | 53.6 ± 0.0 | 145.4 ± 1.1 | 44.4 ± 0.5 | 2792.0 ± 74.3 | 41.7 ± 0.6 | 0.3 ± 0.0 | 80.0 ± 0.0 | 0.0 ± 0.0 | 167456.3 ± 0.6 | 22071.7 ± 3.1 | 35482.3 ± 7.5 |

### burst_short/mixed15x20

| system | reps | Eff. thpt (tok/s) | Raw thpt (tok/s) | Mean TTFT (s) | P50 TTFT (s) | P99 TTFT (s) | Mean ITL (ms) | Client stall (s, sum) | Req. with stall>100ms | Frac. req. gen<rate | Completed | Failed | Output tokens | GPU mem peak (MiB) | Server RSS peak (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sglang | 1 | 285.0 | 1052.7 | 14.6 | 22.1 | 25.7 | nan | 3.3 | 2.0 | 0.0 | 60.0 | 0.0 | 62248.0 | 23349.0 | 4967.0 |
| tokenflow | 1 | 315.0 (+10.5%) | 1102.0 (+4.7%) | 12.6 (-13.8%) | 2.5 (-88.7%) | 29.2 (+13.3%) | nan | 29.5 (+797.5%) | 27.0 (+1250.0%) | 0.1 | 60.0 | 0.0 | 62248.0 | 22075.0 (-5.5%) | 35494.0 (+614.6%) |

### burst_short/spd25

| system | reps | Eff. thpt (tok/s) | Raw thpt (tok/s) | Mean TTFT (s) | P50 TTFT (s) | P99 TTFT (s) | Mean ITL (ms) | Client stall (s, sum) | Req. with stall>100ms | Frac. req. gen<rate | Completed | Failed | Output tokens | GPU mem peak (MiB) | Server RSS peak (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sglang | 3 | 378.8 ± 48.5 | 1008.6 ± 77.3 | 14.8 ± 0.4 | 22.4 ± 0.5 | 32.6 ± 12.0 | 24.4 ± 0.4 | 11.5 ± 7.8 | 10.3 ± 7.5 | 0.0 ± 0.0 | 60.0 ± 0.0 | 0.0 ± 0.0 | 62247.7 ± 0.6 | 23223.7 ± 218.8 | 4982.7 ± 2.5 |
| tokenflow | 3 | 438.3 ± 3.0 (+15.7%) | 1105.8 ± 7.1 (+9.6%) | 12.5 ± 0.2 (-15.7%) | 2.5 ± 0.0 (-89.0%) | 29.0 ± 0.2 (-11.2%) | 26.6 ± 0.1 (+9.2%) | 83.1 ± 4.1 (+619.5%) | 32.3 ± 2.1 (+212.9%) | 0.1 ± 0.0 (+1100.0%) | 60.0 ± 0.0 | 0.0 ± 0.0 | 62247.3 ± 0.6 | 22075.0 ± 0.0 (-4.9%) | 35507.0 ± 3.0 (+612.6%) |

### burst_short/spd30

| system | reps | Eff. thpt (tok/s) | Raw thpt (tok/s) | Mean TTFT (s) | P50 TTFT (s) | P99 TTFT (s) | Mean ITL (ms) | Client stall (s, sum) | Req. with stall>100ms | Frac. req. gen<rate | Completed | Failed | Output tokens | GPU mem peak (MiB) | Server RSS peak (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| sglang | 3 | 479.9 ± 61.4 | 962.7 ± 77.5 | 15.0 ± 0.4 | 22.7 ± 0.5 | 39.7 ± 12.1 | 24.2 ± 0.4 | 27.7 ± 1.7 | 24.7 ± 9.0 | 0.0 ± 0.0 | 60.0 ± 0.0 | 0.0 ± 0.0 | 62247.3 ± 0.6 | 23223.0 ± 218.2 | 4929.0 ± 3.0 |
| tokenflow | 3 | 589.3 ± 0.3 (+22.8%) | 1103.0 ± 0.3 (+14.6%) | 12.6 ± 0.0 (-16.3%) | 2.5 ± 0.0 (-89.2%) | 29.1 ± 0.0 (-26.6%) | 26.6 ± 0.0 (+9.7%) | 119.9 ± 0.4 (+333.0%) | 31.3 ± 2.3 (+27.0%) | 0.1 ± 0.0 (+1100.0%) | 60.0 ± 0.0 | 0.0 ± 0.0 | 62247.3 ± 0.6 | 22075.0 ± 0.0 (-4.9%) | 35460.3 ± 2.5 (+619.4%) |

### burst_short/wallclock

| system | reps | Eff. thpt (tok/s) | Raw thpt (tok/s) | Mean TTFT (s) | P50 TTFT (s) | P99 TTFT (s) | Mean ITL (ms) | Client stall (s, sum) | Req. with stall>100ms | Frac. req. gen<rate | Completed | Failed | Output tokens | GPU mem peak (MiB) | Server RSS peak (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tokenflow_wallclock | 3 | 341.8 ± 0.1 | 1108.7 ± 0.3 | 12.2 ± 0.0 | 2.1 ± 0.0 | 28.9 ± 0.0 | 26.6 ± 0.0 | 29.9 ± 0.3 | 27.7 ± 0.6 | 0.0 ± 0.0 | 60.0 ± 0.0 | 0.0 ± 0.0 | 62247.7 ± 0.6 | 22075.0 ± 0.0 | 35465.3 ± 2.5 |

### poisson2/wallclock

| system | reps | Eff. thpt (tok/s) | Raw thpt (tok/s) | Mean TTFT (s) | P50 TTFT (s) | P99 TTFT (s) | Mean ITL (ms) | Client stall (s, sum) | Req. with stall>100ms | Frac. req. gen<rate | Completed | Failed | Output tokens | GPU mem peak (MiB) | Server RSS peak (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tokenflow_wallclock | 3 | 400.6 ± 5.0 | 1142.1 ± 1.7 | 23.1 ± 0.3 | 19.6 ± 0.5 | 56.9 ± 6.6 | 27.1 ± 0.4 | 196.5 ± 61.6 | 35.3 ± 3.1 | 0.0 ± 0.0 | 200.0 ± 0.0 | 0.0 ± 0.0 | 205703.0 ± 0.0 | 22103.7 ± 28.3 | 35504.7 ± 7.5 |

### poisson4/wallclock

| system | reps | Eff. thpt (tok/s) | Raw thpt (tok/s) | Mean TTFT (s) | P50 TTFT (s) | P99 TTFT (s) | Mean ITL (ms) | Client stall (s, sum) | Req. with stall>100ms | Frac. req. gen<rate | Completed | Failed | Output tokens | GPU mem peak (MiB) | Server RSS peak (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| tokenflow_wallclock | 3 | 427.9 ± 2.6 | 1162.3 ± 3.4 | 41.7 ± 0.0 | 33.6 ± 0.2 | 108.4 ± 0.5 | 33.0 ± 0.7 | 1278.7 ± 143.4 | 44.7 ± 2.1 | 0.1 ± 0.0 | 200.0 ± 0.0 | 0.0 ± 0.0 | 205703.0 ± 0.0 | 22085.7 ± 18.5 | 35532.7 ± 8.5 |
