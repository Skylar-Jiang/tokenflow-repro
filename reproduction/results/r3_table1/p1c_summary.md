| workload    | system           |   reps |   eff_tput |   eff_tput_sd |   mean_ttft_s |   p99_ttft_s |   total_rebuffer_s |   req_with_stall_100ms |   duration_s | host         |
|:------------|:-----------------|-------:|-----------:|--------------:|--------------:|-------------:|-------------------:|-----------------------:|-------------:|:-------------|
| burst_long  | tf_fix           |      3 | 619        |          2.2  |         15.1  |        38.9  |           9.29e+03 |                     80 |        253   | wqd10naf05g7 |
| burst_long  | tf_fix_hs:hs     |      3 | 636        |          1.96 |          9.68 |        20    |           1.01e+04 |                     80 |        263   | wqd10naf05g7 |
| burst_long  | tf_fix_sync:sync |      3 | 637        |          2.94 |          9.74 |        20.6  |           1e+04    |                     80 |        263   | wqd10naf05g7 |
| burst_short | tf_fix           |      3 | 581        |         24.8  |          4.65 |        14.5  |         249        |                     45 |         55.8 | wqd10naf05g7 |
| burst_short | tf_fix_hs:hs     |      3 | 861        |         50.6  |          3.41 |         8.1  |         127        |                     55 |         57.5 | wqd10naf05g7 |
| burst_short | tf_fix_sync:sync |      3 | 853        |         42.5  |          3.46 |         8.18 |         150        |                     56 |         57.4 | wqd10naf05g7 |
| poisson2    | tf_fix           |      3 | 696        |         13.1  |         14.6  |        37.2  |           2.67e+03 |                    180 |        179   | wqd10naf05g7 |
| poisson2    | tf_fix_hs:hs     |      3 | 916        |         19.1  |          8.48 |        22.8  |           4.47e+03 |                    176 |        183   | wqd10naf05g7 |
| poisson2    | tf_fix_sync:sync |      3 | 914        |         22.5  |          8.5  |        20.9  |           4.77e+03 |                    180 |        184   | wqd10naf05g7 |
| poisson4    | tf_fix           |      3 | 711        |          8.88 |         29.5  |        68    |           6.58e+03 |                    194 |        176   | wqd10naf05g7 |
| poisson4    | tf_fix_hs:hs     |      3 |   1.04e+03 |         30.3  |         10.2  |        34    |           1.15e+04 |                    199 |        180   | wqd10naf05g7 |
| poisson4    | tf_fix_sync:sync |      3 |   1.01e+03 |         34.5  |          9.99 |        32.6  |           1.19e+04 |                    200 |        183   | wqd10naf05g7 |