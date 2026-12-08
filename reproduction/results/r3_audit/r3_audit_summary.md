| job                 |   runs |   done |   not_done |   requests_failed |   runs_on_crashed_server | hosts        | kv_pools          | trees                     | snapshots   |
|:--------------------|-------:|-------:|-----------:|------------------:|-------------------------:|:-------------|:------------------|:--------------------------|:------------|
| r3_burst20          |      4 |      4 |          0 |                 6 |                        0 | wqd10naf05g8 | 37215             |                           | f0990dc1f   |
| r3_burst20fix       |      4 |      4 |          0 |                 2 |                        0 | wqd10nba07g5 | 37215             |                           | 70176e29d   |
| r3_burstfix         |     12 |     12 |          0 |                 0 |                        0 | wqd10naf05g7 | 37215             |                           | 5f7da1a2f   |
| r3_fig2             |     48 |     48 |          0 |                 0 |                        0 | wqd10nba08g4 | 37215             |                           | f0990dc1f   |
| r3_fig2_partial1    |     22 |     21 |          1 |                 0 |                        0 | wqd10nba08g4 | 37215             |                           | f0990dc1f   |
| r3_fig6_calib       |     24 |     24 |          0 |                 0 |                        0 | wqd10naf13g7 | 11000             | tffix_7112d0480           |             |
| r3_fig6_calib_p1    |      6 |      6 |          0 |                 0 |                        0 | wqd10naf13g7 | 11000             | tffix_7112d0480           |             |
| r3_fig6_partial1    |     12 |     12 |          0 |                47 |                        3 | wqd10nba06g2 | 37215             | TokenFlow,tffix_72f7d1800 |             |
| r3_fig6_v2          |     63 |     63 |          0 |                16 |                        3 | wqd10nba07g7 | 11000,16000,37215 | TokenFlow,tffix_ac892eaf5 |             |
| r3_fig6_v2_p2       |     15 |     15 |          0 |                 0 |                        0 | wqd10nba07g7 | 11000             | TokenFlow,tffix_ac892eaf5 |             |
| r3_fig6_v2_partial1 |      3 |      3 |          0 |                 0 |                        0 | wqd10nba07g7 | 11000             | tffix_ac892eaf5           |             |
| r3_fig6_v3          |     54 |     54 |          0 |                56 |                        9 | wqd10naf05g8 | 11000,16000,37215 | TokenFlow,tffix_75c994771 |             |
| r3_fig6_v4          |     36 |     36 |          0 |                 0 |                        0 | wqd10nba07g5 | 11000,16000       | TokenFlow,tffix_a6891546a |             |
| r3_innov_burst      |     26 |     23 |          3 |               122 |                        4 | wqd10naf05g3 | 37215             | TokenFlow,tffix_75c994771 | 75c994771   |
| r3_innov_burst2     |     18 |     18 |          0 |                 0 |                        0 | wqd10nba08g6 | 37215             | tffix_a6891546a           | a6891546a   |
| r3_overhead         |     12 |     12 |          0 |                 0 |                        0 | wqd10nba06g2 | 37215             | tffix_7112d0480           | 7112d0480   |
| r3_p1               |     24 |     24 |          0 |                 0 |                        0 | wqd10nba06g1 | 37215             | TokenFlow                 | 7112d0480   |
| r3_p1b2             |     60 |     36 |         24 |               120 |                       24 | wqd10naf05g7 | 37215             | TokenFlow,tffix_75c994771 | e4adf5a5a   |
| r3_p1c              |     36 |     36 |          0 |                 0 |                        0 | wqd10naf05g7 | 37215             | tffix_a6891546a           | a6891546a   |
| r3_rates2           |     12 |     12 |          0 |                 0 |                        0 | wqd10nba08g4 | 37215             | TokenFlow,tffix_75c994771 | 75c994771   |
| r3_sens2            |     24 |     24 |          0 |                 0 |                        0 | wqd10nba08g4 | 37215             | tffix_75c994771           | 75c994771   |
| r3_t2fix3           |     18 |     15 |          3 |                15 |                        6 | wqd10nae09g4 | 37215             | tffix_a6891546a           | a6891546a   |
| r3_t2fix4           |     18 |     15 |          3 |                12 |                        6 | wqd10nba06g2 | 37215             | tffix_70176e29d           | 70176e29d   |
| r3_t2wb5            |      6 |      6 |          0 |                 0 |                        0 | wqd10nba06g2 | 37215             | tffix_c007c77db           | c007c77db   |
| r3_winb_same        |      9 |      9 |          0 |                 1 |                        0 | wqd10nba07g7 | 37215             |                           | 70176e29d   |

### Runs not finished, with failed requests, or on a server that crashed

| job              | run                                    | done   |   requests |   ok | server_crash   | server                      | tree            |
|:-----------------|:---------------------------------------|:-------|-----------:|-----:|:---------------|:----------------------------|:----------------|
| r3_burst20       | burst_winB_20m__sglang_chunked__r0     | True   |       2658 | 2654 | False          |                             |                 |
| r3_burst20       | burst_winB_20m__tokenflow__r0          | True   |       2658 | 2656 | False          |                             |                 |
| r3_burst20fix    | burst_winB_20m__sglang_chunked__r0     | True   |       2658 | 2657 | False          |                             |                 |
| r3_burst20fix    | burst_winB_20m__tf_fix_sync__r0        | True   |       2658 | 2657 | False          |                             |                 |
| r3_fig2_partial1 | burst120__sglang__r0                   | False  |          0 |    0 | False          | sglang__233559              |                 |
| r3_fig6_partial1 | count__tf_fix/requests_r0              | True   |         16 |    1 | True           | count__tf_fix/server        | tffix_72f7d1800 |
| r3_fig6_partial1 | count__tf_fix/requests_r1              | True   |         16 |    0 | True           | count__tf_fix/server        | tffix_72f7d1800 |
| r3_fig6_partial1 | count__tf_fix/requests_r2              | True   |         16 |    0 | True           | count__tf_fix/server        | tffix_72f7d1800 |
| r3_fig6_v2       | mem__tf_fix_noinsert/requests_r0       | True   |         16 |   16 | True           | mem__tf_fix_noinsert/server | tffix_ac892eaf5 |
| r3_fig6_v2       | mem__tf_fix_noinsert/requests_r1       | True   |         16 |   16 | True           | mem__tf_fix_noinsert/server | tffix_ac892eaf5 |
| r3_fig6_v2       | mem__tf_fix_noinsert/requests_r2       | True   |         16 |    0 | True           | mem__tf_fix_noinsert/server | tffix_ac892eaf5 |
| r3_fig6_v3       | mem__tf_fix_noinsert/requests_r0       | True   |         16 |   16 | True           | mem__tf_fix_noinsert/server | tffix_75c994771 |
| r3_fig6_v3       | mem__tf_fix_noinsert/requests_r1       | True   |         16 |   16 | True           | mem__tf_fix_noinsert/server | tffix_75c994771 |
| r3_fig6_v3       | mem__tf_fix_noinsert/requests_r2       | True   |         16 |    0 | True           | mem__tf_fix_noinsert/server | tffix_75c994771 |
| r3_fig6_v3       | mem__tf_fix_sync/requests_r0           | True   |         16 |   16 | True           | mem__tf_fix_sync/server     | tffix_75c994771 |
| r3_fig6_v3       | mem__tf_fix_sync/requests_r1           | True   |         16 |   16 | True           | mem__tf_fix_sync/server     | tffix_75c994771 |
| r3_fig6_v3       | mem__tf_fix_sync/requests_r2           | True   |         16 |    0 | True           | mem__tf_fix_sync/server     | tffix_75c994771 |
| r3_fig6_v3       | memtight__tf_fix_wb/requests_r0        | True   |         16 |   16 | True           | memtight__tf_fix_wb/server  | tffix_75c994771 |
| r3_fig6_v3       | memtight__tf_fix_wb/requests_r1        | True   |         16 |    8 | True           | memtight__tf_fix_wb/server  | tffix_75c994771 |
| r3_fig6_v3       | memtight__tf_fix_wb/requests_r2        | True   |         16 |    0 | True           | memtight__tf_fix_wb/server  | tffix_75c994771 |
| r3_innov_burst   | burst_short__tf_fix_hs__r0__mixed15x20 | True   |         60 |    0 | True           | tf_fix_hs_mixed15x20_030512 | tffix_75c994771 |
| r3_innov_burst   | burst_short__tf_fix_hs__r1__mixed15x20 | False  |          0 |    0 | True           | tf_fix_hs_mixed15x20_030512 | tffix_75c994771 |
| r3_innov_burst   | burst_winA_p180__tf_fix_sync__r0       | False  |         61 |    0 | True           |                             |                 |
| r3_innov_burst   | burst_winB_p180__tf_fix_hs__r0         | False  |        448 |  448 | True           |                             |                 |
| r3_innov_burst   | burst_winB_p180__tf_fix_hyst__r0       | True   |        448 |  447 | False          |                             |                 |
| r3_p1b2          | burst_long__tf_fix_hs__r0__hs          | False  |          0 |    0 | True           | tf_fix_hs_hs_041419         | tffix_75c994771 |
| r3_p1b2          | burst_long__tf_fix_hs__r1__hs          | False  |          0 |    0 | True           | tf_fix_hs_hs_041419         | tffix_75c994771 |
| r3_p1b2          | burst_long__tf_fix_hs__r2__hs          | False  |          0 |    0 | True           | tf_fix_hs_hs_041419         | tffix_75c994771 |
| r3_p1b2          | burst_long__tf_fix_sync__r0__sync      | False  |          0 |    0 | True           | tf_fix_sync_sync_041050     | tffix_75c994771 |
| r3_p1b2          | burst_long__tf_fix_sync__r1__sync      | False  |          0 |    0 | True           | tf_fix_sync_sync_041050     | tffix_75c994771 |
| r3_p1b2          | burst_long__tf_fix_sync__r2__sync      | False  |          0 |    0 | True           | tf_fix_sync_sync_041050     | tffix_75c994771 |
| r3_p1b2          | burst_short__tf_fix_hs__r0__hs         | False  |         60 |    0 | True           | tf_fix_hs_hs_041419         | tffix_75c994771 |
| r3_p1b2          | burst_short__tf_fix_hs__r1__hs         | False  |          0 |    0 | True           | tf_fix_hs_hs_041419         | tffix_75c994771 |
| r3_p1b2          | burst_short__tf_fix_hs__r2__hs         | False  |          0 |    0 | True           | tf_fix_hs_hs_041419         | tffix_75c994771 |
| r3_p1b2          | burst_short__tf_fix_sync__r0__sync     | False  |         60 |    0 | True           | tf_fix_sync_sync_041050     | tffix_75c994771 |
| r3_p1b2          | burst_short__tf_fix_sync__r1__sync     | False  |          0 |    0 | True           | tf_fix_sync_sync_041050     | tffix_75c994771 |
| r3_p1b2          | burst_short__tf_fix_sync__r2__sync     | False  |          0 |    0 | True           | tf_fix_sync_sync_041050     | tffix_75c994771 |
| r3_p1b2          | poisson2__tf_fix_hs__r0__hs            | False  |          0 |    0 | True           | tf_fix_hs_hs_041419         | tffix_75c994771 |
| r3_p1b2          | poisson2__tf_fix_hs__r1__hs            | False  |          0 |    0 | True           | tf_fix_hs_hs_041419         | tffix_75c994771 |
| r3_p1b2          | poisson2__tf_fix_hs__r2__hs            | False  |          0 |    0 | True           | tf_fix_hs_hs_041419         | tffix_75c994771 |
| r3_p1b2          | poisson2__tf_fix_sync__r0__sync        | False  |          0 |    0 | True           | tf_fix_sync_sync_041050     | tffix_75c994771 |
| r3_p1b2          | poisson2__tf_fix_sync__r1__sync        | False  |          0 |    0 | True           | tf_fix_sync_sync_041050     | tffix_75c994771 |
| r3_p1b2          | poisson2__tf_fix_sync__r2__sync        | False  |          0 |    0 | True           | tf_fix_sync_sync_041050     | tffix_75c994771 |
| r3_p1b2          | poisson4__tf_fix_hs__r0__hs            | False  |          0 |    0 | True           | tf_fix_hs_hs_041419         | tffix_75c994771 |
| r3_p1b2          | poisson4__tf_fix_hs__r1__hs            | False  |          0 |    0 | True           | tf_fix_hs_hs_041419         | tffix_75c994771 |
| r3_p1b2          | poisson4__tf_fix_hs__r2__hs            | False  |          0 |    0 | True           | tf_fix_hs_hs_041419         | tffix_75c994771 |
| r3_p1b2          | poisson4__tf_fix_sync__r0__sync        | False  |          0 |    0 | True           | tf_fix_sync_sync_041050     | tffix_75c994771 |
| r3_p1b2          | poisson4__tf_fix_sync__r1__sync        | False  |          0 |    0 | True           | tf_fix_sync_sync_041050     | tffix_75c994771 |
| r3_p1b2          | poisson4__tf_fix_sync__r2__sync        | False  |          0 |    0 | True           | tf_fix_sync_sync_041050     | tffix_75c994771 |
| r3_t2fix3        | burst_long__tf_fix_wb__r0              | False  |         80 |   65 | True           | tf_fix_wb__140823           | tffix_a6891546a |
| r3_t2fix3        | burst_long__tf_fix_wb__r1              | False  |          0 |    0 | True           | tf_fix_wb__140823           | tffix_a6891546a |
| r3_t2fix3        | burst_long__tf_fix_wb__r2              | False  |          0 |    0 | True           | tf_fix_wb__140823           | tffix_a6891546a |
| r3_t2fix3        | burst_short__tf_fix_wb__r0             | True   |         60 |   60 | True           | tf_fix_wb__140823           | tffix_a6891546a |
| r3_t2fix3        | burst_short__tf_fix_wb__r1             | True   |         60 |   60 | True           | tf_fix_wb__140823           | tffix_a6891546a |
| r3_t2fix3        | burst_short__tf_fix_wb__r2             | True   |         60 |   60 | True           | tf_fix_wb__140823           | tffix_a6891546a |
| r3_t2fix4        | burst_long__tf_fix_wb__r0              | False  |         80 |   68 | True           | tf_fix_wb__221855           | tffix_70176e29d |
| r3_t2fix4        | burst_long__tf_fix_wb__r1              | False  |          0 |    0 | True           | tf_fix_wb__221855           | tffix_70176e29d |
| r3_t2fix4        | burst_long__tf_fix_wb__r2              | False  |          0 |    0 | True           | tf_fix_wb__221855           | tffix_70176e29d |
| r3_t2fix4        | burst_short__tf_fix_wb__r0             | True   |         60 |   60 | True           | tf_fix_wb__221855           | tffix_70176e29d |
| r3_t2fix4        | burst_short__tf_fix_wb__r1             | True   |         60 |   60 | True           | tf_fix_wb__221855           | tffix_70176e29d |
| r3_t2fix4        | burst_short__tf_fix_wb__r2             | True   |         60 |   60 | True           | tf_fix_wb__221855           | tffix_70176e29d |
| r3_winb_same     | burst_winB_p180__tf_fix_sync__r0       | True   |        448 |  447 | False          |                             |                 |