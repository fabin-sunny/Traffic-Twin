# Release 1.0 results

All demand is synthetic. Each scenario uses 40 reserved traffic seeds per controller. The three PPO rows identify training seeds. Each CSV contains every individual traffic-seed run. Lower delay is better.

[SUMO](#sumo) · [Rust transfer](#rust-transfer) · [Observation study](#observation-study)

A paired difference subtracts the baseline delay from the policy delay for the same scenario and traffic seed. A win requires the entire 95% confidence interval to lie below zero. Counts refer to training seeds. Values follow the published reports, including rounding. Queue, served and backlog columns count vehicles. Maximum wait is the mean of episode maxima in seconds.

## SUMO

Final Multi-Seed Report (FINAL: 40 seeds 300000..300039)

[Report](../results/final_report_final_stage2.txt) · [Individual runs](../results/final_report_final_stage2.csv)

### Delay by controller

| Scenario | Controller | Param | Mean ± Std Delay (s) |
| --- | --- | --- | --- |
| balanced | v2_s0 | obs_v2 | 16.55 ±   1.28 s |
| balanced | v2_s100 | obs_v2 | 16.74 ±   1.53 s |
| balanced | v2_s200 | obs_v2 | 17.04 ±   1.27 s |
| balanced | Tuned Fixed (20/20s) | 20/20s | 20.58 ±   2.26 s |
| balanced | Capped ≤60s (20/20s) | 20/20s | 20.58 ±   2.26 s |
| balanced | Webster (23/23s) | 23/23s | 20.12 ±   2.29 s |
| balanced | Tick Heuristic (k=12) | k=12 | 24.62 ±   2.03 s |
| balanced | 5s Heuristic (k=8) | k=8 | 23.10 ±   2.10 s |
| asymmetric | v2_s0 | obs_v2 | 17.51 ±   1.58 s |
| asymmetric | v2_s100 | obs_v2 | 17.58 ±   1.95 s |
| asymmetric | v2_s200 | obs_v2 | 17.50 ±   1.52 s |
| asymmetric | Tuned Fixed (60/20s) | 60/20s | 22.37 ±   2.19 s |
| asymmetric | Capped ≤60s (60/20s) | 60/20s | 22.37 ±   2.19 s |
| asymmetric | Webster (44/15s) | 44/15s | 40.04 ±  12.21 s |
| asymmetric | Tick Heuristic (k=12) | k=12 | 25.99 ±   3.56 s |
| asymmetric | 5s Heuristic (k=10) | k=10 | 24.50 ±   3.19 s |
| shifting | v2_s0 | obs_v2 | 17.31 ±   1.45 s |
| shifting | v2_s100 | obs_v2 | 17.64 ±   2.05 s |
| shifting | v2_s200 | obs_v2 | 18.27 ±   1.68 s |
| shifting | Tuned Fixed (130/110s) | 130/110s | 123.26 ±  16.94 s |
| shifting | Capped ≤60s (60/50s) | 60/50s | 152.03 ±  21.51 s |
| shifting | Webster (29/29s) | 29/29s | 241.75 ±  30.35 s |
| shifting | Tick Heuristic (k=12) | k=12 | 26.45 ±   4.39 s |
| shifting | 5s Heuristic (k=12) | k=12 | 24.58 ±   2.07 s |
| overload | v2_s0 | obs_v2 | 118.50 ±  32.77 s |
| overload | v2_s100 | obs_v2 | 253.96 ±  42.94 s |
| overload | v2_s200 | obs_v2 | 112.21 ±  31.75 s |
| overload | Tuned Fixed (240/100s) | 240/100s | 110.21 ±  19.77 s |
| overload | Capped ≤60s (60/20s) | 60/20s | 206.69 ±  35.25 s |
| overload | Webster (324/136s) | 324/136s | 126.50 ±  20.52 s |
| overload | Tick Heuristic (k=30) | k=30 | 194.52 ±  41.92 s |
| overload | 5s Heuristic (k=40) | k=40 | 157.57 ±  42.69 s |

### Across training seeds

| Scenario | AI Mean (s) | Across-Seed Std | Min Seed (s) | Max Seed (s) |
| --- | --- | --- | --- | --- |
| balanced | 16.78s | 0.25s | 16.55s | 17.04s |
| asymmetric | 17.53s | 0.04s | 17.50s | 17.58s |
| shifting | 17.74s | 0.49s | 17.31s | 18.27s |
| overload | 161.56s | 80.08s | 112.21s | 253.96s |

### Paired differences

| Scenario | AI Seed | Baseline | Mean Diff | 95% CI | Sig? |
| --- | --- | --- | --- | --- | --- |
| balanced | v2_s0 | Tuned Fixed | -4.03s | [   -4.58,    -3.48] | BETTER (CI < 0) |
| balanced | v2_s100 | Tuned Fixed | -3.84s | [   -4.35,    -3.34] | BETTER (CI < 0) |
| balanced | v2_s200 | Tuned Fixed | -3.54s | [   -4.08,    -3.00] | BETTER (CI < 0) |
| balanced | v2_s0 | Capped ≤60s | -4.03s | [   -4.58,    -3.48] | BETTER (CI < 0) |
| balanced | v2_s100 | Capped ≤60s | -3.84s | [   -4.35,    -3.34] | BETTER (CI < 0) |
| balanced | v2_s200 | Capped ≤60s | -3.54s | [   -4.08,    -3.00] | BETTER (CI < 0) |
| balanced | v2_s0 | Webster | -3.57s | [   -4.13,    -3.01] | BETTER (CI < 0) |
| balanced | v2_s100 | Webster | -3.38s | [   -3.92,    -2.85] | BETTER (CI < 0) |
| balanced | v2_s200 | Webster | -3.08s | [   -3.62,    -2.54] | BETTER (CI < 0) |
| balanced | v2_s0 | Tick Heuristic | -8.07s | [   -8.65,    -7.49] | BETTER (CI < 0) |
| balanced | v2_s100 | Tick Heuristic | -7.88s | [   -8.47,    -7.29] | BETTER (CI < 0) |
| balanced | v2_s200 | Tick Heuristic | -7.58s | [   -8.16,    -7.00] | BETTER (CI < 0) |
| balanced | v2_s0 | 5s Heuristic | -6.55s | [   -7.05,    -6.06] | BETTER (CI < 0) |
| balanced | v2_s100 | 5s Heuristic | -6.36s | [   -6.81,    -5.92] | BETTER (CI < 0) |
| balanced | v2_s200 | 5s Heuristic | -6.06s | [   -6.55,    -5.57] | BETTER (CI < 0) |
| asymmetric | v2_s0 | Tuned Fixed | -4.86s | [   -5.29,    -4.42] | BETTER (CI < 0) |
| asymmetric | v2_s100 | Tuned Fixed | -4.79s | [   -5.29,    -4.28] | BETTER (CI < 0) |
| asymmetric | v2_s200 | Tuned Fixed | -4.87s | [   -5.31,    -4.42] | BETTER (CI < 0) |
| asymmetric | v2_s0 | Capped ≤60s | -4.86s | [   -5.29,    -4.42] | BETTER (CI < 0) |
| asymmetric | v2_s100 | Capped ≤60s | -4.79s | [   -5.29,    -4.28] | BETTER (CI < 0) |
| asymmetric | v2_s200 | Capped ≤60s | -4.87s | [   -5.31,    -4.42] | BETTER (CI < 0) |
| asymmetric | v2_s0 | Webster | -22.52s | [  -26.31,   -18.74] | BETTER (CI < 0) |
| asymmetric | v2_s100 | Webster | -22.45s | [  -26.20,   -18.70] | BETTER (CI < 0) |
| asymmetric | v2_s200 | Webster | -22.53s | [  -26.29,   -18.78] | BETTER (CI < 0) |
| asymmetric | v2_s0 | Tick Heuristic | -8.48s | [   -9.42,    -7.53] | BETTER (CI < 0) |
| asymmetric | v2_s100 | Tick Heuristic | -8.41s | [   -9.31,    -7.50] | BETTER (CI < 0) |
| asymmetric | v2_s200 | Tick Heuristic | -8.49s | [   -9.46,    -7.51] | BETTER (CI < 0) |
| asymmetric | v2_s0 | 5s Heuristic | -6.99s | [   -7.74,    -6.24] | BETTER (CI < 0) |
| asymmetric | v2_s100 | 5s Heuristic | -6.92s | [   -7.60,    -6.24] | BETTER (CI < 0) |
| asymmetric | v2_s200 | 5s Heuristic | -7.00s | [   -7.74,    -6.26] | BETTER (CI < 0) |
| shifting | v2_s0 | Tuned Fixed | -105.94s | [ -111.42,  -100.47] | BETTER (CI < 0) |
| shifting | v2_s100 | Tuned Fixed | -105.62s | [ -111.01,  -100.22] | BETTER (CI < 0) |
| shifting | v2_s200 | Tuned Fixed | -104.98s | [ -110.36,   -99.61] | BETTER (CI < 0) |
| shifting | v2_s0 | Capped ≤60s | -134.72s | [ -141.72,  -127.71] | BETTER (CI < 0) |
| shifting | v2_s100 | Capped ≤60s | -134.39s | [ -141.34,  -127.44] | BETTER (CI < 0) |
| shifting | v2_s200 | Capped ≤60s | -133.76s | [ -140.71,  -126.81] | BETTER (CI < 0) |
| shifting | v2_s0 | Webster | -224.44s | [ -234.39,  -214.48] | BETTER (CI < 0) |
| shifting | v2_s100 | Webster | -224.11s | [ -234.04,  -214.18] | BETTER (CI < 0) |
| shifting | v2_s200 | Webster | -223.48s | [ -233.41,  -213.55] | BETTER (CI < 0) |
| shifting | v2_s0 | Tick Heuristic | -9.14s | [  -10.39,    -7.88] | BETTER (CI < 0) |
| shifting | v2_s100 | Tick Heuristic | -8.81s | [   -9.93,    -7.70] | BETTER (CI < 0) |
| shifting | v2_s200 | Tick Heuristic | -8.18s | [   -9.34,    -7.02] | BETTER (CI < 0) |
| shifting | v2_s0 | 5s Heuristic | -7.27s | [   -7.80,    -6.74] | BETTER (CI < 0) |
| shifting | v2_s100 | 5s Heuristic | -6.94s | [   -7.43,    -6.45] | BETTER (CI < 0) |
| shifting | v2_s200 | 5s Heuristic | -6.31s | [   -6.76,    -5.86] | BETTER (CI < 0) |
| overload | v2_s0 | Tuned Fixed | +8.29s | [   +2.88,   +13.70] | WORSE (CI > 0) |
| overload | v2_s100 | Tuned Fixed | +143.74s | [ +134.31,  +153.18] | WORSE (CI > 0) |
| overload | v2_s200 | Tuned Fixed | +2.00s | [   -3.32,    +7.32] | tie (spans 0) |
| overload | v2_s0 | Capped ≤60s | -88.19s | [  -93.12,   -83.26] | BETTER (CI < 0) |
| overload | v2_s100 | Capped ≤60s | +47.26s | [  +42.03,   +52.50] | WORSE (CI > 0) |
| overload | v2_s200 | Capped ≤60s | -94.48s | [ -100.00,   -88.96] | BETTER (CI < 0) |
| overload | v2_s0 | Webster | -8.00s | [  -13.21,    -2.80] | BETTER (CI < 0) |
| overload | v2_s100 | Webster | +127.45s | [ +118.04,  +136.87] | WORSE (CI > 0) |
| overload | v2_s200 | Webster | -14.29s | [  -19.44,    -9.15] | BETTER (CI < 0) |
| overload | v2_s0 | Tick Heuristic | -76.02s | [  -82.69,   -69.35] | BETTER (CI < 0) |
| overload | v2_s100 | Tick Heuristic | +59.44s | [  +54.26,   +64.62] | WORSE (CI > 0) |
| overload | v2_s200 | Tick Heuristic | -82.31s | [  -89.75,   -74.87] | BETTER (CI < 0) |
| overload | v2_s0 | 5s Heuristic | -39.07s | [  -44.97,   -33.16] | BETTER (CI < 0) |
| overload | v2_s100 | 5s Heuristic | +96.39s | [  +90.52,  +102.25] | WORSE (CI > 0) |
| overload | v2_s200 | 5s Heuristic | -45.36s | [  -52.25,   -38.47] | BETTER (CI < 0) |

### Significant wins

| Scenario | Baseline | Wins |
| --- | --- | --- |
| balanced | Tuned Fixed | 3/3 |
| balanced | Capped ≤60s | 3/3 |
| balanced | Webster | 3/3 |
| balanced | Tick Heuristic | 3/3 |
| balanced | 5s Heuristic | 3/3 |
| asymmetric | Tuned Fixed | 3/3 |
| asymmetric | Capped ≤60s | 3/3 |
| asymmetric | Webster | 3/3 |
| asymmetric | Tick Heuristic | 3/3 |
| asymmetric | 5s Heuristic | 3/3 |
| shifting | Tuned Fixed | 3/3 |
| shifting | Capped ≤60s | 3/3 |
| shifting | Webster | 3/3 |
| shifting | Tick Heuristic | 3/3 |
| shifting | 5s Heuristic | 3/3 |
| overload | Tuned Fixed | 0/3 |
| overload | Capped ≤60s | 2/3 |
| overload | Webster | 2/3 |
| overload | Tick Heuristic | 2/3 |
| overload | 5s Heuristic | 2/3 |

### Queues, service and wait

| Scenario | Controller | AvgQueue | MaxQueue | Served | Backlog | MaxWait(s) |
| --- | --- | --- | --- | --- | --- | --- |
| balanced | AI_3SEED_MEAN | 5.06 | 19.40 | 1661.7 | 0.05 | 50.7 |
| balanced | v2_s0 | 4.96 | 18.88 | 1661.4 | 0.05 | 51.0 |
| balanced | v2_s100 | 4.91 | 18.50 | 1661.7 | 0.05 | 43.4 |
| balanced | v2_s200 | 5.30 | 20.82 | 1662.1 | 0.05 | 57.8 |
| balanced | Tuned Fixed | 5.77 | 18.80 | 1661.7 | 0.05 | 21.5 |
| balanced | Capped ≤60s | 5.77 | 18.80 | 1661.7 | 0.05 | 21.5 |
| balanced | Webster | 5.88 | 19.27 | 1660.5 | 0.05 | 23.7 |
| balanced | Tick Heuristic | 8.19 | 18.93 | 1662.5 | 0.05 | 75.9 |
| balanced | 5s Heuristic | 6.79 | 17.45 | 1662.0 | 0.05 | 56.7 |
| asymmetric | AI_3SEED_MEAN | 5.86 | 23.41 | 1841.4 | 0.25 | 90.0 |
| asymmetric | v2_s0 | 6.15 | 23.82 | 1841.4 | 0.25 | 108.9 |
| asymmetric | v2_s100 | 5.57 | 21.75 | 1841.2 | 0.25 | 74.3 |
| asymmetric | v2_s200 | 5.85 | 24.65 | 1841.7 | 0.25 | 86.8 |
| asymmetric | Tuned Fixed | 7.97 | 23.35 | 1837.5 | 0.25 | 60.5 |
| asymmetric | Capped ≤60s | 7.97 | 23.35 | 1837.5 | 0.25 | 60.5 |
| asymmetric | Webster | 14.71 | 32.40 | 1831.3 | 1.00 | 57.2 |
| asymmetric | Tick Heuristic | 8.92 | 22.40 | 1840.8 | 0.25 | 125.5 |
| asymmetric | 5s Heuristic | 8.07 | 21.02 | 1840.7 | 0.25 | 110.2 |
| shifting | AI_3SEED_MEAN | 6.00 | 24.19 | 1842.8 | 0.37 | 96.2 |
| shifting | v2_s0 | 5.89 | 22.38 | 1843.2 | 0.38 | 99.4 |
| shifting | v2_s100 | 5.64 | 23.05 | 1842.5 | 0.38 | 76.5 |
| shifting | v2_s200 | 6.48 | 27.15 | 1842.6 | 0.35 | 112.7 |
| shifting | Tuned Fixed | 32.06 | 71.03 | 1726.0 | 105.45 | 325.5 |
| shifting | Capped ≤60s | 29.81 | 64.35 | 1678.5 | 157.40 | 421.2 |
| shifting | Webster | 33.40 | 64.15 | 1696.8 | 143.68 | 522.2 |
| shifting | Tick Heuristic | 8.99 | 22.45 | 1842.1 | 0.30 | 126.2 |
| shifting | 5s Heuristic | 8.81 | 21.65 | 1843.2 | 0.35 | 130.3 |
| overload | AI_3SEED_MEAN | 34.86 | 67.99 | 2317.5 | 152.43 | 368.2 |
| overload | v2_s0 | 34.97 | 73.42 | 2383.9 | 86.00 | 251.5 |
| overload | v2_s100 | 31.72 | 59.12 | 2180.8 | 296.95 | 614.2 |
| overload | v2_s200 | 37.89 | 71.42 | 2387.8 | 74.35 | 239.1 |
| overload | Tuned Fixed | 47.57 | 73.00 | 2433.4 | 52.15 | 263.0 |
| overload | Capped ≤60s | 47.89 | 64.00 | 2260.6 | 187.45 | 645.1 |
| overload | Webster | 50.95 | 74.83 | 2434.6 | 51.15 | 333.8 |
| overload | Tick Heuristic | 35.51 | 58.58 | 2276.3 | 197.60 | 433.4 |
| overload | 5s Heuristic | 40.89 | 65.55 | 2341.0 | 138.03 | 330.4 |

## Rust transfer

Final Multi-Seed Report [RUST] (FINAL: 40 seeds 500000..500039)

[Report](../results/transfer_report_final.txt) · [Individual runs](../results/transfer_report_final.csv)

### Delay by controller

| Scenario | Controller | Param | Mean ± Std Delay (s) |
| --- | --- | --- | --- |
| balanced | v2_s0 | obs_v2 | 12.29 ±   0.79 s |
| balanced | v2_s100 | obs_v2 | 12.48 ±   0.93 s |
| balanced | v2_s200 | obs_v2 | 13.20 ±   0.72 s |
| balanced | Rust Tuned Fixed (20/20s) | 20/20s | 17.59 ±   1.57 s |
| balanced | SUMO Tuned Fixed (20/20s) | 20/20s | 17.59 ±   1.57 s |
| balanced | Webster (22/22s) | 22/22s | 16.18 ±   1.24 s |
| balanced | Tick Heuristic (k=8) | k=8 | 19.56 ±   2.69 s |
| balanced | 5s Heuristic (k=8) | k=8 | 19.16 ±   1.37 s |
| asymmetric | v2_s0 | obs_v2 | 14.50 ±   1.26 s |
| asymmetric | v2_s100 | obs_v2 | 13.40 ±   1.31 s |
| asymmetric | v2_s200 | obs_v2 | 13.24 ±   1.14 s |
| asymmetric | Rust Tuned Fixed (50/20s) | 50/20s | 18.04 ±   1.37 s |
| asymmetric | SUMO Tuned Fixed (60/20s) | 60/20s | 19.01 ±   1.89 s |
| asymmetric | Webster (42/14s) | 42/14s | 16.86 ±   1.94 s |
| asymmetric | Tick Heuristic (k=10) | k=10 | 18.79 ±   1.25 s |
| asymmetric | 5s Heuristic (k=8) | k=8 | 18.44 ±   2.23 s |
| shifting | v2_s0 | obs_v2 | 13.92 ±   1.07 s |
| shifting | v2_s100 | obs_v2 | 13.42 ±   1.07 s |
| shifting | v2_s200 | obs_v2 | 14.51 ±   1.01 s |
| shifting | Rust Tuned Fixed (80/70s) | 80/70s | 97.16 ±  13.64 s |
| shifting | SUMO Tuned Fixed (130/110s) | 130/110s | 107.99 ±  12.15 s |
| shifting | Webster (28/28s) | 28/28s | 130.48 ±  22.09 s |
| shifting | Tick Heuristic (k=10) | k=10 | 18.98 ±   1.25 s |
| shifting | 5s Heuristic (k=8) | k=8 | 18.71 ±   1.97 s |
| overload | v2_s0 | obs_v2 | 78.32 ±  24.97 s |
| overload | v2_s100 | obs_v2 | 117.52 ±  37.67 s |
| overload | v2_s200 | obs_v2 | 66.46 ±  21.49 s |
| overload | Rust Tuned Fixed (100/40s) | 100/40s | 69.77 ±  17.63 s |
| overload | SUMO Tuned Fixed (240/100s) | 240/100s | 91.41 ±  15.20 s |
| overload | Webster (218/92s) | 218/92s | 93.04 ±  17.04 s |
| overload | Tick Heuristic (k=30) | k=30 | 89.25 ±  32.04 s |
| overload | 5s Heuristic (k=30) | k=30 | 74.40 ±  26.17 s |

### Across training seeds

| Scenario | AI Mean (s) | Across-Seed Std | Min Seed (s) | Max Seed (s) |
| --- | --- | --- | --- | --- |
| balanced | 12.66s | 0.48s | 12.29s | 13.20s |
| asymmetric | 13.71s | 0.69s | 13.24s | 14.50s |
| shifting | 13.95s | 0.54s | 13.42s | 14.51s |
| overload | 87.43s | 26.72s | 66.46s | 117.52s |

### Paired differences

| Scenario | AI Seed | Baseline | Mean Diff | 95% CI | Sig? |
| --- | --- | --- | --- | --- | --- |
| balanced | v2_s0 | Rust Tuned Fixed | -5.30s | [   -5.69,    -4.91] | BETTER (CI < 0) |
| balanced | v2_s100 | Rust Tuned Fixed | -5.12s | [   -5.49,    -4.74] | BETTER (CI < 0) |
| balanced | v2_s200 | Rust Tuned Fixed | -4.39s | [   -4.81,    -3.97] | BETTER (CI < 0) |
| balanced | v2_s0 | SUMO Tuned Fixed | -5.30s | [   -5.69,    -4.91] | BETTER (CI < 0) |
| balanced | v2_s100 | SUMO Tuned Fixed | -5.12s | [   -5.49,    -4.74] | BETTER (CI < 0) |
| balanced | v2_s200 | SUMO Tuned Fixed | -4.39s | [   -4.81,    -3.97] | BETTER (CI < 0) |
| balanced | v2_s0 | Webster | -3.89s | [   -4.23,    -3.56] | BETTER (CI < 0) |
| balanced | v2_s100 | Webster | -3.71s | [   -4.04,    -3.37] | BETTER (CI < 0) |
| balanced | v2_s200 | Webster | -2.98s | [   -3.30,    -2.66] | BETTER (CI < 0) |
| balanced | v2_s0 | Tick Heuristic | -7.27s | [   -8.02,    -6.51] | BETTER (CI < 0) |
| balanced | v2_s100 | Tick Heuristic | -7.08s | [   -7.85,    -6.31] | BETTER (CI < 0) |
| balanced | v2_s200 | Tick Heuristic | -6.35s | [   -7.15,    -5.56] | BETTER (CI < 0) |
| balanced | v2_s0 | 5s Heuristic | -6.87s | [   -7.22,    -6.51] | BETTER (CI < 0) |
| balanced | v2_s100 | 5s Heuristic | -6.68s | [   -7.05,    -6.31] | BETTER (CI < 0) |
| balanced | v2_s200 | 5s Heuristic | -5.95s | [   -6.35,    -5.56] | BETTER (CI < 0) |
| asymmetric | v2_s0 | Rust Tuned Fixed | -3.54s | [   -3.83,    -3.24] | BETTER (CI < 0) |
| asymmetric | v2_s100 | Rust Tuned Fixed | -4.64s | [   -4.93,    -4.35] | BETTER (CI < 0) |
| asymmetric | v2_s200 | Rust Tuned Fixed | -4.81s | [   -5.05,    -4.56] | BETTER (CI < 0) |
| asymmetric | v2_s0 | SUMO Tuned Fixed | -4.51s | [   -4.92,    -4.10] | BETTER (CI < 0) |
| asymmetric | v2_s100 | SUMO Tuned Fixed | -5.61s | [   -5.97,    -5.26] | BETTER (CI < 0) |
| asymmetric | v2_s200 | SUMO Tuned Fixed | -5.78s | [   -6.20,    -5.36] | BETTER (CI < 0) |
| asymmetric | v2_s0 | Webster | -2.36s | [   -2.76,    -1.96] | BETTER (CI < 0) |
| asymmetric | v2_s100 | Webster | -3.46s | [   -3.81,    -3.12] | BETTER (CI < 0) |
| asymmetric | v2_s200 | Webster | -3.63s | [   -4.01,    -3.25] | BETTER (CI < 0) |
| asymmetric | v2_s0 | Tick Heuristic | -4.29s | [   -4.60,    -3.98] | BETTER (CI < 0) |
| asymmetric | v2_s100 | Tick Heuristic | -5.39s | [   -5.63,    -5.15] | BETTER (CI < 0) |
| asymmetric | v2_s200 | Tick Heuristic | -5.56s | [   -5.83,    -5.29] | BETTER (CI < 0) |
| asymmetric | v2_s0 | 5s Heuristic | -3.94s | [   -4.38,    -3.49] | BETTER (CI < 0) |
| asymmetric | v2_s100 | 5s Heuristic | -5.04s | [   -5.44,    -4.64] | BETTER (CI < 0) |
| asymmetric | v2_s200 | 5s Heuristic | -5.20s | [   -5.65,    -4.76] | BETTER (CI < 0) |
| shifting | v2_s0 | Rust Tuned Fixed | -83.25s | [  -87.65,   -78.84] | BETTER (CI < 0) |
| shifting | v2_s100 | Rust Tuned Fixed | -83.74s | [  -88.12,   -79.37] | BETTER (CI < 0) |
| shifting | v2_s200 | Rust Tuned Fixed | -82.66s | [  -87.06,   -78.25] | BETTER (CI < 0) |
| shifting | v2_s0 | SUMO Tuned Fixed | -94.07s | [  -97.98,   -90.16] | BETTER (CI < 0) |
| shifting | v2_s100 | SUMO Tuned Fixed | -94.57s | [  -98.45,   -90.69] | BETTER (CI < 0) |
| shifting | v2_s200 | SUMO Tuned Fixed | -93.48s | [  -97.38,   -89.58] | BETTER (CI < 0) |
| shifting | v2_s0 | Webster | -116.56s | [ -123.81,  -109.30] | BETTER (CI < 0) |
| shifting | v2_s100 | Webster | -117.06s | [ -124.30,  -109.82] | BETTER (CI < 0) |
| shifting | v2_s200 | Webster | -115.97s | [ -123.24,  -108.70] | BETTER (CI < 0) |
| shifting | v2_s0 | Tick Heuristic | -5.06s | [   -5.32,    -4.80] | BETTER (CI < 0) |
| shifting | v2_s100 | Tick Heuristic | -5.56s | [   -5.79,    -5.33] | BETTER (CI < 0) |
| shifting | v2_s200 | Tick Heuristic | -4.47s | [   -4.76,    -4.18] | BETTER (CI < 0) |
| shifting | v2_s0 | 5s Heuristic | -4.79s | [   -5.24,    -4.35] | BETTER (CI < 0) |
| shifting | v2_s100 | 5s Heuristic | -5.29s | [   -5.71,    -4.88] | BETTER (CI < 0) |
| shifting | v2_s200 | 5s Heuristic | -4.20s | [   -4.69,    -3.72] | BETTER (CI < 0) |
| overload | v2_s0 | Rust Tuned Fixed | +8.55s | [   +4.61,   +12.49] | WORSE (CI > 0) |
| overload | v2_s100 | Rust Tuned Fixed | +47.75s | [  +39.85,   +55.64] | WORSE (CI > 0) |
| overload | v2_s200 | Rust Tuned Fixed | -3.32s | [   -5.74,    -0.90] | BETTER (CI < 0) |
| overload | v2_s0 | SUMO Tuned Fixed | -13.09s | [  -17.54,    -8.64] | BETTER (CI < 0) |
| overload | v2_s100 | SUMO Tuned Fixed | +26.11s | [  +17.45,   +34.77] | WORSE (CI > 0) |
| overload | v2_s200 | SUMO Tuned Fixed | -24.96s | [  -28.02,   -21.89] | BETTER (CI < 0) |
| overload | v2_s0 | Webster | -14.72s | [  -18.63,   -10.81] | BETTER (CI < 0) |
| overload | v2_s100 | Webster | +24.48s | [  +16.46,   +32.50] | WORSE (CI > 0) |
| overload | v2_s200 | Webster | -26.58s | [  -29.17,   -24.00] | BETTER (CI < 0) |
| overload | v2_s0 | Tick Heuristic | -10.92s | [  -14.43,    -7.41] | BETTER (CI < 0) |
| overload | v2_s100 | Tick Heuristic | +28.28s | [  +24.34,   +32.21] | WORSE (CI > 0) |
| overload | v2_s200 | Tick Heuristic | -22.79s | [  -27.45,   -18.13] | BETTER (CI < 0) |
| overload | v2_s0 | 5s Heuristic | +3.93s | [   +1.48,    +6.37] | WORSE (CI > 0) |
| overload | v2_s100 | 5s Heuristic | +43.12s | [  +37.72,   +48.52] | WORSE (CI > 0) |
| overload | v2_s200 | 5s Heuristic | -7.94s | [  -10.91,    -4.97] | BETTER (CI < 0) |

### Significant wins

| Scenario | Baseline | Wins |
| --- | --- | --- |
| balanced | Rust Tuned Fixed | 3/3 |
| balanced | SUMO Tuned Fixed | 3/3 |
| balanced | Webster | 3/3 |
| balanced | Tick Heuristic | 3/3 |
| balanced | 5s Heuristic | 3/3 |
| asymmetric | Rust Tuned Fixed | 3/3 |
| asymmetric | SUMO Tuned Fixed | 3/3 |
| asymmetric | Webster | 3/3 |
| asymmetric | Tick Heuristic | 3/3 |
| asymmetric | 5s Heuristic | 3/3 |
| shifting | Rust Tuned Fixed | 3/3 |
| shifting | SUMO Tuned Fixed | 3/3 |
| shifting | Webster | 3/3 |
| shifting | Tick Heuristic | 3/3 |
| shifting | 5s Heuristic | 3/3 |
| overload | Rust Tuned Fixed | 1/3 |
| overload | SUMO Tuned Fixed | 2/3 |
| overload | Webster | 2/3 |
| overload | Tick Heuristic | 2/3 |
| overload | 5s Heuristic | 1/3 |

### Queues, service and wait

| Scenario | Controller | AvgQueue | MaxQueue | Served | Backlog | MaxWait(s) |
| --- | --- | --- | --- | --- | --- | --- |
| balanced | AI_3SEED_MEAN | 3.56 | 15.61 | 1646.7 | 0.03 | 45.7 |
| balanced | v2_s0 | 3.42 | 15.10 | 1646.7 | 0.03 | 45.8 |
| balanced | v2_s100 | 3.41 | 14.30 | 1646.5 | 0.03 | 39.8 |
| balanced | v2_s200 | 3.85 | 17.43 | 1646.9 | 0.03 | 51.7 |
| balanced | Rust Tuned Fixed | 5.07 | 18.73 | 1646.0 | 0.03 | 23.5 |
| balanced | SUMO Tuned Fixed | 5.07 | 18.73 | 1646.0 | 0.03 | 23.5 |
| balanced | Webster | 4.70 | 17.75 | 1646.7 | 0.03 | 24.4 |
| balanced | Tick Heuristic | 5.76 | 16.60 | 1645.8 | 0.03 | 61.3 |
| balanced | 5s Heuristic | 5.95 | 15.95 | 1646.6 | 0.03 | 62.3 |
| asymmetric | AI_3SEED_MEAN | 4.42 | 17.28 | 1834.3 | 0.17 | 83.8 |
| asymmetric | v2_s0 | 5.01 | 17.60 | 1834.3 | 0.17 | 103.8 |
| asymmetric | v2_s100 | 4.10 | 16.02 | 1834.5 | 0.17 | 69.7 |
| asymmetric | v2_s200 | 4.13 | 18.23 | 1834.3 | 0.17 | 77.8 |
| asymmetric | Rust Tuned Fixed | 5.92 | 20.38 | 1830.7 | 0.17 | 53.1 |
| asymmetric | SUMO Tuned Fixed | 6.80 | 20.27 | 1829.0 | 0.17 | 63.1 |
| asymmetric | Webster | 5.31 | 17.12 | 1832.6 | 0.17 | 43.7 |
| asymmetric | Tick Heuristic | 6.50 | 16.02 | 1833.5 | 0.17 | 115.7 |
| asymmetric | 5s Heuristic | 5.95 | 16.93 | 1834.9 | 0.17 | 104.0 |
| shifting | AI_3SEED_MEAN | 4.56 | 18.34 | 1831.5 | 0.15 | 89.2 |
| shifting | v2_s0 | 4.62 | 17.18 | 1832.3 | 0.15 | 94.9 |
| shifting | v2_s100 | 4.12 | 15.97 | 1831.5 | 0.15 | 69.9 |
| shifting | v2_s200 | 4.96 | 21.88 | 1830.6 | 0.15 | 102.9 |
| shifting | Rust Tuned Fixed | 27.04 | 68.72 | 1740.6 | 65.92 | 247.0 |
| shifting | SUMO Tuned Fixed | 31.38 | 72.03 | 1740.2 | 72.50 | 273.8 |
| shifting | Webster | 23.58 | 46.52 | 1758.3 | 57.83 | 277.1 |
| shifting | Tick Heuristic | 6.52 | 16.10 | 1831.3 | 0.17 | 115.0 |
| shifting | 5s Heuristic | 6.01 | 17.55 | 1831.5 | 0.15 | 100.9 |
| overload | AI_3SEED_MEAN | 23.61 | 55.01 | 2411.4 | 51.56 | 198.3 |
| overload | v2_s0 | 24.05 | 63.55 | 2426.4 | 37.33 | 183.9 |
| overload | v2_s100 | 22.65 | 45.55 | 2366.0 | 93.75 | 262.2 |
| overload | v2_s200 | 24.13 | 55.92 | 2441.7 | 23.60 | 148.8 |
| overload | Rust Tuned Fixed | 30.03 | 53.75 | 2446.1 | 14.78 | 137.4 |
| overload | SUMO Tuned Fixed | 42.45 | 75.22 | 2447.9 | 37.67 | 247.4 |
| overload | Webster | 42.10 | 75.40 | 2440.8 | 41.38 | 232.2 |
| overload | Tick Heuristic | 29.37 | 51.45 | 2420.3 | 43.08 | 192.9 |
| overload | 5s Heuristic | 27.73 | 49.55 | 2441.8 | 24.90 | 173.4 |

## Observation study

Development only, traffic seeds 100000–100019. Observation v1 and v2 describe the policy inputs. BEST denotes the validation-selected checkpoint in this pilot, FINAL the end of training. Checkpoint choice also changes, so these comparisons do not isolate the effect of observation design. Overload delay fell from 239.0 s with v1 to 175.9 s with selected v2 and 125.5 s with final v2.

[Development report](../results/v1_vs_v2_dev_eval.txt) · [Individual runs](../results/v1_vs_v2_dev_eval.csv)

| Scenario | Checkpoint | Delay ± SD (s) | Switch | Changes | Longest green (s) | Queue | Served | Backlog | Max wait (s) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| balanced | V2_FINAL_DET | 16.36 ±   1.77 | 17.7% | 123.5 | 54.0 | 4.98 | 1665.0 | 0.10 | 52.6 |
| balanced | V2_BEST_DET | 16.61 ±   1.78 | 18.4% | 129.1 | 49.3 | 4.97 | 1665.2 | 0.10 | 49.5 |
| balanced | V1_BEST_DET | 16.67 ±   1.88 | 18.3% | 128.7 | 48.5 | 4.99 | 1664.6 | 0.10 | 47.6 |
| asymmetric | V2_BEST_DET | 17.44 ±   2.01 | 14.7% | 98.4 | 93.4 | 5.87 | 1838.5 | 0.15 | 92.4 |
| asymmetric | V2_FINAL_DET | 17.73 ±   1.76 | 13.0% | 87.0 | 112.0 | 6.20 | 1838.1 | 0.15 | 109.8 |
| asymmetric | V1_BEST_DET | 18.19 ±   2.13 | 16.4% | 109.2 | 71.1 | 5.86 | 1838.3 | 0.15 | 69.7 |
| shifting | V2_BEST_DET | 17.61 ±   1.86 | 14.7% | 100.5 | 87.4 | 5.94 | 1839.0 | 0.15 | 85.5 |
| shifting | V2_FINAL_DET | 17.75 ±   1.58 | 13.5% | 92.2 | 105.3 | 6.12 | 1839.3 | 0.15 | 103.4 |
| shifting | V1_BEST_DET | 18.10 ±   1.95 | 15.0% | 101.5 | 92.0 | 6.02 | 1839.5 | 0.20 | 90.8 |
| overload | V2_FINAL_DET | 125.46 ±  33.85 | 6.1% | 41.0 | 166.7 | 34.16 | 2368.6 | 100.15 | 279.8 |
| overload | V2_BEST_DET | 175.94 ±  49.40 | 9.6% | 67.0 | 125.5 | 33.82 | 2277.0 | 185.05 | 416.0 |
| overload | V1_BEST_DET | 239.04 ±  47.83 | 12.2% | 85.5 | 69.8 | 37.32 | 2185.9 | 264.75 | 554.8 |
