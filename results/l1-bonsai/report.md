# infer-eval report — l1-bonsai

Machine: L1 · GPUs: GPU 0: NVIDIA GeForce RTX 4070 Laptop GPU (UUID: GPU-64098748-14a6-e1fe-69b8-45fb33e1aa14) · SLO: TTFT ≤ 1000 ms, ITL ≤ 50 ms, ≥ 95% of requests

Medians over repeats. Speeds in tok/s, latencies in ms unless stated.

## bonsai-8b · llamacpp (q1_0) · prefill

| Prompt tokens | TTFT p50 | TTFT p95 | Prefill, client | Prefill, server |
| --- | --- | --- | --- | --- |
| 128 | 52 | 59 | 2445 | 2982 |
| 512 | 210 | 266 | 2437 | 2868 |
| 2048 | 873 | 1012 | 2347 | 2663 |
| 8192 | 4214 | 4519 | 1944 | 2251 |

## bonsai-8b · llamacpp (q1_0) · decode

| Shape | Users | Output tok/s | Req/s | TTFT p50 / p95 | ITL p50 | Tok/s per user | In SLO | Predicted | Measured / predicted | Prefill share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P32/O512 | 1 | 126.1 | 0.25 | 33 / 36 | 7.8 | 129 | 100 % | – | – | – |
| P32/O512 | 4 | 219.6 | 0.40 | 230 / 242 | 18.0 | 56 | 100 % | – | – | – |
| P32/O512 | 16 | 516.7 | 1.07 | 1004 / 1097 | 29.1 | 34 | 50 % | – | – | – |

## bonsai-8b · llamacpp (q1_0) · sweep

| Shape | Users | Output tok/s | Req/s | TTFT p50 / p95 | ITL p50 | Tok/s per user | In SLO | Predicted | Measured / predicted | Prefill share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P512/O128 | 1 | 96.6 | 0.76 | 284 / 330 | 7.8 | 128 | 100 % | 132 | 0.73 | 20 % |
| P512/O128 | 2 | 128.4 | 1.00 | 548 / 603 | 11.2 | 90 | 100 % | 193 | 0.66 | 24 % |
| P512/O128 | 4 | 141.9 | 1.13 | 1154 / 1267 | 19.1 | 52 | 3 % | 228 | 0.62 | 28 % |
| P512/O128 | 8 | 168.6 | 1.33 | 1604 / 1965 | 30.6 | 33 | 5 % | 262 | 0.64 | 31 % |
| P512/O128 | 16 | 177.9 | 1.38 | 2104 / 2305 | 63.8 | 16 | 0 % | 385 | 0.46 | 46 % |
| P512/O128 | 32 | 240.4 | 2.04 | 2142 / 2353 | 49.8 | 20 | 0 % | 426 | 0.56 | 52 % |

Capacity within the SLO: 2 users, 1.00 req/s

## bonsai-8b · llamacpp (q1_0) · poisson

| Target req/s | Real req/s | Completed req/s | TTFT p50 / p95 | ITL p50 / p95 | In SLO | Unfinished |
| --- | --- | --- | --- | --- | --- | --- |
| 0.3 | 0.31 | 0.31 | 253 / 338 | 8.2 / 17.0 | 100 % | 0 |
| 0.4 | 0.37 | 0.33 | 244 / 366 | 6.7 / 13.5 | 100 % | 0 |
| 0.5 | 0.45 | 0.41 | 247 / 338 | 6.6 / 13.7 | 100 % | 0 |
| 0.6 | 0.58 | 0.49 | 254 / 420 | 9.3 / 20.3 | 100 % | 0 |
| 0.7 | 0.70 | 0.72 | 294 / 511 | 14.1 / 32.3 | 100 % | 0 |
| 0.8 | 0.79 | 0.81 | 271 / 511 | 16.1 / 28.8 | 100 % | 0 |
| 1 | 1.00 | 1.02 | 298 / 658 | 23.8 / 43.4 | 79 % | 0 |
| 1.2 | 1.22 | 1.32 | 387 / 849 | 32.2 / 270.0 | 43 % | 0 |
| 1.5 | 1.61 | 1.47 | 712 / 6264 | 56.2 / 440.4 | 7 % | 0 |
| 2 | 2.08 | 2.04 | 15801 / 19792 | 51.8 / 405.7 | 0 % | 0 |

Capacity within the SLO: 0.79 req/s

## Native micro-benchmarks

| Model | Engine | Shape | Batch | Prefill S_PP | Decode S_TG (all sequences) |
| --- | --- | --- | --- | --- | --- |
| bonsai-8b | llamacpp | P512/O128 | 1 | 2609 | 165 |
| bonsai-8b | llamacpp | P512/O128 | 2 | 3270 | 253 |
| bonsai-8b | llamacpp | P512/O128 | 4 | 3321 | 315 |
| bonsai-8b | llamacpp | P512/O128 | 8 | 3336 | 383 |
| bonsai-8b | llamacpp | P512/O128 | 16 | 3343 | 714 |
| bonsai-8b | llamacpp | P512/O128 | 32 | 3298 | 881 |
