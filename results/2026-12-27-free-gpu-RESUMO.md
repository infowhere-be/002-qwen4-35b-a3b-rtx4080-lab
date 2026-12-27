# Qwen4-35B-A3B lab summary
Run: `20261227T171811Z` (27/12/2026, GPU fully free)

```
llama.cpp b13729 commit a7309679fed956cbe27856a5e013835b8c658db5
NVIDIA GeForce RTX 4080 SUPER, 580.126.18, 16376 MiB, 1, 16
ollama {"version":"0.40.16"}

```

## Speed (measured)

| Config | Ctx | Prompt tok | Load s | VRAM after load MiB | VRAM peak MiB | Container RAM peak MiB | Swap in/out KB/s max | Disk read MB/s max | Prefill tok/s cold/warm | Decode tok/s cold/warm | TTFT s cold/warm | Total s warm | End-to-end tok/s warm |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| B | 16384 | 15349 | 7.8 | 14683 | 15005 | 15708 | 64/136 | 2389 | 2355.7/4518.0 | 87.4/112.6 | 6.5/3.4 | 5.5 | 42.8 |
| B | 32768 | 31810 | 4.2 | 14747 | 14983 | 3048 | 564/1668 | 413 | 3263.6/4578.2 | 95.5/107.9 | 9.8/7.0 | 9.2 | 26.3 |
| B | 8192 | 7351 | 9.9 | 14683 | 14879 | 5694 | 2488/2752 | 3133 | 1141.3/4070.1 | 70.6/112.5 | 6.4/1.9 | 4.0 | 60.3 |
| D | 16384 | 15349 | 8.8 | 14701 | 15055 | 13076 | 168/296 | 2482 | 2578.8/4116.6 | 82.7/108.3 | 6.0/3.9 | 6.1 | 39.5 |
| D | 32768 | 31810 | 5.7 | 14645 | 14933 | 3945 | 48/1156 | 1144 | 3963.7/4368.8 | 93.1/104.6 | 8.0/7.3 | 9.6 | 24.9 |
| D | 8192 | 7351 | 10.6 | 14701 | 14897 | 10568 | 112/280 | 2403 | 2423.0/4173.9 | 89.3/109.6 | 3.0/1.8 | 3.9 | 60.6 |
| gemma4:latest | 16384 | 14951 | - | - | 5585 | - | 112/1208 | 478 | 13981.7/526596.9 | 279.3/285.0 | 10.0/0.1 | 0.9 | 243.1 |
| gemma4:latest | 32768 | 31037 | - | - | 5585 | - | 112/1208 | 478 | 14470.3/1041255.3 | 237.0/250.7 | 9.1/0.2 | 1.1 | 200.7 |
| gemma4:latest | 8192 | 7117 | - | - | 5585 | - | 112/1208 | 478 | 11209.4/276707.3 | 306.1/305.8 | 18.9/0.1 | 0.8 | 271.9 |
| llama3.1:8b | 16384 | 14805 | - | - | 9127 | - | 28/1444 | 472 | 6641.4/1088398.1 | 92.2/93.2 | 6.0/0.1 | 1.7 | 90.2 |
| llama3.1:8b | 32768 | 30913 | - | - | 9127 | - | 28/1444 | 472 | 5274.6/1652801.2 | 72.0/72.2 | 9.4/0.1 | 3.0 | 70.1 |
| llama3.1:8b | 8192 | 6981 | - | - | 9127 | - | 28/1444 | 472 | 7268.3/626298.0 | 106.6/107.4 | 14.2/0.0 | 2.0 | 105.5 |
| mistral-small:22b | 16384 | 8195 | - | - | 14905 | - | 1284/3992 | 491 | 1989.5/163243.4 | 19.4/20.1 | 9.0/1.2 | 29.7 | 19.3 |
| mistral-small:22b | 32768 | 16387 | - | - | 14905 | - | 1284/3992 | 491 | 1129.9/104535.4 | 6.8/6.7 | 20.6/3.1 | 108.9 | 6.4 |
| mistral-small:22b | 8192 | 8116 | - | - | 14905 | - | 1284/3992 | 491 | 2561.0/2562.6 | 44.4/44.7 | 33.8/3.6 | 8.9 | 26.4 |
| phi4:14b | 16384 | 14809 | - | - | 12041 | - | 1236/1488 | 487 | 3733.9/687483.2 | 54.4/54.4 | 7.8/0.1 | 4.3 | 53.3 |
| phi4:14b | 32768 | 8194 | - | - | 12041 | - | 1236/1488 | 487 | 4130.7/430659.4 | 60.3/60.5 | 3.0/0.1 | 10.2 | 59.5 |
| phi4:14b | 8192 | 6982 | - | - | 12041 | - | 1236/1488 | 487 | 4037.8/387867.6 | 62.0/62.2 | 23.8/0.3 | 4.3 | 57.6 |
| qwen3:14b | 16384 | 15002 | - | - | 14053 | - | 284/872 | 464 | 3328.9/708393.4 | 55.0/55.5 | 8.5/0.1 | 4.2 | 54.3 |
| qwen3:14b | 32768 | 31121 | - | - | 14053 | - | 284/872 | 464 | 2539.2/1143503.2 | 45.5/45.8 | 17.4/0.2 | 5.1 | 44.4 |
| qwen3:14b | 8192 | 7167 | - | - | 14053 | - | 284/872 | 464 | 3792.6/390125.8 | 61.5/62.2 | 25.0/0.1 | 3.7 | 61.2 |

## Hard quality: 24 questions (automatic scoring)

D distractor /6 · U update /4 · H 3 hops /4 · C counting and order /4 · A no answer, do not invent /6

| Model | Ctx | Prompt tok | Total /24 (median) | D | U | H | C | A | JSON ok | Generation tok/s | Total s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| B | 8192 | 7351 | 23 | 6 | 4 | 4 | 3 | 6 | 3/3 | 112.3 | 4.4 |
| B | 16384 | 15349 | 24 | 6 | 4 | 4 | 4 | 6 | 3/3 | 112.3 | 5.8 |
| B | 32768 | 31810 | 24 | 6 | 4 | 4 | 4 | 6 | 3/3 | 106.5 | 9.4 |
| D | 8192 | 7351 | 23 | 6 | 4 | 4 | 3 | 6 | 3/3 | 109.5 | 4.1 |
| D | 16384 | 15349 | 24 | 6 | 4 | 4 | 4 | 6 | 3/3 | 107.2 | 6.8 |
| D | 32768 | 31810 | 24 | 6 | 4 | 4 | 4 | 6 | 3/3 | 102.1 | 9.8 |
| gemma4:latest | 8192 | 7117 | 22 | 6 | 4 | 3 | 3 | 6 | 3/3 | 306.1 | 0.8 |
| gemma4:latest | 16384 | 14951 | 21 | 5 | 4 | 3 | 3 | 6 | 3/3 | 284.9 | 0.9 |
| gemma4:latest | 32768 | 31037 | 19 | 5 | 4 | 2 | 2 | 6 | 3/3 | 247.2 | 1.1 |
| llama3.1:8b | 8192 | 6981 | 20 | 6 | 3 | 3 | 3 | 5 | 3/3 | 107.1 | 2.0 |
| llama3.1:8b | 16384 | 14805 | 13 | 1 | 3 | 2 | 2 | 5 | 3/3 | 93.0 | 1.7 |
| llama3.1:8b | 32768 | 30913 | 15 | 6 | 3 | 2 | 1 | 3 | 3/3 | 72.2 | 3.0 |
| mistral-small:22b | 8192 | 8116 | 18 | 6 | 2 | 4 | 1 | 5 | 3/3 | 44.6 | 9.0 |
| mistral-small:22b | 16384 | 8195 (truncated?) | 0 | 0 | 0 | 0 | 0 | 0 | 0/3 | 20.1 | 29.7 |
| mistral-small:22b | 32768 | 16387 (truncated?) | 0 | 0 | 0 | 0 | 0 | 0 | 0/3 | 6.8 | 106.0 |
| phi4:14b | 8192 | 6982 | 21 | 6 | 4 | 3 | 2 | 6 | 3/3 | 62.1 | 4.6 |
| phi4:14b | 16384 | 14809 | 15 | 6 | 1 | 1 | 2 | 5 | 3/3 | 54.4 | 4.3 |
| phi4:14b | 32768 | 8194 (truncated?) | 0 | 0 | 0 | 0 | 0 | 0 | 0/3 | 60.4 | 10.2 |
| qwen3:14b | 8192 | 7167 | 23 | 6 | 4 | 4 | 3 | 6 | 3/3 | 62.1 | 3.7 |
| qwen3:14b | 16384 | 15002 | 21 | 6 | 4 | 4 | 1 | 6 | 3/3 | 55.4 | 4.2 |
| qwen3:14b | 32768 | 31121 | 20 | 6 | 4 | 4 | 0 | 6 | 3/3 | 45.8 | 5.1 |

## Where each part of the model sits (measured proof)

`placement-B-16384.txt`
```
0.01.070.666 I common_moe_cache_fit: MoE cache arguments, 16973 MiB of weights in the CPU:
0.01.070.669 I common_moe_cache_fit:   experts in the CPU     : kept as given
0.01.070.669 I common_moe_cache_fit:   --ubatch-size          : 8192, with --batch-size 8192 (2049 MiB of compute buffers on the devices, the cache keeps 2029 MiB of experts in them during generation)
0.01.070.670 I common_moe_cache_fit:   --load-mode            : mmap, kept as given
0.01.070.670 I common_moe_cache_fit:   --moe-cache-cpu-share  : 0.00 (not measured on this machine)
0.01.070.670 I common_moe_cache_fit:   --threads              : 8, batch 8 (not changed)
0.01.070.670 I common_moe_cache_fit:   --moe-cache-mib        : 10049 (15673 free - 2015 model - 463 context - 2049 compute - 1024 margin - 72, at most the 16973 MiB of host weights)
0.01.070.673 I common_moe_cache_fit: same as: --moe-cache-mib 10049 --moe-cache-cpu-share 0.00 -lm mmap -t 8 -tb 8 -ub 8192 -b 8192
```
`placement-B-32768.txt`
```
0.01.052.841 I common_moe_cache_fit: MoE cache arguments, 16973 MiB of weights in the CPU:
0.01.052.844 I common_moe_cache_fit:   experts in the CPU     : kept as given
0.01.052.844 I common_moe_cache_fit:   --ubatch-size          : 8192, with --batch-size 8192 (2114 MiB of compute buffers on the devices, the cache keeps 2081 MiB of experts in them during generation)
0.01.052.844 I common_moe_cache_fit:   --load-mode            : mmap, kept as given
0.01.052.845 I common_moe_cache_fit:   --moe-cache-cpu-share  : 0.00 (not measured on this machine)
0.01.052.845 I common_moe_cache_fit:   --threads              : 8, batch 8 (not changed)
0.01.052.845 I common_moe_cache_fit:   --moe-cache-mib        : 9584 (15673 free - 2015 model - 863 context - 2114 compute - 1024 margin - 72, at most the 16973 MiB of host weights)
0.01.052.848 I common_moe_cache_fit: same as: --moe-cache-mib 9584 --moe-cache-cpu-share 0.00 -lm mmap -t 8 -tb 8 -ub 8192 -b 8192
```
`placement-B-8192.txt`
```
0.00.962.559 I common_moe_cache_fit: MoE cache arguments, 16973 MiB of weights in the CPU:
0.00.962.562 I common_moe_cache_fit:   experts in the CPU     : kept as given
0.00.962.562 I common_moe_cache_fit:   --ubatch-size          : 8192, with --batch-size 8192 (2049 MiB of compute buffers on the devices, the cache keeps 2036 MiB of experts in them during generation)
0.00.962.563 I common_moe_cache_fit:   --load-mode            : mmap, kept as given
0.00.962.563 I common_moe_cache_fit:   --moe-cache-cpu-share  : 0.00 (not measured on this machine)
0.00.962.563 I common_moe_cache_fit:   --threads              : 8, batch 8 (not changed)
0.00.962.563 I common_moe_cache_fit:   --moe-cache-mib        : 10249 (15673 free - 2015 model - 263 context - 2049 compute - 1024 margin - 72, at most the 16973 MiB of host weights)
0.00.962.566 I common_moe_cache_fit: same as: --moe-cache-mib 10249 --moe-cache-cpu-share 0.00 -lm mmap -t 8 -tb 8 -ub 8192 -b 8192
```
`placement-D-16384.txt`
```
0.01.008.631 I common_moe_cache_fit: MoE cache arguments, 15664 MiB of weights in the CPU:
0.01.008.634 I common_moe_cache_fit:   experts in the CPU     : kept as given
0.01.008.635 I common_moe_cache_fit:   --ubatch-size          : 8192, with --batch-size 8192 (2049 MiB of compute buffers on the devices, the cache keeps 2030 MiB of experts in them during generation)
0.01.008.635 I common_moe_cache_fit:   --load-mode            : mmap, kept as given
0.01.008.635 I common_moe_cache_fit:   --moe-cache-cpu-share  : 0.00 (not measured on this machine)
0.01.008.635 I common_moe_cache_fit:   --threads              : 8, batch 8 (not changed)
0.01.008.635 I common_moe_cache_fit:   --moe-cache-mib        : 9740 (15673 free - 2324 model - 463 context - 2049 compute - 1024 margin - 72, at most the 15664 MiB of host weights)
0.01.008.638 I common_moe_cache_fit: same as: --moe-cache-mib 9740 --moe-cache-cpu-share 0.00 -lm mmap -t 8 -tb 8 -ub 8192 -b 8192
```
`placement-D-32768.txt`
```
0.01.254.002 I common_moe_cache_fit: MoE cache arguments, 15664 MiB of weights in the CPU:
0.01.254.005 I common_moe_cache_fit:   experts in the CPU     : kept as given
0.01.254.005 I common_moe_cache_fit:   --ubatch-size          : 8192, with --batch-size 8192 (2232 MiB of compute buffers on the devices, the cache keeps 2199 MiB of experts in them during generation)
0.01.254.005 I common_moe_cache_fit:   --load-mode            : mmap, kept as given
0.01.254.006 I common_moe_cache_fit:   --moe-cache-cpu-share  : 0.00 (not measured on this machine)
0.01.254.006 I common_moe_cache_fit:   --threads              : 8, batch 8 (not changed)
0.01.254.006 I common_moe_cache_fit:   --moe-cache-mib        : 9157 (15673 free - 2324 model - 863 context - 2232 compute - 1024 margin - 72, at most the 15664 MiB of host weights)
0.01.254.009 I common_moe_cache_fit: same as: --moe-cache-mib 9157 --moe-cache-cpu-share 0.00 -lm mmap -t 8 -tb 8 -ub 8192 -b 8192
```
`placement-D-8192.txt`
```
0.01.188.474 I common_moe_cache_fit: MoE cache arguments, 15664 MiB of weights in the CPU:
0.01.188.477 I common_moe_cache_fit:   experts in the CPU     : kept as given
0.01.188.477 I common_moe_cache_fit:   --ubatch-size          : 8192, with --batch-size 8192 (2049 MiB of compute buffers on the devices, the cache keeps 2036 MiB of experts in them during generation)
0.01.188.477 I common_moe_cache_fit:   --load-mode            : mmap, kept as given
0.01.188.478 I common_moe_cache_fit:   --moe-cache-cpu-share  : 0.00 (not measured on this machine)
0.01.188.478 I common_moe_cache_fit:   --threads              : 8, batch 8 (not changed)
0.01.188.478 I common_moe_cache_fit:   --moe-cache-mib        : 9940 (15673 free - 2324 model - 263 context - 2049 compute - 1024 margin - 72, at most the 15664 MiB of host weights)
0.01.188.482 I common_moe_cache_fit: same as: --moe-cache-mib 9940 --moe-cache-cpu-share 0.00 -lm mmap -t 8 -tb 8 -ub 8192 -b 8192
```
```
== B ctx=8192 17:18:41
-- VRAM deste processo (nvidia-smi):
3378745, 14856 MiB
-- RAM residente por arquivo GGUF ANTES:
/models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf          resident    13471 MB of    19223 MB mapped
/models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf          resident      326 MB of    10987 MB mapped
-- RAM do container: 2.279GiB / 22GiB
-- leitura de disco do processo durante a resposta: 0 MB em 4 s
-- RAM residente por arquivo GGUF DEPOIS:
/models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf          resident    13471 MB of    19223 MB mapped
/models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf          resident      326 MB of    10987 MB mapped
-- CPU do container durante a resposta (amostras): 99.79 91.69 
-- janela UTC 17:18:43-17:18:46 (ver pcie.txt para rx MB/s na janela)
```
```
== D ctx=8192 17:33:32
-- VRAM deste processo (nvidia-smi):
3473498, 14874 MiB
-- RAM residente por arquivo GGUF ANTES:
/models/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf        resident      326 MB of    10987 MB mapped
/models/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf        resident    13473 MB of    18121 MB mapped
-- RAM do container: 3.509GiB / 22GiB
-- leitura de disco do processo durante a resposta: 410 MB em 4 s
-- RAM residente por arquivo GGUF DEPOIS:
/models/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00002-of-00002.gguf        resident      326 MB of    10987 MB mapped
/models/UD-Q3_K_XL/Qwen4-35B-A3B-UD-Q3_K_XL-00001-of-00002.gguf        resident    13349 MB of    18121 MB mapped
-- CPU do container durante a resposta (amostras): 100.41 91.94 
-- janela UTC 17:33:34-17:33:37 (ver pcie.txt para rx MB/s na janela)
```

## Long context: planted bugs (automatic scoring; a separate judge model checks afterwards)

| Model/config | Bundle | Prompt tok | Found | P1 SQL | P2 off-by-one | P3 lock | P4 cents/euros (2 files) | P5 None (2 files) | Findings outside the planted ones | Decode tok/s | Total s |
|---|---|---|---|---|---|---|---|---|---|---|---|

