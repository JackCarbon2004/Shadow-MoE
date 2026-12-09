# Sources

Every number in this repository comes from a readout of the Shadow-MoE research repository. That repository is not
public yet.

## The readouts

| Name | Date | What it measured |
|---|---|---|
| **CPU runner 1** | 2026-12-08 | Host 1, an RTX 4090 with 2 × AMD EPYC 7763 (31.1 CPUs of quota, 1,007 GB RAM). At equal VRAM against demand loading, hs20 windows, 20% cached: T-128, the token-only 128 and T-360 on the CPU runner; the same files on the GPU (one pair each); the runner's cost with hints discarded; per-arm timing. |
| **CPU runner 2** | 2026-12-08 | Host 2, an RTX 4090 with an AMD EPYC 7443 (13.6 CPUs of quota, 251 GB RAM). T-128 on the CPU runner at 20% (hs20 and book windows) and with the whole card (35.9%); the token-only 128 on the runner; T-128 Q4_0 on the GPU with the gate; the gate and thread variants; the first-token wait. |
| **CPU runner 3** | 2026-12-08 | Host 4, a rented card listed as an RTX 4090 that reports 49,140 MiB (cache sizes are the 24 GB card's; the whole-card block capped at 24,564 MiB), AMD EPYC 7763 (35.0 CPUs of quota, 1,007 GB RAM). Patch 0039 (the runner reads the prompt in the background): T-128 on the runner against demand at equal VRAM, decode and end to end, at 20% (hs20 and book) and with the whole card; the old wait on the same host; 2 threads; T-128 F16 and the token-only 128 on the GPU (one pair each). |
| **Step-by-step check 3** | 2026-12-09 | Host 5, an RTX 4090 with an AMD EPYC 7452 (13.6 CPUs of quota, 756 GiB RAM), the shipped build. It followed this README step by step (the kit unpacked in place of the clone, the engine built from `patches/`): `./bench.sh` on the book and hs20 windows. |
| **Step-by-step check 4** | 2026-12-09 | Host 6, an RTX 4090 with an AMD EPYC 7543 (12.75 CPUs of quota, 695 GiB RAM), the shipped build, the same way: `./bench.sh` on the book windows, with the host's load sampled every 10 s. |
| **Fresh-clone check 2** | 2026-12-08 | Host 3, a third rented RTX 4090 (AMD EPYC 7352, 251 GB RAM), before patch 0039. It followed drop 2's README step by step (the kit unpacked in place of the clone, the engine built from `patches/` since the fork tag was not public yet): `./bench.sh` on the book and hs20 windows, `./run.sh` with the shadow off and on, `SHADOW=f128`, and `SHADOW=128gpu bench/equal_vram.sh`. |
| **T-128 training** | 2026-12-08 | T-128's offline recall: 28,800 updates from the token-only 128, borrowing the target's KV cache. Its parameter count, 185.76M, is the engine's own count when it loads the GGUF (CPU runner 1's load log). |
| **Equal-VRAM checks of drop 1** | 2026-12-07/08 | The F16 KV-borrow 360 against demand given its VRAM as cache, on two hosts (−9.11%, −9.93%), and its Q8_0 (−3.19%) and Q4_0 (+1.19%) files. |
| **E2** | 2026-12-06 | Host A, an RTX 4090 with an AMD EPYC 7452. It timed live in llama.cpp, against demand loading: the token-only and KV-borrow 360 shadows, the perfect predictor, and the recall on HS20-gate. It also ran the logits checks. |
| **E3** | 2026-12-07 | Host B, an RTX 4090 with an AMD EPYC 7282. It timed the KV-borrow 512 against the 360 and the perfect predictor live, measured the 512's recall on HS20-gate, and checked the engine's route agreement with the reference. |
| **KV-borrow 360 training** | 2026-12-06 | The KV-borrow 360's parameter count (1,304.2M, 1.117% of the target) and its offline recall. |
| **KV-borrow 512 training** | 2026-12-07 | The KV-borrow 512's parameter count (2,583.3M, 2.212%) and its offline recall. |
| **Baselines** | 2026-11 | The token-only shadow's parameter count (1.29B). |
| **Fresh-clone check** | 2026-12-07 | Host C, a rented RTX 4090 (AMD EPYC 7702, 54 threads of quota, 504 GiB RAM). It followed drop 1's README verbatim and measured the KV-borrow 360 with `./bench.sh` on the book windows and on `WINDOWS=hs20`, then checked `./run.sh`'s text with the shadow off and on. |

## Numbers

### Drop 2 (the CPU runner)

| Number | Source |
|---|---|
| With patch 0039 (the shipped build), T-128 on the runner, 20%: hs20 decode +9.27% (+9.28, +9.11, +9.41; 19.610 against 21.427 ms/token), end to end +5.92% (+5.94, +5.94, +5.88; window 3,871.3 against 4,100.6 ms); book decode +7.64% (+7.66, +7.60, +7.65; 17.691 against 19.041), end to end +4.76% (+4.73, +4.80, +4.75; 3,539.3 against 3,707.7 ms) | CPU runner 3 |
| With patch 0039 on two more hosts, 20%: host 5 book decode +4.27% (+3.25, +4.22, +5.34; 21.660 against 22.584 ms/token), end to end +2.58% (+2.17, +3.70, +1.88); host 5 hs20 decode +3.52% (+9.40, +2.56, −1.39; 24.822 against 25.651), end to end +0.56% (+6.02, −0.56, −3.77), with demand's own runs slowing about 14% during it; host 6 book decode +22.76% (+18.61, +24.61, +25.05; 19.947 against 24.472), end to end +15.41% (+10.73, +16.86, +18.66); logits identical, peak VRAM equal | Step-by-step checks 3 and 4 |
| With patch 0039, whole card (35.9%): decode +5.67% (+5.98, +5.63, +5.41; 11.833 against 12.504 ms/token), end to end +3.16% (+3.36, +3.15, +2.97; 2,577.4 against 2,658.9 ms) | CPU runner 3 |
| Tokens/s with 0039: 46.7 → 51.0 (hs20, 20%), 52.5 → 56.5 (book), 80.0 → 84.5 (whole card) | Derived from CPU runner 3's ms/token |
| With 0039: prompt 1.9–2.6 ms longer than demand's (block means); 9–18 catch-up tokens per window without hints; a reply is at most ~4 ms behind demand meanwhile and ahead for good after 2 (hs20), 13 (book), 19 (whole card) and 20 (2 threads) tokens, from the per-step times; background prompt pass about 250–290 ms on 4 threads; target prompt 1.27 of a 4.10 s window (hs20, 20%) | CPU runner 3 |
| The old wait on host 4: decode +10.10% (+10.07, +10.15, +10.10), end to end −0.34% (−0.06, −0.32, −0.65); 0039's decode is 0.83 point lower | CPU runner 3 |
| With 0039, 2 threads: decode +8.40%, end to end +5.30% (one pair); on the GPU at equal VRAM (demand at 20.7%, one pair each): T-128 F16 +5.56% / +2.28%, token-only 128 +3.48% / +1.94% (decode / end to end) | CPU runner 3 |
| Logits identical to demand in all 35 runs on the patch-0039 build (7 of them with LLAMA_SHADOW_PREFILL_ASYNC=0) | CPU runner 3 |
| Before 0039 (decode only), T-128 on the CPU runner, hs20, 20%: +9.84% (+9.17, +9.89, +10.45; 19.779 against 21.725 ms/token) on host 1; +10.38% (+10.41, +10.44, +10.27; 19.186 against 21.176) on host 2 | CPU runner 1; CPU runner 2 |
| T-128 on the runner, book windows, 20%: +8.66% (+8.72, +8.60, +8.66; 17.301 against 18.799 ms/token) | CPU runner 2 |
| T-128 on the runner, whole card (35.9% for both arms): +6.76% (+7.55, +7.62, +5.11; 11.559 against 12.340 ms/token) | CPU runner 2 |
| Tokens/s 47.2 → 52.1 (hs20, 20%), 53.2 → 57.8 (book), 81.0 → 86.5 (whole card) | Derived from CPU runner 2's ms/token |
| T-128 Q4_0 on the GPU, gate 0.10: +7.58% (hs20, 20%; demand at 20.4% for its 206 MiB), +3.79% with the whole card | CPU runner 2 |
| Token-only 128 on the runner: +8.25% (host 1), +8.19% (host 2), +6.40% (book) | CPU runner 1; CPU runner 2 |
| T-360 on the runner +5.76% (against demand at 20.7%); on the GPU in F16 −7.74% (one pair) | CPU runner 1 |
| The runner's VRAM 2 MiB (VRAM 0.00 MiB reported by the engine), host memory 326 MiB | CPU runner 1; CPU runner 2 |
| Runner step per token: T-128 4.73 ms (host 1, 4 threads), 3.12 ms (host 2); late hints 6.8%, 6.2%; T-360 12.11 ms, 20.6% late | CPU runner 1; CPU runner 2 |
| Before 0039: hints discarded: −0.59% (host 2, 4 threads, one pair); 2 threads: +10.32% (host 2, one pair); gate 0.20: −2.5 points against 0.10 | CPU runner 2 |
| Before 0039, first token: 223 ms more per 512-token prompt (T-128, 4 threads, host 2; 241 ms whole card, 231 ms book), 341 ms (host 1, 4 threads), 381 ms (host 2, 2 threads) | CPU runner 1; CPU runner 2 |
| The runner's K/V borrow: about 2.1 of its 4.7 ms per token at 640 tokens (host 1) | CPU runner 1 |
| Recall@4 on HS20-gate: T-128 67.36 (on the runner 67.36, Q4_0 on the GPU 66.54), token-only 128 59.06 on the GPU, 59.09 on the runner | CPU runner 2's gate runs |
| Before 0039: logits identical to demand in all 105 timed runs (46 on host 1, 59 on host 2) | CPU runner 1; CPU runner 2 |
| Fresh-clone check 2 (before 0039): T-128 book +7.91% (+8.38, +7.87, +7.48; 17.993 against 19.417 ms/token), hs20 +9.39% (+9.32, +9.19, +9.65; 19.825 against 21.685), logits identical; `./run.sh` text identical off and on; f128 book +6.14%; T-128 Q4_0 on the GPU at equal VRAM, book +5.40% | Fresh-clone check 2 (`./bench.sh`'s own lines) |
| Drop 1's F16 KV-borrow 360 at equal VRAM: −9.11% (hs20, 3 pairs), −9.93% (book, 3 pairs), −7.74% (hs20, one pair, host 1); Q8_0 −3.19%, Q4_0 +1.19% | Equal-VRAM checks of drop 1; CPU runner 1 |
| GGUF sizes and sha256 of the 128-wide files: exported from the training checkpoints on 2026-12-08 and identical to the files the pods built (F16); the Q4_0 file has the pod's exact size | T-128 training; CPU runner 2's conversion log |

### Drop 1 (shadows on the GPU, 20% for both arms, not equal VRAM)

| Number | Source |
|---|---|
| Demand 21.583 ms/token (host A); 24.013 ms/token (host B) | E2; E3 |
| Shadow ms/token: token-only 19.968, KV-borrow 360 19.705 (host A); KV-borrow 360 22.139, KV-borrow 512 22.006 (host B); perfect predictor 17.261 (A), 19.680 (B) | E2; E3 |
| Decode tokens/s against demand: token-only +8.08%, KV-borrow 360 +9.53% (host A); KV-borrow 360 +8.46%, KV-borrow 512 +9.12% (host B); perfect predictor +25.2% (A), +21.9% (B) | Derived from the E2 and E3 runs' per-run timings; method below |
| KV-borrow over token-only +1.3% (bar 2%, AMBIGUOUS); 512 over 360 +0.60% (bar 1%, AMBIGUOUS) | E2; E3 (pre-registered calls) |
| Recall@4 on HS20-gate: token-only 61.68, KV-borrow 360 68.78, KV-borrow 512 70.99 | E2; E3 |
| Engine routes against the reference: 91.4% of expert picks (91.43%), 73.0% exact sets, 85.6% at layers 28–35 | E2; E3 |
| Logits identical to demand loading in every timed run | E2; E3; fresh-clone check |
| Fresh-clone check, KV-borrow 360: +7.00% (hs20 windows; 22.472 against 24.048 ms/token; pairs +7.06, +4.72, +9.23), +8.30% (book windows; 20.125 against 21.794 ms/token; pairs +9.92, +6.59, +8.39), logits identical | Fresh-clone check (`./bench.sh`'s own lines) |
| `./run.sh`: the shadow enabled, the text byte-identical with `SHADOW=off` at TEMP=0 | Fresh-clone check |
| "About 7–9.5%": the KV-borrow 360's +7.00% (host C), +8.46% (B), +9.53% (A) | E2; E3; fresh-clone check |
| The transport: the same hints gave about +1.3% decode tokens/s on the simpler transport (21.305 against 21.583 ms/token, host A, hs20, 3 pairs) | E2 |
| KV-borrow 360 over token-only in recall: +7.10 points (68.78 − 61.68) | E2 |
| The KV-borrow 360 keeps 2,488 MiB of F16 weights on the GPU (its 2,608,507,808-byte GGUF); 20% of the experts is 11,648 MiB | Derived from the GGUF size and the target's 58,244 MiB of experts |
| The KV-borrow 360's cost with its hints dropped: it added 1.11% to decode time per token (host A, hs20, 2 pairs, simpler transport) | E2 |
| Peak VRAM 17,178 MiB (KV-borrow 360) and 19,584 MiB (KV-borrow 512), at 20% resident | E2; E3 |
| Hosts: CPU, threads of quota, RAM, RTX 4090 on PCIe gen 4 x16, driver 595.112.07 | E2; E3 host records |
| GGUF sizes and sha256 | The E2 and E3 runs' conversion logs; the calibration file was rebuilt from E2's calibration map on 2026-12-07 |
| Target file `gpt-oss-120b-MXFP4.gguf`, 58,244 MiB of expert tensors, ggml-org revision `f5999036…` | E2/E3 setup logs; the revision is the repository's last commit (2026-11-12) before the runs (2026-12-06/07) |

**How decode tokens/s is derived.**
- For each pair, divide demand's ms/token by the shadow's ms/token and subtract 1. Average the 3 pairs.
- End to end is the same ratio for a window's prompt plus all 128 decode steps (`prefill_ms` + every `step_ms` in a
  run's file, averaged over its 16 windows).
- The perfect predictor ran once, so it is compared with demand's first repeat, as the readouts compare it.
- `bench/common.sh` (`paired`, `paired_e2e`) computes the same statistics from the same per-run files.

## Facts checked for this kit

These come from the code, not from a readout:
- All 23 patches apply cleanly, in `patches/series` order, to llama.cpp `2392423`. The resulting tree is the one the
  CPU-runner hosts built, apart from two code comments; patch 0039's code is the same as the one host 4 ran.
- `--moe-cache-mib`, `--moe-cache-cpu-share`, `--load-mode` and `--cpu-moe` exist in upstream llama.cpp at `2392423`.
- **Where the shadow runs.** It forecasts only where the application calls `llama_shadow_notify_sampled`, which only
  `llama-completion` and `llama-shadow-tf` do. Past the shadow's 1,024 positions, or with several sequences, hints stop
  and decoding continues with demand loading.
- **No gpt-oss-120b weights are copied into the shadow GGUFs.**
  - The shadows are trained from random initialization on gpt-oss-120b's routing decisions.
  - The KV-borrow layers read the target's KV cache at run time, and its rotary embedding, but store none of it.
  - The files carry the target's tokenizer identity as a string, not its vocabulary.
- **The benchmark windows** (`hs20-*-windows.i32`) are token IDs of FineWeb-Edu text
  (`HuggingFaceFW/fineweb-edu`, `sample/10BT/000_00000.parquet`), from held-out shard 20 of the first gpt-oss-120b
  routing trace.
- **The bundled book text** is the start of Jane Austen, *Pride and Prejudice* (1813), public domain.
