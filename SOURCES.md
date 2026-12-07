# Sources

Every number in this repository comes from a readout of the Shadow-MoE research repository. That repository is not
public yet.

## The readouts

| Name | Date | What it measured |
|---|---|---|
| **E2** | 2026-12-06 | Host A, an RTX 4090 with an AMD EPYC 7452. It timed live in llama.cpp, against demand loading: the token-only and KV-borrow 360 shadows, the perfect predictor, and the recall on HS20-gate. It also ran the logits checks. |
| **E3** | 2026-12-07 | Host B, an RTX 4090 with an AMD EPYC 7282. It timed the KV-borrow 512 against the 360 and the perfect predictor live, measured the 512's recall on HS20-gate, and checked the engine's route agreement with the reference. |
| **KV-borrow 360 training** | 2026-12-06 | The KV-borrow 360's parameter count (1,304.2M, 1.117% of the target) and its offline recall. |
| **KV-borrow 512 training** | 2026-12-07 | The KV-borrow 512's parameter count (2,583.3M, 2.212%) and its offline recall. |
| **Baselines** | 2026-11 | The token-only shadow's parameter count (1.29B). |
| **Fresh-clone check** | 2026-12-07 | Host C, a rented RTX 4090 (AMD EPYC 7702, 54 threads of quota, 504 GiB RAM). It followed this README verbatim and measured the KV-borrow 360 with `./bench.sh` on the book windows and on `WINDOWS=hs20`, then checked `./run.sh`'s text with the shadow off and on. |

## Numbers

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
- The perfect predictor ran once, so it is compared with demand's first repeat, as the readouts compare it.
- `bench/common.sh` (`paired`) computes the same statistic from the same per-run files.

## Facts checked for this kit

These come from the code, not from a readout:
- All 16 patches apply cleanly, in `patches/series` order, to llama.cpp `2392423`.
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
