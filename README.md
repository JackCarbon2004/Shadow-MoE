# Shadow-MoE: expert prefetching for gpt-oss-120b in llama.cpp, driven by a small shadow model

**5–6% faster end to end and 8–9% more decode tokens/s at equal VRAM with a 20% expert cache on our main test host;
about 3% and 6% using the whole card. On two more hosts the same build measured +0.6% to +15% end to end and +3.5% to
+23% in decode: the gain depends on the host. That's gpt-oss-120b on a modified llama.cpp, one RTX 4090, batch 1, a
512-token prompt and a 128-token reply. The output is identical.**

- **What it is.** gpt-oss-120b doesn't fit on a 24 GB card, so most of its experts stay in system RAM and cross PCIe
  when the router picks them. A small **shadow** model mirrors the target's structure: the same 36 layers, 128 wide,
  about 0.16% of the parameters. It predicts the target's expert selections in advance, so llama.cpp can copy those
  experts to the GPU before they're needed.
- **It runs on the CPU.** The shadow runs on 2–4 spare host threads and keeps nothing on the GPU (2 MiB). Every byte of
  VRAM it doesn't use stays in the expert cache, so the comparison with demand loading is at **equal VRAM**. Equal VRAM
  is not equal resources: it uses CPU threads and 326 MiB of host RAM (see Caveats). It reads the prompt in the
  background, so the first token is not delayed (2–3 ms), but the first ~9–18 tokens of each reply run without hints.
- **What it isn't.** There is no speculative decoding, and no quantization of the target beyond gpt-oss-120b's own
  released MXFP4 weights.
- **Outputs are unchanged:** logits are identical to demand loading in every timed run. The target's own router
  always decides which experts run; the shadow only decides what to copy early.
- **The baseline** is on-demand expert loading through llama.cpp's GPU expert cache, given the same VRAM. This is
  **not** "faster than llama.cpp". Stock llama.cpp offload, such as computing experts on the CPU with `-ot` or
  `--n-cpu-moe`, is a different baseline that we haven't measured against.
- **Scope:**
  - one RTX 4090 at a time, batch 1, six rented server hosts (three with the shipped build's background prompt pass,
    patch 0039, which gained very different amounts);
  - contexts of at most 1,024 tokens (measured: prompt 512 + 128 new);
  - timed in our patched llama.cpp's benchmark program;
  - `./run.sh` generates for a single prompt (no chat loop) with the shadow on;
  - **server support is next**;
  - preliminary.

**Next:** results on Inkling 2 Mini, an open-weights MoE, are coming soon.

## Try it, and tell us how it runs

You need Linux with a 24 GB NVIDIA GPU, at least 80 GB of RAM, about 80 GB of free disk, and an x86-64 CPU with
AVX2/FMA/F16C and 4 spare threads.
- **NVIDIA driver and CUDA toolkit:** `nvidia-smi` and `nvcc --version` must both work.
- **Build tools and Python:** on Ubuntu or Debian, `sudo apt install build-essential git cmake python3-venv python3-pip`.

```bash
python3 -m venv ~/shadow-moe-venv && . ~/shadow-moe-venv/bin/activate    # Ubuntu 24.04 refuses pip outside a venv
pip install numpy pyyaml huggingface_hub
git clone https://github.com/JackCarbon2004/Shadow-MoE && cd Shadow-MoE
./bench.sh      # demand vs the shadow, paired; ~20 min after setup; prints one line to paste
```

Run the scripts from that same shell, or activate the venv again in a new one.

- **On a desktop,** leave the shadow its threads: `THREADS=$(( $(nproc) - 4 )) ./bench.sh`.
- **The first run does the setup:**
  - builds our llama.cpp fork (upstream `2392423` + 23 patches) with CUDA, about 10 minutes, quietly (logs in `work/`);
  - downloads gpt-oss-120b's MXFP4 GGUF (63.4 GB) from ggml-org. Hugging Face throttles large anonymous downloads,
    especially from shared cloud IPs (HTTP 429). If that happens, log in with a free account first: `hf auth login`
    (or set `HF_TOKEN`), then run `./bench.sh` again;
  - downloads the shadow (372 MB) from [Carbon04/Shadow-MoE](https://huggingface.co/Carbon04/Shadow-MoE), then
    checks its sha256.
- **Defaults:** T-128 (`kv-borrow-128`), the 128-wide KV-borrow shadow, on the CPU runner with 4 threads (`SHADOW_THREADS`), and 20% of
  the expert weights on the GPU. `RESIDENT=35.9 ./bench.sh` fills a headless 24 GB card instead (23.9 GB used; lower
  it if a display shares the GPU).
- **What to expect:** it depends on the host. On the default book windows our main host measured **+7.64%** decode
  and **+4.76%** end to end, and a busy shared host +4.27% / +2.58%. On our held-out windows (`WINDOWS=hs20`: 16
  windows of FineWeb-Edu text the shadow never trained on), +9.27% and +5.92% on the main host and +3.52% / +0.56% on
  the busy one. One more host gave +22.76% / +15.41% on the book, about three times the others; treat that as an
  outlier we can't fully explain (see "Two more hosts" below). The line `./bench.sh` prints has both.
- **Benchmark text:** by default, 16 windows of 1,024 tokens from the start of Jane Austen, *Pride and Prejudice*
  (1813), public domain, bundled in `bench/text/` and tokenized on your box with gpt-oss-120b's own vocabulary.
  `WINDOWS=hs20 ./bench.sh` runs on our held-out windows instead.
- **Share your result:** open a
  [Benchmark result issue](https://github.com/JackCarbon2004/Shadow-MoE/issues/new?template=benchmark-result.yml)
  with your card, PCIe generation, system RAM, CPU, and the line `./bench.sh` printed.
  - We have measured on RTX 4090s in EPYC servers only. Desktops, other cards, PCIe gen 3 and 5, and other cache sizes
    (`RESIDENT=10`, `RESIDENT=35.9`) are the most useful.
- **Generate:** `./run.sh "prompt"` generates one completion with the shadow on, in `llama-completion`.
  - It handles a single prompt, not a chat, with at most 1,024 tokens of prompt plus output.
  - It isn't timed for our numbers; `./bench.sh` is.
  - It ends with one line on stderr, for example
    `Shadow-MoE: shadow on (kv-borrow-128.f16.gguf, CPU runner, 4 threads), pump on; decode … ms/token; full log: work/run_<time>.log`.
  - `TEMP=0 ./run.sh "prompt"` and `SHADOW=off TEMP=0 ./run.sh "prompt"` are greedy runs with the shadow on and off:
    their text should be identical.
  - `SHADOW=128gpu` runs T-128's Q4_0 file on the GPU instead, for a box without spare CPU threads (below).
  - `SHADOW=f128` runs the token-only 128, the same size without the KV borrow: the control for T-128 (3 threads, and it
    prefetches only hints scored above 0.12, as measured).

## Results

T-128 on the CPU runner against demand loading at **equal VRAM**, the build this kit ships (with patch 0039):
- **Decode** is demand's ms/token over the shadow's, minus 1, per pair, averaged over 3 interleaved pairs, from
  teacher-forced decoding of 16 text windows (prompt 512 + 128 new tokens each).
- **End to end** is the same ratio for a whole window: the prompt plus all 128 decode steps.
- The shadow's own VRAM is 2 MiB, so demand loading and the shadow run with the same expert cache.

| Setting | Decode | End to end | ms/token (shadow / demand) |
|---|---|---|---|
| Held-out windows (hs20), 20% of the experts cached | **+9.27%** (+9.28, +9.11, +9.41) | **+5.92%** (+5.94, +5.94, +5.88) | 19.610 / 21.427 |
| Book windows (the default), 20% cached | **+7.64%** (+7.66, +7.60, +7.65) | **+4.76%** (+4.73, +4.80, +4.75) | 17.691 / 19.041 |
| hs20, the whole card (35.9% cached, 23.9 GB) | **+5.67%** (+5.98, +5.63, +5.41) | **+3.16%** (+3.36, +3.15, +2.97) | 11.833 / 12.504 |

- **Host** (host 4, our main test host): a rented server, AMD EPYC 7763, 35.0 CPUs of quota, 1,007 GB RAM. Its card is
  listed as an RTX 4090 but reports 49,140 MiB; every cache size here is the 24 GB card's, and the whole-card row is
  capped at 24,564 MiB.

**Two more hosts, the same build** (this README followed step by step with the kit's own `./bench.sh`, 20% cached,
3 pairs, logits identical, the same peak VRAM in both arms):

| Host | Windows | Decode | End to end | ms/token (shadow / demand) |
|---|---|---|---|---|
| Host 5 | Book | **+4.27%** (+3.25, +4.22, +5.34) | **+2.58%** (+2.17, +3.70, +1.88) | 21.660 / 22.584 |
| Host 5 | hs20 | **+3.52%** (+9.40, +2.56, −1.39) | **+0.56%** (+6.02, −0.56, −3.77) | 24.822 / 25.651 |
| Host 6 | Book | **+22.76%** (+18.61, +24.61, +25.05) | **+15.41%** (+10.73, +16.86, +18.66) | 19.947 / 24.472 |

- **Host 5:** RTX 4090 on PCIe gen 4 x16, AMD EPYC 7452, 13.6 CPUs of quota, 756 GiB RAM. Its hs20 pairs drifted:
  demand loading itself slowed about 14% over that run, which points to other work on the shared host.
- **Host 6, an outlier:** RTX 4090 on PCIe gen 4 x16, AMD EPYC 7543, 12.75 CPUs of quota, 695 GiB RAM, book windows
  only. Its gain is about three times the main host's, and its three pairs agree (+18.6% to +25.1%). What we know:
  demand loading was slow there (24.47 ms/token on the book, against 19.04 on host 4), so there were more misses to
  hide, while the shadow arm ran at 19.95 ms/token. What we don't know is why demand loading was that slow on the same
  card and PCIe link; we didn't profile the host's memory or PCIe throughput. Don't expect this number.
- **The gain depends on the host.** On the book windows the three hosts measured +4.27%, +7.64% and +22.76% decode. It
  grows with how slowly demand loading brings experts in, and shrinks when the host's CPUs are busy with other work,
  since the shadow needs its threads on time. Run `./bench.sh` on yours.
- **In tokens/s:** 46.7 → 51.0 at 20% (hs20) and 52.5 → 56.5 (book); with the whole card, 80.0 → 84.5. A whole window
  (prompt + 128 tokens) took 4.10 → 3.87 s at 20% (hs20).
- **End to end is lower than decode** because the target's own prompt pass, which the shadow doesn't speed up, is
  about a third of a window (1.27 of 4.10 s at 20%). Longer replies move the end-to-end figure toward the decode one.
  The decode figure skips each window's first two steps (warm-up, the slowest steps after a prompt); end to end counts
  every step, so 1.27 s + 128 × 21.4 ms is about 90 ms short of the 4.10 s window.
- **The first ~9–18 tokens of each reply** run without hints while the shadow reads the prompt in the background
  (about 9 at 20%, 12 on the book, 17 with the card full). Until then a reply is within ~4 ms of demand loading, either
  side; it is ahead for good after 13 tokens on the book and 19 with the whole card. On hs20 at 20% the two are within
  2 ms of each other (timing noise) until the hints start, and the shadow is ahead from then on. At 20% (hs20), after the first 16
  steps, step times equal the old build's.
- **The whole card gains less.** A bigger cache leaves fewer misses to hide. The 20% setting stands for a tighter
  budget, such as a smaller card, a longer context, or other things on the GPU.

**Before patch 0039** the shadow read the prompt before the first token: decode was about 0.8 point higher, but the
first token waited 223–341 ms and a 128-token reply came out about even end to end at 20% cache (on host 4: decode
+10.10%, end to end −0.34%), and behind with the whole card (host 2: −5.08%). Decode only, equal VRAM, 3 pairs, logits
identical, on three more hosts:

| Setting | Host 1 | Host 2 | Host 3 (fresh clone) |
|---|---|---|---|
| hs20, 20% | +9.84% (+9.17, +9.89, +10.45) | +10.38% (+10.41, +10.44, +10.27) | +9.39% (+9.32, +9.19, +9.65) |
| Book, 20% | — | +8.66% (+8.72, +8.60, +8.66) | +7.91% (+8.38, +7.87, +7.48) |
| hs20, whole card (35.9%) | — | +6.76% (+7.55, +7.62, +5.11) | — |

- **Hosts:** RTX 4090s on PCIe gen 4 x16 in rented servers. Host 1: 2 × AMD EPYC 7763, 31.1 CPUs of quota, 1,007 GB
  RAM. Host 2: AMD EPYC 7443, 13.6 CPUs, 251 GB. Host 3: AMD EPYC 7352, drop 2's README (before patch 0039) followed step
  by step from a fresh clone (2026-12-08); `./run.sh` gave the same text with the shadow off and on.
- `LLAMA_SHADOW_PREFILL_ASYNC=0` restores the old behaviour.

**Other shadows, the same way** (decode, equal VRAM, 3 pairs, logits identical; hosts 1 and 2, before patch 0039):

| Shadow | Where it runs | hs20, 20% | Notes |
|---|---|---:|---|
| T-128 (KV-borrow, 128 wide, 185.8M params) | CPU runner | **+9.84%** / **+10.38%** | the default; recall@4 67.36 (share of the target's top-4 experts it predicts, on 16 held-out windows) |
| T-128, Q4_0 file, score gate 0.10 | GPU (206 MiB) | +7.58% (host 2; demand at 20.4%) | `SHADOW=128gpu bench/equal_vram.sh` (book windows by default: +5.40% on host 3); +3.79% with the whole card (shadow at 35.5%, demand at 35.9%); recall@4 66.54 |
| Token-only 128 (181.0M params) | CPU runner | +8.25% / +8.19% | `SHADOW=f128`, the control: T-128 without the KV borrow; +6.40% on the book; recall@4 59.09 |
| T-360 (KV-borrow, 360 wide, drop 1) | CPU runner | +5.76% (host 1; demand at 20.7%, charged for a one-time 395 MiB memory reading) | its 12 ms step on the CPU makes a fifth of its hints late; no script preset (`SHADOW=360` runs it on the GPU) |
| T-360 | GPU, F16 (2.5 GB) | **−9.11%** (another host) | also −7.74% (host 1, one pair) and −9.93% (book, a third host); see "Drop 1" |

- **Why the small shadow wins:** on the CPU, T-128 computes a token's whole forecast in 3–5 ms on 4 threads, and 6–7%
  of its hints arrive late once it has caught up. T-360 predicts a little better (68.78 against 67.36) but is too slow
  there.
- **The shadow's cost:** with its hints computed and then thrown away, the runner slowed decode by 0.59% (host 2,
  4 threads, one pair).
- **Two threads:** on host 4 with patch 0039, +8.40% decode and +5.30% end to end (one pair), against +9.27% and
  +5.92% on four. Before 0039, two threads gave the same gain as four on host 2 (+10.32%, one pair).
- **On the GPU, at equal VRAM** (host 4, one pair each, hs20, F16, no score gate; end to end / decode): T-128 +2.28% /
  +5.56%, token-only 128 +1.94% / +3.48%. The CPU runner is the better place for it.

## Drop 1: shadows on the GPU (superseded)

Drop 1 (2026-12-07) ran 360- and 512-wide shadows on the GPU in F16 and reported **+7 to +9.5%**. Those figures
compared both arms at 20% of the experts and left out the shadow's own 2.6–5.2 GB of VRAM. **Given that VRAM as more
expert cache, demand loading wins:** the F16 T-360 measured −9.11% (hs20, 3 pairs) and −9.93% (book, 3 pairs) at equal
VRAM on two hosts, and −7.74% (hs20, one pair) on a third. Quantized, it narrows (Q8_0 −3.19%, Q4_0 +1.19%). Moving the shadow to the CPU is what fixed it.

The drop-1 files stay on the weights repo for experimenting, with `SHADOW=360` and `SHADOW=512`, and
`bench/equal_vram.sh` compares any GPU shadow with demand at equal VRAM. `bench/repro_e2.sh` reproduces drop 1's
ladder. Its numbers are in [SOURCES.md](SOURCES.md) and `data/results.json`. The curve below is drop 1's: recall
against speed at 20% for both arms, **not** at equal VRAM.

![Drop 1: recall to speed at 20% resident, two hosts, not equal VRAM](docs/curve.svg)

## What's in the release

- **Weights:** [Carbon04/Shadow-MoE](https://huggingface.co/Carbon04/Shadow-MoE), GGUF files for the patched
  llama.cpp:

  | File | Bytes | sha256 |
  |---|---:|---|
  | `kv-borrow-128.f16.gguf` (T-128, the default) | 371,635,744 | `037039db3e4ad008434f1c21390cd62b9bf2f05fc36d70206d323d95ddc439e5` |
  | `kv-borrow-128.q4_0.gguf` (T-128 for the GPU) | 147,797,600 | `4eea5018cff413d31218e7c9f0dc82e9a5048d9f2bb28b33578b2cefa134544a` |
  | `token-only-128.f16.gguf` | 362,054,624 | `122c0df46002f35271b9e416c8c7b355d4461e3835e624f2d3bd58318b810bd4` |
  | `kv-borrow-360.f16.gguf` (drop 1) | 2,608,507,808 | `c64c751daf31713d95b68f7d3ac752243044207e883b681889381d67f87b0b7a` |
  | `kv-borrow-512.f16.gguf` (drop 1) | 5,166,689,824 | `1426f676485faae10b40638a70ffc68f5af33c55bd3d4055b2796f30835467ea` |
  | `token-only-360.f16.gguf` (drop 1) | 2,581,721,568 | `71a9d3c7ad3f75574e42c355824334ab3e9a3fd7b8922a86a8e59d6975bbb3e3` |
  | `token-only-360.calib.gguf` (its calibration file) | 100,896 | `73ab79e35c005e2585752a268dfb9302236a41e634a1775fa38b4ccca8e6b0a5` |
  | `hs20-pairs-windows.i32` (benchmark windows) | 65,536 | `4744782a9db5a78bcbce001fbce6b3df89fe4109753f780d5910d39bf40fcfbe` |
  | `hs20-gate-windows.i32` (recall-set windows) | 65,536 | `fa3ab3e33b023737189a8b7481221641042ba4242fe9175f25595d640b65163d` |

  - The repo's [`SHA256SUMS`](https://huggingface.co/Carbon04/Shadow-MoE/blob/main/SHA256SUMS) lists the same hashes,
    and `bench/fetch.sh` checks every file it downloads.
  - **No gpt-oss-120b weights are in these files.** The shadows were trained from random initialization on
    gpt-oss-120b's routing decisions. The KV-borrow layers read the target's KV cache at run time but store none of it.
  - The PyTorch training checkpoints are not released.
- **Engine:** our llama.cpp fork, plus the same changes as [patches](patches/) (see Reproduce).
- **Scripts:** `./bench.sh`, `./run.sh` (one prompt), and `bench/` for building, downloading and the comparisons.

## Is the output unchanged?

Yes, by construction, and we check it:

- **Logits match.** Every timed run produced per-step logits hashes identical to demand loading's, in every window:
  140 runs on hosts 1, 2 and 4 (35 of them on the patch-0039 build), and every run of the step-by-step checks on hosts
  3, 5 and 6. The benchmark
  scripts repeat this check.
- **The routes match the reference.** The engine's routes, which are exactly what runs, agree with the Hugging Face
  reference implementation's routes at **91.4%** of expert picks on HS20-gate (73,728 lookups; 73.0% exact top-4
  sets; 85.6% at layers 28–35). The shadows' recall is scored against the reference routes, so their recall of what
  the engine actually routes is somewhat lower in the deep layers.

## Reproduce

Requirements, from the measured runs:
- **A 24 GB NVIDIA GPU.** Every host had an RTX 4090 (host 4's reports 48 GB; we capped it at 24).
- **An x86-64 CPU with AVX2, FMA and F16C, and 4 spare threads** for the shadow. Without AVX2 (older x86, ARM) the
  runner falls back to plain loops and will be far slower. The runner adds 326 MiB of host memory.
- **Threads:** `THREADS` (llama.cpp's own) defaults to every CPU the box or container grants. On a desktop, give the
  shadow room: `THREADS=$(( $(nproc) - 4 )) ./bench.sh`.
- **At least 80 GB of system RAM.** That was the floor we rented at; the hosts we got had 251 GB and 1,007 GB.
  Smaller boxes are untested.
- **Linux and CUDA are the only tested path.** You also need git, cmake, a C++17 compiler, and python3 with numpy,
  pyyaml (both for llama.cpp's gguf-py) and huggingface_hub.
- **About 80 GB of free disk:** the 63.4 GB target, the 372 MB shadow and about 3 GB of build.

What the scripts download and set: everything comes from public artifacts.
- **Engine:** [our llama.cpp fork](https://github.com/JackCarbon2004/llama.cpp/tree/shadow-moe-drop2) at tag
  `shadow-moe-drop2`.
  - That is upstream [`2392423`](https://github.com/ggml-org/llama.cpp/commit/239242322dc24e8c15a458b1beae5064e3358cf8)
    plus the 23 patches in [patches/](patches/), applied in [series](patches/series) order. The fork's
    `UPSTREAM.md` lists them. Patches 0035–0039 are the CPU runner; 0039 reads the prompt in the background.
  - `FROM_PATCHES=1 bench/build.sh` builds the same tree from upstream and the patch files instead.
  - By hand: `cmake -B build -DGGML_CUDA=ON -DLLAMA_CURL=OFF -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
    --target llama-completion llama-shadow-tf llama-tokenize`.
- **Target:** `gpt-oss-120b-MXFP4.gguf` from [ggml-org/gpt-oss-120b-GGUF](https://huggingface.co/ggml-org/gpt-oss-120b-GGUF),
  with 58,244 MiB of expert tensors. The scripts warn if yours differs.
- **Shadows and windows:** from our weights repo [Carbon04/Shadow-MoE](https://huggingface.co/Carbon04/Shadow-MoE),
  sha256-checked.
- **`./run.sh`** runs `llama-completion` with:
  - flags: `-c 1024 -b 512 -ub 512 -ngl 99 --cpu-moe --moe-cache-mib <RESIDENT% of the expert bytes>
    --moe-cache-cpu-share 0 --load-mode none --no-context-shift -no-cnv -n 256`;
  - env: `LLAMA_SHADOW_GGUF=kv-borrow-128.f16.gguf LLAMA_MOE_CACHE_PUMP=1 LLAMA_MOE_CACHE_LEAD=36
    LLAMA_MOE_CACHE_PREFETCH_INFLIGHT=3 LLAMA_SHADOW_CPU=1 LLAMA_SHADOW_CHUNKS=36 LLAMA_SHADOW_THREADS=4
    LLAMA_SHADOW_PREPUMP=1 LLAMA_SHADOW_GATE=0.10`;
  - `SHADOW=off` drops the env and keeps the flags: that is demand loading.
- **`./bench.sh`** runs `llama-shadow-tf` (the teacher-forced harness) with the same flags and env as the measured runs:
  - `--windows <the 16 benchmark windows> --rows 0-15 --tf-prompt 512 --tf-new 128`;
  - `LLAMA_MOE_CACHE_CLOCK=2` (the per-layer clock, on in our pairs);
  - NUMA pinning where the host allows it, 3 pairs.
  - It checks that the CPU runner really ran, with no shadow VRAM, and that the logits match.
- **`SHADOW` values:** `128` (default, CPU runner), `f128` (the control, CPU runner), `128gpu` (GPU, Q4_0), `360` and
  `512` (drop 1, GPU F16, experimental; time them with `bench/equal_vram.sh`), `off`.
- **Knobs:** `RESIDENT`, `PAIRS`, `SHADOW`, `SHADOW_THREADS`, `WITH_512` (`bench/fetch.sh` also downloads the 512),
  `WINDOWS`, `THREADS`, `WORK`, `N` (tokens `./run.sh` generates, default 256) and `TEMP`; also `CLOCK` (1, the
  default: the per-layer cache clock our pairs used, ~1% in every arm), `NUMA`, `OUT`, `FROM_PATCHES` and
  `CUDA_VISIBLE_DEVICES`. `bench/equal_vram.sh` also reads `FROM_BENCH` and `EQ_RESIDENT` (see its header). Don't
  leave other `LLAMA_SHADOW_*` or
  `LLAMA_MOE_CACHE_*` variables exported in your shell: llama.cpp reads them.

## Benchmark your box

`./bench.sh` prints one line with:
- card, PCIe generation, VRAM, RAM, CPU and threads;
- % resident, both decode times, the paired change in decode tokens/s and the paired change end to end (prompt plus
  128 decode steps);
- peak VRAM and the logits check.

For a GPU shadow (`SHADOW=128gpu`, `360` or `512`), `SHADOW=128gpu bench/equal_vram.sh` gives demand loading the
shadow's VRAM as more cache and compares them at equal VRAM (it downloads the shadow if needed). For a whole 24 GB
card, leave room for the shadow: `RESIDENT=35.5 SHADOW=128gpu bench/equal_vram.sh`. `./bench.sh` with a GPU shadow
compares at the same cache size, which is **not** equal VRAM; its line says so.

**Measured on RTX 4090s; tell us yours** with the Benchmark result issue (see "Try it").

## Limits

What works today, and what doesn't:
- **The shadow runs in our benchmark program, `llama-shadow-tf` (`./bench.sh`), and in `llama-completion`
  (`./run.sh`, one prompt).**
- The engine changes (the expert cache, the pump, the hints, the CPU runner) are in llama.cpp's core library, but
  `llama-server` and `llama-cli` don't start the shadow's forecasts yet. **Server support is next.**
  - It forecasts the next token right after sampling, through a hook (`llama_shadow_notify_sampled`) that only those
    two tools call.
  - `llama-server` and `llama-cli` load the shadow but never call the hook, so their hints arrive late and won't
    help. The server also doesn't make the KV-borrow safety call (`llama_shadow_quiesce`) before it edits the cache.
- **Our timed numbers are from the harness, not from `llama-completion`.** Both use the same hook and the same
  settings. `./run.sh` is checked for output identity, not timed.
- **One sequence, at most 1,024 positions.**
  - The shadows were trained on 1,024-token windows and use absolute position embeddings. Past position 1,024 of
    prompt + output, hints stop and decoding continues with demand loading. The output is unaffected.
  - That's why `./run.sh` uses `-c 1024`.
  - Multi-sequence batches turn the hints off the same way.

## Caveats

- **One card type, one seed, batch 1, rented servers.** RTX 4090s in EPYC servers, one training seed per shadow,
  decoding a single sequence. Measured at 640 tokens of context (512 prompt + 128 decode) only; other prompt and reply
  lengths are untested. The shipped build (patch 0039) has been timed on three hosts, with very different gains (book
  decode +4.27% to +22.76%).
- **The baseline is on-demand expert loading, not "llama.cpp".**
  - It is the same patched build with hints off, and the same VRAM: llama.cpp's GPU expert cache (`--moe-cache-mib`)
    holds the same share of the expert weights and loads each miss on demand.
  - **Stock llama.cpp offload is a different baseline that we haven't measured against.** That includes experts
    computed on the CPU with `-ot` / `--override-tensor`, `--cpu-moe` or `--n-cpu-moe`.
  - It is also not a model that fits entirely in VRAM.
- **The shadow uses CPU threads.** On our servers 2–4 threads were spare. On a desktop that is already using every
  core, the runner competes with llama.cpp's own threads; `SHADOW=128gpu` avoids that.
- **The start of each reply gets no hints.** The runner reads the prompt in the background (about 250–290 ms for 511
  tokens on 4 threads), so the first token is not delayed (2–3 ms), but the first ~9–18 tokens run by plain demand
  loading while it catches up. Meanwhile a reply is within ~4 ms of demand loading, either side, and it is ahead for
  good once the hints start: after 13 tokens on the book, 19 with the whole card and 20 on 2 threads (on hs20 at 20%
  the two are within timing noise until then). With
  `LLAMA_SHADOW_PREFILL_ASYNC=0` the first token waits for the shadow instead (223–341 ms on 4 threads), and a reply
  breaks even only after about 110–310 tokens.
- **The runner is memory-bandwidth bound, and its work grows with context.** It reads the target's K/V for every token;
  at 640 tokens that was about 2.1 of its 4.7 ms per token on host 1. Longer contexts and desktops with two memory
  channels are untested.
- **3 pairs per comparison.**
- **Hosts differ a lot.** The same build gained +4.27% to +22.76% decode on the book windows across three hosts. A
  percentage belongs to the host it was measured on; only your own `./bench.sh` line tells you what yours gets.
- **Teacher-forced timing.** The harness runs real decode steps on fixed held-out text: each step is fed the text's
  next token, not the sampled one.
- **Recall is against the reference router,** which the engine matches at 91.4%. See above.
- **These are research patches,** not a llama.cpp feature, and not proposed upstream.

## Prior art

Predicting experts ahead of time is not new:

- **Pre-gated MoE** (Hwang et al., ISCA 2024, [arXiv:2308.12066](https://arxiv.org/abs/2308.12066)) changes the
  model: a gate in each block is fine-tuned to pick the *next* block's experts, and that choice is what runs.
- **ProMoE** ([arXiv:2410.22134](https://arxiv.org/abs/2410.22134)) keeps the original router. It trains small
  per-layer MLPs that read a layer's hidden state and predict a later layer's experts. It caches proactively, on
  consumer GPUs including an RTX 4090.
- **MoE-Infinity** ([arXiv:2401.14361](https://arxiv.org/abs/2401.14361)) has no learned predictor. It matches the
  request's expert-activation trace against stored historical traces to guide prefetching and caching.
- **Fiddler** (Kamahori et al., ICLR 2025, [arXiv:2402.07033](https://arxiv.org/abs/2402.07033)) does not prefetch
  at all. It keeps popular experts on the GPU and, for a miss, may compute that expert on the CPU instead of
  copying it.
- **ExpertFlow** (He et al., [arXiv:2410.17954](https://arxiv.org/abs/2410.17954)) is the closest to ours. It trains
  a separate small routing-path predictor that reads the model's input and predicts every layer's experts in one
  pass, and corrects mispredictions with the real gate. A different 2025 system shares the name
  ([arXiv:2510.26730](https://arxiv.org/abs/2510.26730)).
- **llama.cpp** itself offers `--cpu-moe` / `--n-cpu-moe` and `--override-tensor` to keep expert weights in system
  RAM, and `--moe-cache-mib` for a GPU cache of those experts that loads misses on demand. That cache is our
  baseline.

**What is different here:**
- The shadow is a depth-matched transformer that forecasts the whole 36-layer path before the target starts the
  token.
- It borrows the target's own KV cache for earlier tokens.
- It runs on spare CPU threads, so it costs the GPU no memory.
- It is measured live inside llama.cpp on gpt-oss-120b at equal VRAM, with the target's router left authoritative and
  the logits checked bit-identical.

## FAQ

**Does the 1,024-token limit matter for a reasoning model like gpt-oss?**
- Yes. The shadows have absolute position embeddings for 1,024 positions.
- Past that, prompt plus output, the hints stop and decoding continues as plain demand loading. A long reasoning
  trace will spend most of its tokens without the shadow.
- Long contexts are next.

**Is it worth the shadow's VRAM?** On the CPU runner the shadow has no VRAM to be worth: 2 MiB. On the GPU, only a
small shadow pays, best quantized (T-128 Q4_0: +7.58% decode; T-128 F16: +5.56% decode, +2.28% end to end, one pair);
drop 1's 2.5–5 GB F16 shadows did not.

**Will it help on my desktop?** We don't know yet, which is why we want your numbers.
- All our hosts were EPYC servers with hundreds of GB of RAM, many memory channels and spare cores.
- A consumer desktop moves experts from RAM at a different speed and has fewer spare threads. Both are untested.

**Why the 360 and 512 shadows, then?** They predict better, and they're there to experiment with. A faster CPU
runner, or a different placement, might make them pay.

## License and attribution

- **Code:** MIT. That covers the scripts, the benchmark, the llama.cpp patches and the page in `docs/`. See
  [LICENSE](LICENSE).
- **Weights:** Apache 2.0, on [Carbon04/Shadow-MoE](https://huggingface.co/Carbon04/Shadow-MoE). That covers the
  shadow GGUFs and the calibration file only. The window files have their own terms (below).
- **gpt-oss-120b** is used under its own Apache 2.0 license and OpenAI's
  [gpt-oss usage policy](https://huggingface.co/openai/gpt-oss-120b/blob/main/USAGE_POLICY). Running it through this
  tool doesn't change those terms.
- **llama.cpp** is MIT.
- **Benchmark windows** (`hs20-*-windows.i32`), not Apache 2.0: token IDs from FineWeb-Edu
  ([HuggingFaceFW/fineweb-edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu)), released under ODC-By 1.0.
  Their use is also subject to Common Crawl's terms of use.
- **Bundled book text** (`bench/text/pride-and-prejudice.txt`): Jane Austen, *Pride and Prejudice* (1813), public
  domain.

## Files

- `README.md`: this page.
- `docs/`: the curve (`curve.svg`) and its generator (`make_curve.py`), plus an optional one-page summary
  (`index.html`).
- `data/results.json`: every number above, with its meaning. [SOURCES.md](SOURCES.md) maps each one to the readout
  it comes from.
- `patches/`: the llama.cpp patch set and its `series` order.
- `bench.sh`: the benchmark; `run.sh`: one generation with the shadow on.
- `bench/`: `common.sh`, `build.sh`, `fetch.sh`, `shadow_bench.sh`, `equal_vram.sh`, `repro_e2.sh` (drop 1).
- `.github/ISSUE_TEMPLATE/benchmark-result.yml`: the form for sharing `./bench.sh` results.
- `bench/text/`: the bundled public-domain benchmark text.
- `LICENSE`: MIT, for the code.
