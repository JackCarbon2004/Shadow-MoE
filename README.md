# Shadow-MoE: expert prefetching for gpt-oss-120b in llama.cpp, driven by a small shadow model

**Mild, preliminary speedups: about 7–9.5% more decode tokens/s across our runs, on a modified llama.cpp, on one
RTX 4090 at a time.**

- **What it is.** gpt-oss-120b doesn't fit on a 24 GB card, so most of its experts stay in system RAM and cross PCIe
  when the router picks them. A small **shadow** model mirrors the target's structure: the same 36 layers, about
  1–2% of the parameters. It predicts the target's expert selections in advance, so llama.cpp can copy those experts
  to the GPU before they're needed.
- **What it isn't.** There is no speculative decoding. There is no quantization beyond gpt-oss-120b's own released
  MXFP4 weights; the shadows are F16.
- **Outputs are unchanged:** logits are identical to demand loading in every timed run. The target's own router
  always decides which experts run; the shadow only decides what to copy early.
- **The baseline** is on-demand expert loading with 20% of the expert weights in VRAM. This is **not** "faster than
  llama.cpp". Stock llama.cpp offload, such as computing experts on the CPU with `-ot` or `--n-cpu-moe`, is a
  different baseline that we haven't measured against.
- **Scope:**
  - one RTX 4090, batch 1;
  - contexts of at most 1,024 tokens (measured: prompt 512 + 128 new);
  - timed in our patched llama.cpp's benchmark program;
  - `./run.sh` also works today for a single prompt (no chat loop) with the shadow on;
  - **server support is next**;
  - preliminary.

**Next:** results on Inkling 2 Mini, an open-weights MoE, are coming soon.

## Try it, and tell us how it runs

On Linux with a 24 GB NVIDIA GPU, at least 80 GB of RAM, the CUDA toolkit, a C++17 toolchain (`build-essential`),
git, cmake, python3 and python3-pip:

```bash
pip install numpy pyyaml huggingface_hub    # in a virtualenv if your distro's Python refuses
git clone https://github.com/JackCarbon2004/Shadow-MoE && cd Shadow-MoE
./bench.sh      # demand loading vs the shadow on your box, paired; prints one line to paste
```

- **The first run does the setup:**
  - builds our llama.cpp fork (upstream `2392423` + 16 patches) with CUDA, about 10 minutes;
  - downloads gpt-oss-120b's MXFP4 GGUF (63.4 GB) from ggml-org;
  - downloads the shadow (2.6 GB) from [Carbon04/Shadow-MoE](https://huggingface.co/Carbon04/Shadow-MoE), then
    checks its sha256.
- **Defaults:** the KV-borrow shadow (width 360) and 20% of expert weights on the GPU.
- **Benchmark text:** by default, 16 windows of 1,024 tokens from the start of Jane Austen, *Pride and Prejudice*
  (1813), public domain, bundled in `bench/text/` and tokenized on your box with gpt-oss-120b's own vocabulary.
  - Our results below were measured on 16 held-out windows of other text, so expect a different figure.
  - `WINDOWS=hs20 ./bench.sh` runs on our windows instead.
- **Share your result:** open a
  [Benchmark result issue](https://github.com/JackCarbon2004/Shadow-MoE/issues/new?template=benchmark-result.yml)
  with your card, PCIe generation, system RAM, and the line `./bench.sh` printed.
  - We have measured on RTX 4090s only; other cards, PCIe gen 3 and 5, and other cache sizes (`RESIDENT=10 ./bench.sh`,
    `RESIDENT=30 ./bench.sh`) are the most useful.
- **Generate:** `./run.sh "prompt"` generates one completion with the shadow on, in `llama-completion`.
  - It handles a single prompt, not a chat, with at most 1,024 tokens of prompt plus output.
  - It is verified on a fresh-clone 4090: the shadow starts, and the text is byte-identical with it off and on.
  - It isn't timed for our numbers; `./bench.sh` is.
  - It ends with one line on stderr, for example
    `Shadow-MoE: shadow on (kv-borrow-360.f16.gguf), pump on; decode 20.13 ms/token; full log: work/run_<time>.log`
    or `Shadow-MoE: shadow off (demand loading); decode … ms/token; full log: …`.
  - `SHADOW=off TEMP=0` gives the demand-loading run to compare, and the text should be identical.

## Results

Decode tokens/s relative to demand loading, on the same box at 20% of expert weights in VRAM:
- Each figure is demand's ms/token over the shadow's ms/token, minus 1, per pair, averaged over 3 pairs.
  The means are computed from the unrounded pair values.
- The raw measure is decode time per token, from teacher-forced decoding of 16 held-out text windows (prompt 512 +
  128 new tokens each).

| Model | Recall@4, HS20-gate | Decode tokens/s vs demand (per pair) | Card | % resident | Host | Repro |
|---|---:|---|---|---:|---|---|
| Token-only shadow, width 360 (1.29B params) | 61.68 | **+8.08%** (+8.26, +7.99, +8.01); 19.968 against 21.583 ms/token | RTX 4090 24 GB, PCIe gen 4 | 20% | A (E2) | `bench/build.sh && bench/fetch.sh repro && bench/repro_e2.sh` |
| KV-borrow shadow, width 360 (1,304.2M params, 1.117% of the target) | 68.78 | **+9.53%** (+9.72, +9.40, +9.47); 19.705 against 21.583 ms/token | RTX 4090 24 GB, PCIe gen 4 | 20% | A (E2) | `WINDOWS=hs20 ./bench.sh` |
| KV-borrow shadow, width 512 (2,583.3M params, 2.212% of the target) | 70.99 | **+9.12%** (+8.98, +9.43, +8.94); 22.006 against 24.013 ms/token | RTX 4090 24 GB, PCIe gen 4 | 20% | **B (E3)** | `SHADOW=512 WITH_512=1 WINDOWS=hs20 ./bench.sh` |

**Fresh-clone check** (2026-12-07):
- **Setup:** this README followed verbatim on a third rented RTX 4090 (host C: AMD EPYC 7702, 54 threads of CPU
  quota, 504 GiB RAM), same settings, 3 pairs each, logits identical to demand loading.
- **Results for the KV-borrow 360:**
  - **+7.00%** on our held-out FineWeb-Edu windows (`WINDOWS=hs20`, the windows behind E2's +9.53%): 22.472 against
    24.048 ms/token, pairs +7.06, +4.72, +9.23;
  - **+8.30%** on the bundled book windows (the default): 20.125 against 21.794 ms/token, pairs +9.92, +6.59, +8.39.
  - Host C's pairs spread much more than A's or B's (under 0.5 point there).
  - The book figure was measured with the book file as it was before the attribution header was removed from
    it; the windows have since shifted by a few tokens.
- **The honest range:** about **7–9.5%** for the KV-borrow 360 across three hosts, 8.5–9.5% on the two hosts above.
  Host-to-host spread is as large as the differences between the models.

- **What prediction could be worth here:** a perfect predictor, which replays the engine's own routes, gets
  **+25.2%** on host A and **+21.9%** on host B (1 run each, against demand repeat 1, not the 3-pair mean).
- **The KV-borrow shadow's edge over the token-only shadow is AMBIGUOUS.**
  - It was 1.3% faster (+1.35, +1.31, +1.35 per pair), under the 2% bar we set before the run.
  - It predicts better (+7.10 recall points, 68.78 against 61.68), but that bought little speed.
- **Width 512 against width 360 is AMBIGUOUS too.**
  - The 512 row comes from a different and slower host.
  - There, the width-360 KV-borrow shadow got +8.46% (+8.33, +8.73, +8.33), and the 512 was 0.60% faster in 3 of 3
    pairs, under a 1% bar.
  - The same width-360 shadow moved about 1 point between the two hosts, which is more than the width gap. Don't
    compare rows across hosts.
- **The transport matters as much as the predictor.**
  - All the numbers above use a demand-first prefetch "pump": hints for the whole token, at most 3 copies in
    flight, demand misses first.
  - On a simpler transport (look ahead 3 layers, 1 copy in flight), the same KV-borrow hints gave only about +1.3%
    decode tokens/s (host A, hs20 windows, 3 pairs).
- **Hosts:**
  - A: AMD EPYC 7452, 10 threads of CPU quota.
  - B: AMD EPYC 7282, 13 threads.
  - C: AMD EPYC 7702, 54 threads of CPU quota (the fresh-clone check only).
  - All three: an RTX 4090 on PCIe gen 4 x16, driver 595.112.07, on large EPYC servers (440–504 GiB of RAM).
- **Recall** is on HS20-gate: 16 held-out windows, positions 511–638, all 36 layers. It is recall@4 of the live hints
  against the Hugging Face reference router's top-4.

![Recall to speed, two hosts](docs/curve.svg)

In the curve, dots are measurements and dashed lines are interpolations within one host. No line crosses hosts.

## What's in the release

- **Weights:** [Carbon04/Shadow-MoE](https://huggingface.co/Carbon04/Shadow-MoE), GGUF F16 files for the patched
  llama.cpp:

  | File | Bytes | sha256 |
  |---|---:|---|
  | `kv-borrow-360.f16.gguf` | 2,608,507,808 | `c64c751daf31713d95b68f7d3ac752243044207e883b681889381d67f87b0b7a` |
  | `kv-borrow-512.f16.gguf` | 5,166,689,824 | `1426f676485faae10b40638a70ffc68f5af33c55bd3d4055b2796f30835467ea` |
  | `token-only-360.f16.gguf` | 2,581,721,568 | `71a9d3c7ad3f75574e42c355824334ab3e9a3fd7b8922a86a8e59d6975bbb3e3` |
  | `token-only-360.calib.gguf` (its calibration file) | 100,896 | `73ab79e35c005e2585752a268dfb9302236a41e634a1775fa38b4ccca8e6b0a5` |
  | `hs20-pairs-windows.i32` (benchmark windows) | 65,536 | `4744782a9db5a78bcbce001fbce6b3df89fe4109753f780d5910d39bf40fcfbe` |
  | `hs20-gate-windows.i32` (recall-set windows) | 65,536 | `fa3ab3e33b023737189a8b7481221641042ba4242fe9175f25595d640b65163d` |

  - The repo's [`SHA256SUMS`](https://huggingface.co/Carbon04/Shadow-MoE/blob/main/SHA256SUMS) lists the same hashes,
    and `bench/fetch.sh` checks them.
  - **No gpt-oss-120b weights are in these files.** The shadows were trained from random initialization on
    gpt-oss-120b's routing decisions. The KV-borrow layers read the target's KV cache at run time but store none of it.
  - The PyTorch training checkpoints are not released.
- **Engine:** our llama.cpp fork, plus the same changes as [patches](patches/) (see Reproduce).
- **Scripts:** `./bench.sh`, `./run.sh` (one prompt), and `bench/` for building, downloading and the full repro.

## Is the output unchanged?

Yes, by construction, and we check it:

- **Logits match.** Every timed run in E2 and E3 produced per-step logits hashes identical to demand loading's, in
  every window. The benchmark scripts repeat this check.
- **The routes match the reference.** The engine's routes, which are exactly what runs, agree with the Hugging Face
  reference implementation's routes at **91.4%** of expert picks on HS20-gate (73,728 lookups; 73.0% exact top-4
  sets; 85.6% at layers 28–35).
  The shadows' recall above is scored against the reference routes, so their recall of what the engine actually
  routes is somewhat lower in the deep layers.

## Reproduce

Requirements, from the measured runs:
- **A 24 GB NVIDIA GPU.** Both hosts had an RTX 4090. At 20% resident, peak VRAM was 17,178 MiB with the width-360
  KV-borrow shadow and 19,584 MiB with the width-512.
- **At least 80 GB of system RAM.** That was the floor we rented at; the hosts we got reported 440–503 GB. Smaller
  boxes are untested.
- **Linux and CUDA are the only tested path.** You also need git, cmake, a C++17 compiler, and python3 with numpy,
  pyyaml (both for llama.cpp's gguf-py) and huggingface_hub.
- **About 80 GB of free disk:** the 63.4 GB target, a 2.6 GB shadow (5.2 GB for the 512) and about 3 GB of build.


What the scripts download and set: everything comes from public artifacts.
- **Engine:** [our llama.cpp fork](https://github.com/JackCarbon2004/llama.cpp/tree/shadow-moe-drop1) at tag
  `shadow-moe-drop1`.
  - That is upstream [`2392423`](https://github.com/ggml-org/llama.cpp/commit/239242322dc24e8c15a458b1beae5064e3358cf8)
    plus the 16 patches in [patches/](patches/), applied in [series](patches/series) order. The fork's
    `UPSTREAM.md` lists them.
  - `FROM_PATCHES=1 bench/build.sh` builds the same tree from upstream and the patch files instead.
  - By hand: `cmake -B build -DGGML_CUDA=ON && cmake --build build -j --target llama-completion llama-shadow-tf
    llama-tokenize`.
- **Target:** `gpt-oss-120b-MXFP4.gguf` from [ggml-org/gpt-oss-120b-GGUF](https://huggingface.co/ggml-org/gpt-oss-120b-GGUF),
  with 58,244 MiB of expert tensors. The scripts warn if yours differs.
- **Shadows, calibration file, windows:** from our weights repo [Carbon04/Shadow-MoE](https://huggingface.co/Carbon04/Shadow-MoE), sha256-checked.
- **`./run.sh`** runs `llama-completion` with:
  - flags: `-c 1024 -b 512 -ub 512 -ngl 99 --cpu-moe --moe-cache-mib <RESIDENT% of the expert bytes>
    --moe-cache-cpu-share 0 --load-mode none --no-context-shift -no-cnv -n 256`;
  - env: `LLAMA_SHADOW_GGUF=kv-borrow-360.f16.gguf LLAMA_SHADOW_CHUNKS=6 LLAMA_MOE_CACHE_PUMP=1
    LLAMA_MOE_CACHE_LEAD=36 LLAMA_MOE_CACHE_PREFETCH_INFLIGHT=3`.
  - `SHADOW=off` drops the env and keeps the flags: that is demand loading.
- **`./bench.sh`** runs `llama-shadow-tf` (the teacher-forced harness) with the same flags and env as the measured runs:
  - `--windows <the 16 benchmark windows> --rows 0-15 --tf-prompt 512 --tf-new 128`;
  - `LLAMA_MOE_CACHE_CLOCK=2` (the per-layer clock, on in our pairs);
  - NUMA pinning where the host allows it, 3 pairs.
- **Nothing else from your environment is read,** except the optional knobs `RESIDENT`, `PAIRS`, `SHADOW`,
  `WITH_512`, `WINDOWS`, `THREADS`, `WORK`, `N` and `TEMP`.

Reproduce host A's rows (demand, token-only, KV-borrow 360 and the perfect predictor; about 10 runs):

```bash
bench/build.sh && bench/fetch.sh repro && bench/repro_e2.sh
```

## Benchmark your box

`./bench.sh` prints one line with:
- card, PCIe generation, VRAM, RAM and CPU;
- % resident, both decode times and the paired change in decode tokens/s;
- peak VRAM and the logits check.

**Measured on RTX 4090s; tell us yours** with the Benchmark result issue (see "Try it").

## Limits

What works today, and what doesn't:
- **The shadow runs in our benchmark program, `llama-shadow-tf` (`./bench.sh`), and in `llama-completion`
  (`./run.sh`, one prompt).**
- The engine changes (the expert cache, the pump, the hints) are in llama.cpp's core library, but `llama-server` and
  `llama-cli` don't start the shadow's forecasts yet. **Server support is next.**
  - It forecasts the next token right after sampling, through a hook (`llama_shadow_notify_sampled`) that only those
    two tools call.
  - `llama-server` and `llama-cli` load the shadow but never call the hook, so their hints arrive late and won't
    help. The server also doesn't make the KV-borrow safety call (`llama_shadow_quiesce`) before it edits the cache.
  - Adding it is a small engine change; it is not in drop 1.
- **Our timed numbers are from the harness, not from `llama-completion`.** Both use the same hook and the same
  settings. `./run.sh` is checked for output identity, not timed.
- **One sequence, at most 1,024 positions.**
  - The shadows were trained on 1,024-token windows and use absolute position embeddings. Past position 1,024 of
    prompt + output, hints stop and decoding continues with demand loading. The output is unaffected.
  - That's why `./run.sh` uses `-c 1024`.
  - Multi-sequence batches turn the hints off the same way.

## Caveats

- **One card, one seed, batch 1.** One RTX 4090, one training seed per shadow, decoding a single sequence.
  Measured at 640 tokens of context (512 prompt + 128 decode); the shadow supports up to 1,024 positions.
- **The baseline is on-demand expert loading, not "llama.cpp".**
  - It is the same patched build with hints off. llama.cpp's own GPU expert cache (`--moe-cache-mib`) holds 20% of
    the expert weights and loads each miss on demand.
  - **Stock llama.cpp offload is a different baseline that we haven't measured against.** That includes experts
    computed on the CPU with `-ot` / `--override-tensor`, `--cpu-moe` or `--n-cpu-moe`.
  - It is also not a model that fits entirely in VRAM.
  - We have not timed the demand arm against an unpatched build.
- **No quantization beyond gpt-oss-120b's own released MXFP4 weights, and no speculative decoding.** The shadows run
  in F16.
- **Not an equal-VRAM comparison yet.**
  - The KV-borrow 360 keeps 2.6 GB of F16 weights on the GPU (2,488 MiB). Demand loading could spend that on about
    4% more cached experts (20% of the experts is 11,648 MiB).
  - Every speedup above compares both at 20% of the experts.
  - The pair with demand given the shadow's VRAM is being measured (`bench/equal_vram.sh`). Until then, the gain at
    equal VRAM is unknown and will be smaller.
- **3 pairs per comparison.** The perfect-predictor arm is a single run.
- **Three hosts, not comparable.** Raw percentages from different hosts should not be compared with each other; the
  same shadow moved 1–2.5 points between them.
- **The shadow's own cost is small but not measured where the gain is.**
  - Running the KV-borrow 360 shadow with its hints dropped added 1.11% to decode time per token (host A, hs20
    windows, 2 pairs, on the simpler transport).
  - Through the pump it is unmeasured.
- **Teacher-forced timing.** The harness runs real decode steps on fixed held-out text: each step is fed the text's
  next token, not the sampled one.
- **Prefill is untimed.** The KV-borrow shadow's prefill job is not counted in these numbers.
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
- The shadow is a depth-matched transformer that forecasts the whole 36-layer path from the token stream before the
  target starts the token.
- One variant borrows the target's own KV cache for earlier tokens.
- It is measured live inside llama.cpp on gpt-oss-120b, with the target's router left authoritative and the logits
  checked bit-identical.

## FAQ

**Does the 1,024-token limit matter for a reasoning model like gpt-oss?**
- Yes. The shadows have absolute position embeddings for 1,024 positions.
- Past that, prompt plus output, the hints stop and decoding continues as plain demand loading. A long reasoning
  trace will spend most of its tokens without the shadow.
- Long contexts are next.

**Why F16 shadows?** That is what we measured. Quantized shadows (Q8_0 and below) would save VRAM and some shadow
time, but they aren't measured yet.

**Will it help on my desktop?** We don't know yet, which is why we want your numbers.
- All three hosts were large EPYC servers with hundreds of GiB of RAM and many memory channels.
- A consumer dual-channel desktop moves experts from RAM at a different speed, and that is untested.

**Is it worth the shadow's VRAM?** That is not measured yet; see "Not an equal-VRAM comparison yet" in the caveats.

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
- `bench/`: `common.sh`, `build.sh`, `fetch.sh`, `repro_e2.sh`, `shadow_bench.sh`, `equal_vram.sh`.
- `.github/ISSUE_TEMPLATE/benchmark-result.yml`: the form for sharing `./bench.sh` results.
- `bench/text/`: the bundled public-domain benchmark text.
- `LICENSE`: MIT, for the code.
