#!/usr/bin/env bash
# Benchmark your box: demand loading vs the shadow (T-128 on the CPU runner: no VRAM of its own, so equal VRAM), paired,
# 3 pairs, and one pasteable line at the end. Builds and downloads on first use. Same settings as our measured runs.
# About 20 minutes after the downloads.
#   ./bench.sh
#   RESIDENT=35.9 ./bench.sh          # % of expert bytes kept on the GPU (default 20; 35.9 fills a 24 GB 4090)
#   SHADOW=f128 ./bench.sh            # the control: the token-only 128 on the CPU runner (no KV borrow)
#   SHADOW=128gpu ./bench.sh          # T-128 Q4_0 on the GPU (compare at equal VRAM with bench/equal_vram.sh)
# Measured on one 4090; tell us yours.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/bench/common.sh"
[ "${SHADOW:-128}" != off ] || die "SHADOW=off has nothing to compare: ./bench.sh pairs demand loading with a shadow"
shadow_spec "${SHADOW:-128}"   # an unknown SHADOW stops here, before any build or download
need_python
need_engine
"$here/bench/fetch.sh" bench
exec "$here/bench/shadow_bench.sh"
