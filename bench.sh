#!/usr/bin/env bash
# Benchmark your box: demand loading vs the KV-borrow shadow, paired, 3 pairs, and one pasteable line at the end.
# Builds and downloads on first use. Same settings as our measured runs. About 20 minutes after the downloads.
#   ./bench.sh
#   RESIDENT=30 ./bench.sh            # % of expert bytes kept on the GPU (default 20)
#   SHADOW=512 WITH_512=1 ./bench.sh  # the width-512 KV-borrow shadow
# Measured on one 4090; tell us yours.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/bench/common.sh"
{ [ -x "$BIN/llama-shadow-tf" ] && [ -x "$BIN/llama-tokenize" ]; } || "$here/bench/build.sh"
"$here/bench/fetch.sh" bench
exec "$here/bench/shadow_bench.sh"
