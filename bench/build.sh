#!/usr/bin/env bash
# Build the patched llama.cpp with CUDA: llama-completion (to run the model with the shadow), llama-shadow-tf (the
# benchmark harness), llama-tokenize (for the benchmark text) and llama-shadow-cache-test.
#   bench/build.sh            clone the Shadow-MoE llama.cpp fork at its drop-2 tag (upstream 2392423 + the 23 patches)
#   FROM_PATCHES=1 bench/build.sh   or: upstream llama.cpp at 2392423, then git apply patches/series (same tree)
# Needs: git, cmake, a CUDA toolkit (nvcc), a C++17 compiler, python3 with numpy (for gguf-py).
source "$(dirname "$0")/common.sh"

FORK_URL=${FORK_URL:-https://github.com/JackCarbon2004/llama.cpp.git}   # the Shadow-MoE fork of llama.cpp
FORK_REF=${FORK_REF:-shadow-moe-drop2}

mkdir -p "$WORK"
if [ ! -f "$LC/CMakeLists.txt" ]; then   # fetch into a temp dir: an interrupted fetch leaves no half-made tree
  rm -rf "$LC" "$LC.tmp"
  git init -q "$LC.tmp"
  if [ "${FROM_PATCHES:-0}" = 1 ]; then
    log "fetching upstream llama.cpp $LLAMA_SHA and applying patches/series"
    git -C "$LC.tmp" remote add origin https://github.com/ggml-org/llama.cpp.git
    git -C "$LC.tmp" fetch -q --depth 1 origin "$LLAMA_SHA"
    git -C "$LC.tmp" checkout -q FETCH_HEAD
    while read -r p; do
      [ -n "$p" ] || continue
      git -C "$LC.tmp" apply "$ROOT/patches/$p" || die "patch $p did not apply"
    done < "$ROOT/patches/series"
  else
    log "fetching the shadow-moe fork at $FORK_REF"
    git -C "$LC.tmp" remote add origin "$FORK_URL"
    git -C "$LC.tmp" fetch -q --depth 1 origin "refs/tags/$FORK_REF:refs/tags/$FORK_REF"
    git -C "$LC.tmp" checkout -q "$FORK_REF"
  fi
  mv "$LC.tmp" "$LC"
else
  log "$LC exists: building it as is (delete it to start over)"
fi

ARCH=$(smi --query-gpu=compute_cap --format=csv,noheader | head -1 | tr -d '.')
CUDA_ARGS=()   # nvcc is often installed but not on PATH (/usr/local/cuda/bin)
if ! command -v nvcc > /dev/null && [ -x /usr/local/cuda/bin/nvcc ]; then
  CUDA_ARGS=(-DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc)
fi
log "configuring and building llama.cpp (sm_${ARCH}, $THREADS jobs, about 10 minutes, no output until done; logs: $WORK/cmake.log, $WORK/build.log)"
cmake -S "$LC" -B "$LC/build" -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES="$ARCH" ${CUDA_ARGS[@]+"${CUDA_ARGS[@]}"} -DLLAMA_CURL=OFF \
    -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF -DCMAKE_BUILD_TYPE=Release > "$WORK/cmake.log" 2>&1 \
  || die "cmake failed (see $WORK/cmake.log)"
cmake --build "$LC/build" -j "$THREADS" --target llama-completion llama-shadow-tf llama-shadow-cache-test llama-tokenize \
    > "$WORK/build.log" 2>&1 || die "build failed (see $WORK/build.log)"
"$BIN/llama-shadow-cache-test" > "$WORK/cache_test.log" 2>&1 || die "cache unit tests failed (see $WORK/cache_test.log)"
log "built in $BIN (cache unit tests: $(tail -1 "$WORK/cache_test.log"))"
