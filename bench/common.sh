#!/usr/bin/env bash
# Shared settings and helpers for bench.sh, run.sh and bench/*.sh. Source it; do not run it.
#
# Everything here mirrors the settings of the measured runs (drop 2: the CPU-runner pods; drop 1: E2, E3): llama.cpp at
# LLAMA_SHA plus patches/series, gpt-oss-120b MXFP4, 20% of expert bytes resident, teacher-forced decode of 16 windows
# (prompt 512 + 128 tokens), the demand-first pump (lead 36, cap 3), the per-layer clock on, NUMA pinning where the host
# allows it. The default shadow is T-128 on the CPU runner (shadow_spec below).

set -euo pipefail

ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
WORK=${WORK:-$ROOT/work}                       # needs ~80 GB free: target 63.4 GB, shadow 0.4 GB (drop 1's: 2.6-7.8 GB), build ~3 GB
LLAMA_SHA=239242322dc24e8c15a458b1beae5064e3358cf8
LC=$WORK/llama.cpp
BIN=$LC/build/bin
HF_REPO=${HF_REPO:-Carbon04/Shadow-MoE}           # the weights repo on Hugging Face
TARGET_REPO=ggml-org/gpt-oss-120b-GGUF
MODELS=$WORK/models
TARGET_DIR=$MODELS/gpt-oss-120b
RESIDENT=${RESIDENT:-20}                       # % of expert bytes in the GPU expert cache
PAIRS=${PAIRS:-3}
CLOCK=${CLOCK:-1}                              # 1: per-layer clock on, as in the measured pairs (costs ~1% in every arm)
NUMA=${NUMA:-1}

# shadow files, as named in the weights repo Carbon04/Shadow-MoE (sha256 in bench/fetch.sh and README.md)
TOK360=$MODELS/token-only-360.f16.gguf
TOK360_CALIB=$MODELS/token-only-360.calib.gguf
KVB360=$MODELS/kv-borrow-360.f16.gguf
KVB512=$MODELS/kv-borrow-512.f16.gguf
KVB128=$MODELS/kv-borrow-128.f16.gguf
KVB128_Q4=$MODELS/kv-borrow-128.q4_0.gguf
TOK128=$MODELS/token-only-128.f16.gguf
SHADOW_THREADS_GIVEN=${SHADOW_THREADS:-}
SHADOW_THREADS=${SHADOW_THREADS:-4}            # host threads of the CPU runner (with 0039, 2 threads: +8.40% decode against +9.27% on 4, host 4)
# Benchmark text: 16 windows of 1,024 tokens, int32 little-endian.
#   WINDOWS=book (default): cut from bench/text/pride-and-prejudice.txt (public domain, bundled), tokenized here with
#                the target's own vocabulary by llama-tokenize (make_book_windows, below).
#   WINDOWS=hs20: the 16 held-out windows our timed pairs ran on (hs20-pairs-windows.i32 from the weights repo); use it
#                to compare with our numbers.
WINDOWS=${WINDOWS:-book}
case "$WINDOWS" in
  book) WIN=$MODELS/pp-windows.i32 ;;
  hs20) WIN=$MODELS/hs20-pairs-windows.i32 ;;
  *) echo "WINDOWS must be book or hs20" >&2; exit 1 ;;
esac

# the GPU llama.cpp will use: the first CUDA_VISIBLE_DEVICES entry (index or UUID), else 0; every nvidia-smi query asks it
GPU_IDX=${CUDA_VISIBLE_DEVICES:-0}; GPU_IDX=${GPU_IDX%%,*}; [ -n "$GPU_IDX" ] || GPU_IDX=0
smi() { nvidia-smi -i "$GPU_IDX" "$@"; }

PUMP_ENV="LLAMA_MOE_CACHE_PUMP=1 LLAMA_MOE_CACHE_LEAD=36 LLAMA_MOE_CACHE_PREFETCH_INFLIGHT=3"
# GPU shadows release their hints in 6 chunks (drop 1's setting); the CPU runner releases every layer (36, below)
GPU_PUMP_ENV="$PUMP_ENV LLAMA_SHADOW_CHUNKS=6"
# The CPU runner (patches 0035-0039; 0039 reads the prompt in the background): the shadow on SHADOW_THREADS host threads, 2 MiB of VRAM, every layer's forecast
# released as it is computed (36 chunks), the released hints issued before a decode's
# first lookup, and a score gate of 0.10 (0.20 was too tight: -2.5 points on our host).
CPU_ENV="LLAMA_SHADOW_CPU=1 LLAMA_SHADOW_CHUNKS=36 LLAMA_SHADOW_THREADS=$SHADOW_THREADS LLAMA_SHADOW_PREPUMP=1 LLAMA_SHADOW_GATE=0.10"
# the token-only 128 as measured: 3 threads (unless SHADOW_THREADS is given) and a gate of 0.12
CPU_ENV_F128="LLAMA_SHADOW_CPU=1 LLAMA_SHADOW_CHUNKS=36 LLAMA_SHADOW_THREADS=${SHADOW_THREADS_GIVEN:-3} LLAMA_SHADOW_PREPUMP=1 LLAMA_SHADOW_GATE=0.12"

# shadow_spec NAME -> sets SG (the file), SFILE (its name in the weights repo), SENV (its env), SKIND, SLABEL
#   128     T-128 on the CPU runner (the default): the shadow uses no VRAM, the expert cache keeps all of it
#   f128    the token-only 128 on the CPU runner: the same size without the KV borrow (the control for T-128)
#   128gpu  T-128 Q4_0 on the GPU with the gate (148 MB file, 206 MiB of VRAM): for a box without spare CPU threads
#   360     KV-borrow 360 on the GPU (drop 1; loses at equal VRAM in F16: experimental)
#   512     KV-borrow 512 on the GPU (drop 1; experimental)
#   off     no shadow (demand loading)
shadow_spec() {
  case "$1" in
    128)    SG=$KVB128;    SFILE=kv-borrow-128.f16.gguf;  SENV="$PUMP_ENV $CPU_ENV";               SKIND=cpu; SLABEL="T-128 CPU runner" ;;
    f128)   SG=$TOK128;    SFILE=token-only-128.f16.gguf; SENV="$PUMP_ENV $CPU_ENV_F128";          SKIND=cputok; SLABEL="token-only 128 CPU runner" ;;
    128gpu) SG=$KVB128_Q4; SFILE=kv-borrow-128.q4_0.gguf; SENV="$GPU_PUMP_ENV LLAMA_SHADOW_GATE=0.10"; SKIND=kvb; SLABEL="T-128 Q4_0 GPU" ;;
    360)    SG=$KVB360;    SFILE=kv-borrow-360.f16.gguf;  SENV="$GPU_PUMP_ENV";                    SKIND=kvb; SLABEL="KV-borrow 360" ;;
    512)    SG=$KVB512;    SFILE=kv-borrow-512.f16.gguf;  SENV="$GPU_PUMP_ENV";                    SKIND=kvb; SLABEL="KV-borrow 512" ;;
    off)    SG=;           SFILE=;                        SENV=;                                   SKIND=;    SLABEL="off" ;;
    *) die "SHADOW must be 128 (default), f128, 128gpu, 360, 512 or off" ;;
  esac
}

log() { echo "$(date '+%H:%M:%S') $*" >&2; }
die() { log "ERROR: $*"; exit 1; }
# Preflight, before any build or download: the Python packages fetch.sh and gguf-py need, then the engine.
need_python() {
  python3 -c "import huggingface_hub, numpy, yaml" 2> /dev/null \
    || die "python3 ($(command -v python3 || echo none)) lacks numpy, pyyaml or huggingface_hub. README, Try it: python3 -m venv ~/shadow-moe-venv && . ~/shadow-moe-venv/bin/activate && pip install numpy pyyaml huggingface_hub"
}
need_engine() {   # builds the engine if any tool is missing (about 10 minutes; needs nvcc)
  local t
  for t in llama-completion llama-shadow-tf llama-tokenize; do [ -x "$BIN/$t" ] || { "$ROOT/bench/build.sh"; return; }; done
}

threads() {   # the CPU quota if the container has one (cloud pods often grant far fewer CPUs than nproc shows)
  local q n
  q=$(cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo max)
  n=$(nproc)
  awk -v q="$q" -v n="$n" 'BEGIN { split(q, a, " "); t = (a[1] == "max" || a[1] == "") ? n : int(a[1] / a[2]);
                                   if (t > n || t < 1) t = n; print t }'
}
THREADS=${THREADS:-$(threads)}

target_gguf() {   # the target file, or nothing (no ls | head: under pipefail a missing file would abort silently)
  local f
  for f in "$TARGET_DIR"/gpt-oss-120b-MXFP4*.gguf; do
    [ -e "$f" ] && { printf '%s\n' "$f"; return 0; }
  done
  return 0
}

cache_mib() {   # target, [percent]: the target's expert MiB and that % of it (RESIDENT by default; may be fractional)
  PYTHONPATH="$LC/gguf-py" python3 - "$1" "${2:-$RESIDENT}" <<'PY'
import sys, gguf
total = sum(int(t.n_bytes) for t in gguf.GGUFReader(sys.argv[1]).tensors if "_exps" in t.name) // 2**20
print(total, int(total * float(sys.argv[2]) / 100))
PY
}
EXPERT_MIB_MEASURED=58244   # the expert bytes of the target file every measured run used (gpt-oss-120b-MXFP4.gguf)

numa_prefix() {   # pin to the GPU's NUMA node; fall back to CPU binding only, then to none (some containers refuse)
  [ "$NUMA" = 1 ] && command -v numactl > /dev/null || { echo ""; return; }
  local bus node
  bus=$(smi --query-gpu=pci.bus_id --format=csv,noheader | head -1 | tr 'A-F' 'a-f' | sed 's/^0000//')
  node=$(cat "/sys/bus/pci/devices/$bus/numa_node" 2>/dev/null || echo -1)
  [ "${node:--1}" -ge 0 ] 2>/dev/null || node=0
  if numactl --cpunodebind="$node" --preferred="$node" true 2> /dev/null; then
    echo "numactl --cpunodebind=$node --preferred=$node"
  elif numactl --cpunodebind="$node" true 2> /dev/null; then
    echo "numactl --cpunodebind=$node"
  else
    echo ""
  fi
}

# run_arm OUT NAME KIND [ENV=VALUE ...]
#   KIND: demand | live | kvb | cpu (a KV-borrow shadow on the CPU runner) | cputok (a token-only one there) | replay
# One llama-shadow-tf process over the 16 windows. Writes OUT/NAME.json and checks that the arm really ran as named.
run_arm() {
  local out=$1 name=$2 kind=$3; shift 3
  local j=$out/$name.json e=$out/$name.err v=$out/$name.vram mon rc=0
  local -a clk=()
  [ "$CLOCK" = 1 ] && clk=(LLAMA_MOE_CACHE_CLOCK=2 "LLAMA_MOE_CACHE_CLOCK_DUMP=$out/$name.clock.csv"
                          LLAMA_MOE_CACHE_CLOCK_MARKS=1048576)
  ( while true; do smi --query-gpu=memory.used --format=csv,noheader,nounits 2> /dev/null | head -1 || break; sleep 0.5; done ) \
      > "$v" &
  mon=$!
  log "run $name"
  # shellcheck disable=SC2086
  env "$@" ${clk[@]+"${clk[@]}"} timeout 2400 $NUMA_PREFIX "$BIN/llama-shadow-tf" --windows "$WIN" --rows 0-15 --tf-prompt 512 \
      --tf-new 128 --tf-out "$j" -m "$TARGET" -t "$THREADS" -c 1024 -b 512 -ub 512 -ngl 99 --cpu-moe --load-mode none \
      --moe-cache-mib "$MIB" --moe-cache-cpu-share 0 -v > "$out/$name.out" 2> "$e" < /dev/null || rc=$?
  kill "$mon" 2> /dev/null || true; wait "$mon" 2> /dev/null || true   # stop the VRAM poller before any exit
  [ "$rc" = 0 ] || die "$name exited non-zero (see $e)"
  rm -f "$out/$name.clock.csv"
  case "$kind" in
    demand) ! grep -q "llama_shadow: enabled" "$e" || die "$name: a shadow ran in the demand arm" ;;
    live|kvb|cpu|cputok)
      grep -q "llama_shadow: enabled" "$e" || die "$name: the shadow did not start"
      ! grep -q "llama_shadow: disabled live hints" "$e" || die "$name: live hints were disabled mid-run" ;;
    replay) grep -q "end of MCT1 file" "$e" || die "$name: the replay did not reach the end of the trace" ;;
  esac
  if [ "$kind" = kvb ] || [ "$kind" = cpu ]; then
    grep -q "llama_shadow: KV-borrow linked" "$e" || die "$name: the KV borrow did not link"
    grep -qE "llama_shadow: KV-borrow: snapshots = [1-9]" "$e" || die "$name: the KV borrow took no snapshots"
  fi
  if [ "$kind" = cpu ] || [ "$kind" = cputok ]; then   # the fused host-side runner ran, with nothing on the device
    grep -q "llama_shadow: CPU runner (LLAMA_SHADOW_CPU)" "$e" || die "$name: the CPU runner did not start"
    grep -qE "llama_shadow: cpu runner: evals = [1-9]" "$e" || die "$name: the CPU runner computed nothing"
    [ "$kind" = cputok ] || grep -q "KV-borrow linked.*host mirror" "$e" || die "$name: the KV borrow has no host mirror"
    grep -q "llama_shadow: VRAM = 0.00 MiB" "$e" || die "$name: the shadow reported VRAM of its own"
  fi
  # any arm given the pump env must really have run with the pump (a silently-off pump would poison the number)
  case " $* " in *" LLAMA_MOE_CACHE_PUMP=1 "*) grep -q "llama_moe_cache: pump: on" "$e" || die "$name: the pump was off" ;; esac
}

# ms_per_token JSON  -> mean decode ms/token of the run
ms_per_token() { python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["mean_ms"])' "$1"; }

# same_logits A.json B.json -> "identical" if every window's per-step logits hash matches
same_logits() {
  python3 - "$1" "$2" <<'PY'
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:])
print("identical" if [r["hash"] for r in a["rows"]] == [r["hash"] for r in b["rows"]] else "DIFFERENT")
PY
}

# paired OUT ARM -> "mean p1 p2 ..." : per pair r, the change in decode tokens/s, demand_r ms / ARM_r ms - 1 in %,
# and their mean (positive = faster)
paired() {
  python3 - "$1" "$2" "$PAIRS" <<'PY'
import json, sys
out, arm, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
ms = lambda name: json.load(open(f"{out}/{name}.json"))["mean_ms"]
d = [100.0 * (ms(f"demand_r{r}") / ms(f"{arm}_r{r}") - 1.0) for r in range(1, n + 1)]
print(f"{sum(d) / len(d):+.2f}", " ".join(f"{x:+.2f}" for x in d))
PY
}

paired_e2e() {   # out arm -> "mean p1 p2 ...": end to end, a window's prompt plus every decode step, per pair
  python3 - "$1" "$2" "$PAIRS" <<'PY'
import json, sys
out, arm, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
def win(name):
    rows = json.load(open(f"{out}/{name}.json"))["rows"]
    return sum(r["prefill_ms"] + sum(r["step_ms"]) for r in rows) / len(rows)
d = [100.0 * (win(f"demand_r{r}") / win(f"{arm}_r{r}") - 1.0) for r in range(1, n + 1)]
print(f"{sum(d) / len(d):+.2f}", " ".join(f"{x:+.2f}" for x in d))
PY
}

make_book_windows() {   # 16 x 1,024 consecutive tokens of the bundled book, tokenized with the target's vocabulary
  local ids=$WORK/pp-tokens.txt
  "$BIN/llama-tokenize" -m "$TARGET" -f "$ROOT/bench/text/pride-and-prejudice.txt" --ids --log-disable > "$ids" \
    || die "llama-tokenize failed"
  python3 - "$ids" "$WIN" <<'PY' || die "could not cut the book windows"
import ast, struct, sys
ids = ast.literal_eval(open(sys.argv[1]).read().strip().splitlines()[-1])
need = 16 * 1024
if len(ids) < need:
    sys.exit(f"the book gave {len(ids)} tokens, need {need}")
open(sys.argv[2], "wb").write(struct.pack(f"<{need}i", *ids[:need]))
PY
  log "book windows: $WIN, 16 x 1024 tokens, sha256 $(sha256sum "$WIN" | cut -d' ' -f1)"
}

setup_run() {   # sets TARGET, MIB, NUMA_PREFIX; checks the build and the files
  [ -x "$BIN/llama-shadow-tf" ] || die "no $BIN/llama-shadow-tf: run bench/build.sh first"
  TARGET=$(target_gguf); [ -n "$TARGET" ] || die "no target GGUF in $TARGET_DIR: run bench/fetch.sh run first"
  if [ "$WINDOWS" = book ] && [ ! -s "$WIN" ]; then make_book_windows; fi
  [ -s "$WIN" ] || die "no $WIN: run WINDOWS=$WINDOWS bench/fetch.sh bench first"
  read -r EXPERT_MIB MIB <<< "$(cache_mib "$TARGET")"
  [ "$EXPERT_MIB" = "$EXPERT_MIB_MEASURED" ] || log "WARNING: target has $EXPERT_MIB MiB of experts, the measured runs' file had $EXPERT_MIB_MEASURED: not the same GGUF"
  NUMA_PREFIX=$(numa_prefix)
  log "target $TARGET; expert cache $MIB of $EXPERT_MIB MiB ($RESIDENT% resident); $THREADS threads; pinning: ${NUMA_PREFIX:-none}"
}
