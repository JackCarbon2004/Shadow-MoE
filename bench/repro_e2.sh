#!/usr/bin/env bash
# Reproduce the E2 ladder on one box: demand -> token-only shadow -> KV-borrow shadow -> perfect predictor, all
# through the demand-first pump at 20% resident, PAIRS repeats (default 3), every arm paired with that repeat's demand.
#   bench/build.sh && bench/fetch.sh repro && bench/repro_e2.sh
# About 10 runs of ~3 min each on an RTX 4090 (E2 measured 172 s per run), after the build and the 63.4 GB download.
#
# Run order inside a repeat: demand, KV-borrow 360, token-only 360, then (repeat 1 only) the perfect predictor.
# E2 also ran other arms in between (today's transport, the cost arm); this script runs only the ladder.
WINDOWS=hs20   # E2 ran on these windows
source "$(dirname "$0")/common.sh"
setup_run
OUT=${OUT:-$WORK/repro_e2_$(date +%Y%m%d_%H%M%S)}
mkdir -p "$OUT"
for f in "$TOK360" "$TOK360_CALIB" "$KVB360"; do [ -s "$f" ] || die "missing $f: run bench/fetch.sh repro"; done

TRACE=$OUT/trace.mct
for r in $(seq 1 "$PAIRS"); do
  if [ "$r" = 1 ]; then
    run_arm "$OUT" demand_r1 demand LLAMA_MOE_CACHE_TRACE="$TRACE"   # also records the engine's own routes
  else
    run_arm "$OUT" "demand_r$r" demand X=1
  fi
  # shellcheck disable=SC2086
  run_arm "$OUT" "kvb360_r$r" kvb LLAMA_SHADOW_GGUF="$KVB360" $GPU_PUMP_ENV
  # shellcheck disable=SC2086
  run_arm "$OUT" "tok360_r$r" live LLAMA_SHADOW_GGUF="$TOK360" LLAMA_SHADOW_CALIB="$TOK360_CALIB" LLAMA_SHADOW_GATE=0.5 \
      $GPU_PUMP_ENV
  if [ "$r" = 1 ]; then
    # the perfect predictor: replay this box's own routes through the same pump, no hint ahead of its token
    # shellcheck disable=SC2086
    run_arm "$OUT" oracle_r1 replay LLAMA_MOE_CACHE_PREFETCH="$TRACE" LLAMA_MOE_CACHE_REPLAY_TOKEN_LEAD=1 $GPU_PUMP_ENV
  fi
done

ref=$OUT/demand_r1.json
bad=0
for j in "$OUT"/*_r*.json; do
  s=$(same_logits "$ref" "$j"); [ "$s" = identical ] || { log "$(basename "$j"): logits $s from demand_r1"; bad=1; }
done
ms() { ms_per_token "$OUT/$1.json"; }
read -r t_mean t_pairs <<< "$(paired "$OUT" kvb360)"
read -r u_mean u_pairs <<< "$(paired "$OUT" tok360)"
o=$(python3 -c 'import sys; d, o = map(float, sys.argv[1:]); print(f"{100 * (d / o - 1):+.2f}")' "$(ms demand_r1)" "$(ms oracle_r1)")
{
  echo "E2 ladder on this box, $PAIRS pairs, $RESIDENT% resident, decode tokens/s vs demand (higher is better):"
  printf '  demand (no hints)          %8.3f ms/token (repeat 1)\n' "$(ms demand_r1)"
  printf '  token-only shadow, 360     %s%%  per pair %s\n' "$u_mean" "$u_pairs"
  printf '  KV-borrow shadow, 360      %s%%  per pair %s\n' "$t_mean" "$t_pairs"
  printf '  perfect predictor          %s%%  (repeat 1 only)\n' "$o"
  echo "  logits vs demand: $([ $bad = 0 ] && echo 'identical in every run' || echo 'DIFFERENT: see the log above')"
  echo "  published (E2, RTX 4090 host A; the same statistic: mean of per-pair ratios, perfect predictor against repeat 1):"
  echo "    token-only +8.08%, KV-borrow +9.53%, perfect predictor +25.2%"
} | tee "$OUT/summary.txt"
