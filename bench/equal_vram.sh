#!/usr/bin/env bash
# Equal-VRAM pair: the KV-borrow shadow at RESIDENT% (default 20) against demand loading given the shadow's extra VRAM
# as more expert cache. Is the shadow worth its VRAM? Prints one line like bench.sh's.
#   bench/equal_vram.sh                       probe the two peaks first (1 demand + 1 shadow run), then 3 pairs
#   FROM_BENCH=work/bench_<time> bench/...    take the peaks from an earlier ./bench.sh run on this box (no probe)
#   EQ_RESIDENT=24.3 bench/equal_vram.sh      give the demand arm's % directly
# The demand arm's % = RESIDENT + 100 x (shadow peak - demand peak) / expert MiB, so both arms use about the same VRAM.
# Same windows (WINDOWS), pump, clock and pinning as bench.sh.
source "$(dirname "$0")/common.sh"
setup_run
SG=$KVB360
[ -s "$SG" ] || die "missing $SG: run bench/fetch.sh bench"
OUT=${OUT:-$WORK/equal_vram_$(date +%Y%m%d_%H%M%S)}
mkdir -p "$OUT"
MIB_SHADOW=$MIB
peak_of() { cat "$@" 2> /dev/null | awk 'BEGIN{m=0} {if ($1+0 > m) m = $1+0} END{print m}'; }

if [ -n "${EQ_RESIDENT:-}" ]; then
  eq=$EQ_RESIDENT; dpk=na; spk=na
else
  if [ -n "${FROM_BENCH:-}" ]; then
    dpk=$(peak_of "$FROM_BENCH"/demand_r*.vram); spk=$(peak_of "$FROM_BENCH"/kvb_r*.vram)
  else
    run_arm "$OUT" probe_demand demand X=1
    # shellcheck disable=SC2086
    run_arm "$OUT" probe_kvb kvb LLAMA_SHADOW_GGUF="$SG" $PUMP_ENV
    dpk=$(peak_of "$OUT/probe_demand.vram"); spk=$(peak_of "$OUT/probe_kvb.vram")
  fi
  [ "${dpk:-0}" -gt 0 ] && [ "${spk:-0}" -gt "${dpk:-0}" ] || die "could not read the two peaks (demand $dpk, shadow $spk MiB)"
  eq=$(python3 -c 'import sys; r, d, s, e = map(float, sys.argv[1:]); print(f"{r + 100 * (s - d) / e:.1f}")' "$RESIDENT" "$dpk" "$spk" "$EXPERT_MIB")
fi
read -r _ MIB_EQ <<< "$(cache_mib "$TARGET" "$eq")"
log "equal VRAM: shadow at $RESIDENT% ($MIB_SHADOW MiB of cache), demand at $eq% ($MIB_EQ MiB); peaks at $RESIDENT%: demand $dpk, shadow $spk MiB"

for r in $(seq 1 "$PAIRS"); do
  MIB=$MIB_EQ run_arm "$OUT" "demand_r$r" demand X=1
  # shellcheck disable=SC2086
  MIB=$MIB_SHADOW run_arm "$OUT" "kvb_r$r" kvb LLAMA_SHADOW_GGUF="$SG" $PUMP_ENV
done

bad=0
for r in $(seq 1 "$PAIRS"); do
  for a in demand kvb; do [ "$(same_logits "$OUT/demand_r1.json" "$OUT/${a}_r$r.json")" = identical ] || bad=1; done
done
read -r mean pairs <<< "$(paired "$OUT" kvb)"
dk=$(peak_of "$OUT"/demand_r*.vram); sk=$(peak_of "$OUT"/kvb_r*.vram)
line="Shadow-MoE equal-VRAM | $(smi --query-gpu=name --format=csv,noheader | head -1) | windows $WINDOWS"
line="$line | demand at $eq% (peak $dk MiB) vs KV-borrow 360 at $RESIDENT% (peak $sk MiB)"
line="$line | decode tok/s ${mean}% vs demand (pairs: $pairs) | logits $([ $bad = 0 ] && echo identical || echo DIFFERENT)"
echo
echo "$line" | tee "$OUT/line.txt"
