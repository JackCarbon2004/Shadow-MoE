#!/usr/bin/env bash
# Equal-VRAM pair: a GPU shadow (SHADOW=128gpu, the default here, or 360, 512) at RESIDENT% (default 20) against demand
# loading given the shadow's extra VRAM as more expert cache. Is the shadow worth its VRAM? Prints one line like bench.sh's.
# (T-128 on the CPU runner, ./bench.sh's default, has no VRAM of its own to give back: its bench pair is the equal-VRAM pair.)
#   bench/equal_vram.sh                       probe the two peaks first (1 demand + 1 shadow run), then 3 pairs
#   FROM_BENCH=work/bench_<time> bench/...    take the peaks from an earlier ./bench.sh run on this box (no probe)
#   EQ_RESIDENT=24.3 bench/equal_vram.sh      give the demand arm's % directly
# The demand arm's % = RESIDENT + 100 x (shadow level - demand level) / expert MiB, so both arms use about the same VRAM.
# A level is the highest memory.used value seen in at least 3 samples: the engine has a one-sample spike of ~390 MiB in
# about 1 run in 15 of every kind, and a single peak would charge it to whichever arm it hit.
# Same windows (WINDOWS), pump, clock and pinning as bench.sh.
source "$(dirname "$0")/common.sh"
SHADOW=${SHADOW:-128gpu}
shadow_spec "$SHADOW"
[ "$SKIND" = kvb ] || die "SHADOW=$SHADOW: equal_vram.sh compares a GPU shadow (128gpu, 360, 512); for the CPU runner use ./bench.sh"
need_python
need_engine   # before the 63 GB download, not after it
{ [ -n "$(target_gguf)" ] && [ -s "$SG" ] && { [ "$WINDOWS" = book ] || [ -s "$WIN" ]; }; } || SHADOW=$SHADOW "$(dirname "$0")/fetch.sh" bench
[ -s "$SG" ] || die "missing $SG: run SHADOW=$SHADOW bench/fetch.sh bench"
setup_run
OUT=${OUT:-$WORK/equal_vram_$(date +%Y%m%d_%H%M%S)}
mkdir -p "$OUT"
MIB_SHADOW=$MIB
peak_of() { cat "$@" 2> /dev/null | awk 'BEGIN{m=0} {if ($1+0 > m) m = $1+0} END{print m}'; }
level_of() { cat "$@" 2> /dev/null | awk '{c[$1+0]++; if ($1+0 > p) p = $1+0} END{m=0; for (v in c) if (c[v] >= 3 && v+0 > m) m = v+0; print (m > 0 ? m : p+0)}'; }

if [ -n "${EQ_RESIDENT:-}" ]; then
  eq=$EQ_RESIDENT; dpk=na; spk=na
else
  if [ -n "${FROM_BENCH:-}" ]; then
    dpk=$(level_of "$FROM_BENCH"/demand_r1.vram); spk=$(level_of "$FROM_BENCH"/kvb_r1.vram)
  else
    run_arm "$OUT" probe_demand demand X=1
    # shellcheck disable=SC2086
    run_arm "$OUT" probe_kvb kvb LLAMA_SHADOW_GGUF="$SG" $SENV
    dpk=$(level_of "$OUT/probe_demand.vram"); spk=$(level_of "$OUT/probe_kvb.vram")
  fi
  [ "${dpk:-0}" -gt 0 ] && [ "${spk:-0}" -gt "${dpk:-0}" ] || die "could not read the two levels (demand $dpk, shadow $spk MiB)"
  eq=$(python3 -c 'import sys; r, d, s, e = map(float, sys.argv[1:]); print(f"{r + 100 * (s - d) / e:.1f}")' "$RESIDENT" "$dpk" "$spk" "$EXPERT_MIB")
fi
read -r _ MIB_EQ <<< "$(cache_mib "$TARGET" "$eq")"
log "equal VRAM: shadow at $RESIDENT% ($MIB_SHADOW MiB of cache), demand at $eq% ($MIB_EQ MiB); levels at $RESIDENT%: demand $dpk, shadow $spk MiB"

for r in $(seq 1 "$PAIRS"); do
  MIB=$MIB_EQ run_arm "$OUT" "demand_r$r" demand X=1
  # shellcheck disable=SC2086
  MIB=$MIB_SHADOW run_arm "$OUT" "kvb_r$r" kvb LLAMA_SHADOW_GGUF="$SG" $SENV
done

bad=0
for r in $(seq 1 "$PAIRS"); do
  for a in demand kvb; do [ "$(same_logits "$OUT/demand_r1.json" "$OUT/${a}_r$r.json")" = identical ] || bad=1; done
done
read -r mean pairs <<< "$(paired "$OUT" kvb)"
read -r e2e e2e_pairs <<< "$(paired_e2e "$OUT" kvb)"
dk=$(peak_of "$OUT"/demand_r*.vram); sk=$(peak_of "$OUT"/kvb_r*.vram)
line="Shadow-MoE equal-VRAM | $(smi --query-gpu=name --format=csv,noheader | head -1) | windows $WINDOWS"
line="$line | demand at $eq% (peak $dk MiB) vs $SLABEL at $RESIDENT% (peak $sk MiB)"
line="$line | decode tok/s ${mean}% vs demand (pairs: $pairs) | end to end ${e2e}% (pairs: $e2e_pairs) | logits $([ $bad = 0 ] && echo identical || echo DIFFERENT)"
echo
echo "$line" | tee "$OUT/line.txt"
