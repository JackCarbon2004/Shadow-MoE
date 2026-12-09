#!/usr/bin/env bash
# Paired benchmark on YOUR box: demand loading vs the shadow through the demand-first pump, PAIRS repeats (default 3),
# same windows, same build, same expert cache size. Prints one pasteable line.
# The default shadow, T-128 on the CPU runner, uses no VRAM of its own (2 MiB), so this pair is already at equal VRAM.
# A GPU shadow (128gpu, 360, 512) takes VRAM the demand arm does not: use bench/equal_vram.sh for those.
#   ./bench.sh does all three: bench/build.sh, bench/fetch.sh bench, bench/shadow_bench.sh
#   RESIDENT=35.9 bench/shadow_bench.sh   # another cache size (% of expert bytes on the GPU; 35.9 fills a 24 GB 4090)
#   SHADOW=f128 ...                       # the control: the token-only 128 on the CPU runner (no KV borrow)
#   SHADOW=128gpu | 360 | 512 ...         # a GPU shadow (bench/fetch.sh bench with the same SHADOW first)
#   WINDOWS=hs20 ...                      # our held-out windows instead of the bundled book (to compare with ours)
# Measured on one RTX 4090; tell us yours.
source "$(dirname "$0")/common.sh"
setup_run
SHADOW=${SHADOW:-128}
shadow_spec "$SHADOW"
[ -n "$SG" ] || die "SHADOW=off has nothing to compare"
[ -s "$SG" ] || die "missing $SG: run SHADOW=$SHADOW bench/fetch.sh bench"
OUT=${OUT:-$WORK/bench_$(date +%Y%m%d_%H%M%S)}
mkdir -p "$OUT"

for r in $(seq 1 "$PAIRS"); do
  run_arm "$OUT" "demand_r$r" demand X=1
  # shellcheck disable=SC2086
  run_arm "$OUT" "kvb_r$r" "$SKIND" LLAMA_SHADOW_GGUF="$SG" $SENV
done

bad=0
for r in $(seq 1 "$PAIRS"); do
  for a in demand kvb; do
    [ "$(same_logits "$OUT/demand_r1.json" "$OUT/${a}_r$r.json")" = identical ] || bad=1
  done
done
read -r mean pairs <<< "$(paired "$OUT" kvb)"
read -r e2e e2e_pairs <<< "$(paired_e2e "$OUT" kvb)"
mean_ms() {   # arm -> mean ms/token over the pairs
  python3 -c 'import json, sys; out, arm, n = sys.argv[1], sys.argv[2], int(sys.argv[3]); print(round(sum(json.load(open(f"{out}/{arm}_r{r}.json"))["mean_ms"] for r in range(1, n + 1)) / n, 3))' "$OUT" "$1" "$PAIRS"
}
d_ms=$(mean_ms demand)
k_ms=$(mean_ms kvb)
peak=$(cat "$OUT"/kvb_r*.vram | awk 'BEGIN{m=0} {if ($1+0 > m) m = $1+0} END{print m}')
dpeak=$(cat "$OUT"/demand_r*.vram | awk 'BEGIN{m=0} {if ($1+0 > m) m = $1+0} END{print m}')

gpu=$(smi --query-gpu=name,memory.total --format=csv,noheader,nounits | head -1)
card=${gpu%%,*}; vram=$(echo "${gpu##*,}" | tr -d ' ')
pcie=$(smi --query-gpu=pcie.link.gen.max,pcie.link.width.max --format=csv,noheader | head -1 | tr -d ' ' \
       | awk -F, '{print "gen" $1 " x" $2}')
ram=$(awk '/MemTotal/ {printf "%.0f", $2 / 1048576}' /proc/meminfo)
cpu=$(grep -m1 "model name" /proc/cpuinfo | cut -d: -f2 | sed 's/^ *//')

line="Shadow-MoE bench | $card | PCIe $pcie | VRAM ${vram} MiB | RAM ${ram} GiB | CPU $cpu, $THREADS threads"
line="$line | ${RESIDENT}% resident | windows $WINDOWS | demand $d_ms ms/tok | $SLABEL $k_ms ms/tok"
case "$SKIND" in cpu|cputok) line="$line ($(echo "$SENV" | sed -n 's/.*LLAMA_SHADOW_THREADS=\([0-9]*\).*/\1/p') shadow threads)" ;; esac
line="$line | decode tok/s ${mean}% vs demand (pairs: $pairs)"
line="$line | end to end (512-token prompt + 128 steps) ${e2e}% (pairs: $e2e_pairs) | peak VRAM ${peak} MiB (demand ${dpeak} MiB)"
line="$line | logits $([ $bad = 0 ] && echo identical || echo DIFFERENT) | llama.cpp ${LLAMA_SHA:0:7}+patches"
[ "$SKIND" = kvb ] && line="$line | GPU shadow: same cache size, NOT equal VRAM (see bench/equal_vram.sh)"
echo
echo "$line" | tee "$OUT/line.txt"
echo
echo "Ours on our main test host, T-128 on the CPU runner, RTX 4090, 3 pairs each, output identical, at 20% resident:"
echo "decode tokens/s +9.27% (hs20 windows) and +7.64% (book), end to end +5.92% and +4.76%; with the whole card"
echo "(35.9% resident) +5.67% decode, +3.16% end to end. The gain varies a lot by host (see the README), so the line"
echo "above is the number for your machine. Tell us yours: open a 'Benchmark result' issue on GitHub and paste it."
