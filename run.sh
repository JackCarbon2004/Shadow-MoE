#!/usr/bin/env bash
# Run gpt-oss-120b in llama.cpp with the KV-borrow shadow prefetching experts. Builds and downloads on first use.
#   ./run.sh "Explain PCIe in one paragraph."
#   N=512 RESIDENT=30 ./run.sh "..."      # tokens to generate; % of expert bytes kept on the GPU (default 20)
#   SHADOW=off ./run.sh "..."             # the same run with demand loading only, to compare
#   TEMP=0 ./run.sh "..."                 # greedy sampling: the text must be identical with SHADOW=off
#   SHADOW=512 WITH_512=1 ./run.sh "..."  # the width-512 KV-borrow shadow instead of the 360
#
# Limits (README, "Limits"): a single prompt, no chat loop; the shadow covers the first 1,024 positions of prompt +
# output, then hints stop and decoding goes on with demand loading (the output is unaffected either way).
source "$(dirname "$0")/bench/common.sh"

PROMPT=${1:-"Explain in one paragraph why a mixture-of-experts model can run with most experts in system RAM."}
N=${N:-256}
SAMPLING=(); [ -n "${TEMP:-}" ] && SAMPLING=(--temp "$TEMP")
SHADOW=${SHADOW:-360}

[ -x "$BIN/llama-completion" ] || "$ROOT/bench/build.sh"
case "$SHADOW" in
  360) SG=$KVB360 ;;
  512) SG=$KVB512 ;;
  off) SG= ;;
  *) die "SHADOW must be 360, 512 or off" ;;
esac
{ [ -n "$(target_gguf)" ] && { [ -z "$SG" ] || [ -s "$SG" ]; }; } || "$ROOT/bench/fetch.sh" run

TARGET=$(target_gguf)
read -r EXPERT_MIB MIB <<< "$(cache_mib "$TARGET")"
[ "$EXPERT_MIB" = "$EXPERT_MIB_MEASURED" ] || log "WARNING: this target GGUF is not the one we measured ($EXPERT_MIB MiB of experts, expected $EXPERT_MIB_MEASURED)"

ENVS=()
if [ -n "$SG" ]; then
  # shellcheck disable=SC2206
  ENVS=(LLAMA_SHADOW_GGUF="$SG" $PUMP_ENV)
fi
log "shadow: ${SG:-off}; expert cache $MIB of $EXPERT_MIB MiB ($RESIDENT%); env: ${ENVS[*]:-none}"
# llama-completion hides libllama's INFO lines by default, and the shadow reports itself at INFO. So log everything (-v)
# to a file, keep the terminal for the generated text (stdout), and print a one-line summary at the end.
mkdir -p "$WORK"
RUNLOG=$WORK/run_$(date +%Y%m%d_%H%M%S).log
rc=0
env ${ENVS[@]+"${ENVS[@]}"} "$BIN/llama-completion" -m "$TARGET" -p "$PROMPT" -n "$N" -no-cnv \
    -c 1024 -b 512 -ub 512 -ngl 99 --cpu-moe --moe-cache-mib "$MIB" --moe-cache-cpu-share 0 --load-mode none \
    --no-context-shift -t "$THREADS" -v ${SAMPLING[@]+"${SAMPLING[@]}"} 2> "$RUNLOG" || rc=$?
echo >&2
ev=$( { grep -a "eval time" "$RUNLOG" | grep -v "prompt eval" | tail -1 | sed -n 's/.*( *\([0-9.]*\) ms per token.*/\1/p'; } 2> /dev/null || true )
if [ -z "$SG" ]; then
  echo "Shadow-MoE: shadow off (demand loading)${ev:+; decode $ev ms/token}; full log: $RUNLOG" >&2
elif grep -aq "llama_shadow: enabled from" "$RUNLOG" 2> /dev/null; then
  if grep -aq "pump: on" "$RUNLOG"; then pump=on; else pump=off; fi
  echo "Shadow-MoE: shadow on ($(basename "$SG")), pump $pump${ev:+; decode $ev ms/token}; full log: $RUNLOG" >&2
  grep -a "llama_shadow: disabled live hints" "$RUNLOG" >&2 || true
else
  echo "Shadow-MoE: WARNING: the shadow was requested but did not start; see $RUNLOG" >&2
  grep -a "llama_shadow:" "$RUNLOG" | tail -5 >&2 || true
fi
[ "$rc" = 0 ] || echo "Shadow-MoE: llama-completion exited with $rc; see $RUNLOG" >&2
if [ -n "$SG" ] && [ "$rc" = 0 ] && ! grep -aq "llama_shadow: enabled from" "$RUNLOG" 2> /dev/null; then exit 3; fi
exit "$rc"
