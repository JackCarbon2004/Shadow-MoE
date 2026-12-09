#!/usr/bin/env bash
# Run gpt-oss-120b in llama.cpp with the KV-borrow shadow prefetching experts. Builds and downloads on first use.
# The default shadow is T-128 on the CPU runner: it runs on SHADOW_THREADS (4) host threads and uses no VRAM.
#   ./run.sh "Explain PCIe in one paragraph."
#   N=512 RESIDENT=30 ./run.sh "..."      # tokens to generate; % of expert bytes kept on the GPU (default 20)
#   SHADOW=off ./run.sh "..."             # the same run with demand loading only, to compare
#   TEMP=0 ./run.sh "..."                 # greedy sampling: the text must be identical with SHADOW=off
#   SHADOW=128gpu ./run.sh "..."          # T-128 Q4_0 on the GPU instead (for a box without spare CPU threads)
#   SHADOW=f128 ./run.sh "..."            # the token-only 128 on the CPU runner (T-128 without the KV borrow)
#   SHADOW=360 ./run.sh "..."             # drop 1's KV-borrow 360 on the GPU (experimental; or SHADOW=512)
#
# Limits (README, "Limits"): a single prompt, no chat loop; the shadow covers the first 1,024 positions of prompt +
# output, then hints stop and decoding goes on with demand loading (the output is unaffected either way).
source "$(dirname "$0")/bench/common.sh"

PROMPT=${1:-"Explain in one paragraph why a mixture-of-experts model can run with most experts in system RAM."}
N=${N:-256}
SAMPLING=(); [ -n "${TEMP:-}" ] && SAMPLING=(--temp "$TEMP")
SHADOW=${SHADOW:-128}
shadow_spec "$SHADOW"

need_python
need_engine
{ [ -n "$(target_gguf)" ] && { [ -z "$SG" ] || [ -s "$SG" ]; }; } || "$ROOT/bench/fetch.sh" run

TARGET=$(target_gguf)
read -r EXPERT_MIB MIB <<< "$(cache_mib "$TARGET")"
[ "$EXPERT_MIB" = "$EXPERT_MIB_MEASURED" ] || log "WARNING: this target GGUF is not the one we measured ($EXPERT_MIB MiB of experts, expected $EXPERT_MIB_MEASURED)"

ENVS=()
if [ -n "$SG" ]; then
  # shellcheck disable=SC2206
  ENVS=(LLAMA_SHADOW_GGUF="$SG" $SENV)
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
  where=GPU; grep -aq "llama_shadow: CPU runner (LLAMA_SHADOW_CPU)" "$RUNLOG" && where="CPU runner, $(echo "$SENV" | sed -n 's/.*LLAMA_SHADOW_THREADS=\([0-9]*\).*/\1/p') threads"
  echo "Shadow-MoE: shadow on ($(basename "$SG"), $where), pump $pump${ev:+; decode $ev ms/token}; full log: $RUNLOG" >&2
  grep -a "llama_shadow: disabled live hints" "$RUNLOG" >&2 || true
else
  echo "Shadow-MoE: WARNING: the shadow was requested but did not start; see $RUNLOG" >&2
  grep -a "llama_shadow:" "$RUNLOG" | tail -5 >&2 || true
fi
[ "$rc" = 0 ] || echo "Shadow-MoE: llama-completion exited with $rc; see $RUNLOG" >&2
if [ -n "$SG" ] && [ "$rc" = 0 ] && ! grep -aq "llama_shadow: enabled from" "$RUNLOG" 2> /dev/null; then exit 3; fi
exit "$rc"
