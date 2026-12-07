#!/usr/bin/env bash
# Download what a profile needs, then check every file: the target's size, and each Shadow-MoE file's sha256.
#   bench/fetch.sh run      the target (gpt-oss-120b MXFP4, 63.4 GB) + the shadow SHADOW names (360: 2.6 GB, the
#                           default; 512: 5.2 GB; off: none)
#   bench/fetch.sh bench    the same; WINDOWS=hs20 adds our 16 held-out benchmark windows (64 KB)
#   bench/fetch.sh repro    the target, the KV-borrow 360, the token-only 360 + its calibration file, our windows
#   WITH_512=1 ...          also the KV-borrow 512, whatever SHADOW says
# Files already present are not downloaded again. Disk: 63.4 GB target + 2.6 GB shadow (+5.2 GB with the 512) +
# about 3 GB of build = 70-75 GB; the README asks for 80 GB.
source "$(dirname "$0")/common.sh"

profile=${1:-run}
SHADOW=${SHADOW:-360}
case "$SHADOW" in
  360) shadow_file=kv-borrow-360.f16.gguf ;;
  512) shadow_file=kv-borrow-512.f16.gguf ;;
  off) shadow_file= ;;
  *) die "SHADOW must be 360, 512 or off" ;;
esac
case "$profile" in
  run)   files="$shadow_file" ;;
  bench) files="$shadow_file"; [ "$WINDOWS" = hs20 ] && files="$files hs20-pairs-windows.i32" ;;
  repro) files="kv-borrow-360.f16.gguf token-only-360.f16.gguf token-only-360.calib.gguf hs20-pairs-windows.i32" ;;
  *) die "profile must be run, bench or repro" ;;
esac
[ "${WITH_512:-0}" = 1 ] && files="$files kv-borrow-512.f16.gguf"
files=$(echo $files | tr ' ' '\n' | awk 'NF && !seen[$0]++' | tr '\n' ' ')

python3 -c "import huggingface_hub, numpy, yaml" 2> /dev/null || die "pip install numpy pyyaml huggingface_hub"
mkdir -p "$TARGET_DIR" "$MODELS"

# The target exactly as our runs had it: ggml-org/gpt-oss-120b-GGUF at its 2026-11-12 commit (the latest when they ran),
# one file, gpt-oss-120b-MXFP4.gguf, 63,387,346,208 bytes (LFS sha256 582bd40f...; its expert tensors are 58,244 MiB).
TARGET_REV=${TARGET_REV:-f59990363fbbb67f01bce03e5e7bf0929e3e320b}
TARGET_FILE=gpt-oss-120b-MXFP4.gguf
TARGET_BYTES=63387346208
# Older huggingface_hub versions keep a Xet chunk cache (10 GB by default) beside a download; 0 turns it off. Current
# versions keep no chunk cache and ignore this.
export HF_XET_CHUNK_CACHE_SIZE_BYTES=0

python3 - "$TARGET_REPO" "$TARGET_REV" "$TARGET_FILE" "$TARGET_DIR" "$HF_REPO" "$MODELS" $files <<'PY'
import sys
from huggingface_hub import hf_hub_download
target_repo, target_rev, target_file, target_dir, repo, models, *files = sys.argv[1:]
hf_hub_download(target_repo, target_file, revision=target_rev, local_dir=target_dir)
for f in files:
    hf_hub_download(repo, f, local_dir=models)
PY

got=$(wc -c < "$TARGET_DIR/$TARGET_FILE" | tr -d ' ')
[ "$got" = "$TARGET_BYTES" ] || die "$TARGET_FILE is $got bytes, expected $TARGET_BYTES"
log "$TARGET_FILE: $got bytes, as expected (revision ${TARGET_REV:0:8})"

# expected sha256: the runs' own conversion logs, and the calibration rebuild (see SOURCES.md)
declare -A SHA=(
  [token-only-360.f16.gguf]=71a9d3c7ad3f75574e42c355824334ab3e9a3fd7b8922a86a8e59d6975bbb3e3
  [kv-borrow-360.f16.gguf]=c64c751daf31713d95b68f7d3ac752243044207e883b681889381d67f87b0b7a
  [kv-borrow-512.f16.gguf]=1426f676485faae10b40638a70ffc68f5af33c55bd3d4055b2796f30835467ea
  [hs20-pairs-windows.i32]=4744782a9db5a78bcbce001fbce6b3df89fe4109753f780d5910d39bf40fcfbe
  [token-only-360.calib.gguf]=73ab79e35c005e2585752a268dfb9302236a41e634a1775fa38b4ccca8e6b0a5
)
for f in $files; do
  want=${SHA[$f]}
  got=$(sha256sum "$MODELS/$f" | cut -d' ' -f1)
  if [ "$got" = "$want" ]; then log "$f: sha256 ok"
  else die "$f: sha256 $got, expected $want"; fi
done
