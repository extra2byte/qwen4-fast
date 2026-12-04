#!/bin/bash
# Export the patch series from a vLLM working tree into patches/.
#
#   scripts/export_patches.sh /path/to/vllm-dev [base-ref]
#
# The working tree is a git repository whose base ref (default: branch `pristine`) holds the vLLM package
# exactly as it ships in the base image, with one commit per patch on top, subject
# "[q4fast] <topic>: <one line>". Each commit becomes patches/<topic>.patch, and patches/series lists them
# in order. Do not edit the .patch files by hand: change the commit and export again.
set -euo pipefail
TREE=${1:?usage: export_patches.sh <vllm working tree> [base-ref]}
BASE=${2:-pristine}
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
OUT="$(dirname "$HERE")/patches"
mkdir -p "$OUT"
rm -f "$OUT"/*.patch "$OUT/series"
git -C "$TREE" log --reverse --format='%H %s' "$BASE"..HEAD | while read -r sha subject; do
  topic=$(sed -n 's/^\[q4fast\] \([a-z0-9-]*\):.*/\1/p' <<<"$subject")
  [ -n "$topic" ] || { echo "commit $sha has no '[q4fast] <topic>:' subject: $subject" >&2; exit 1; }
  {
    echo "# $subject"
    git -C "$TREE" log -1 --format='%b' "$sha" | sed 's/^/# /; /^# $/d'
    echo "#"
    echo "# Applies to the vllm package of vllm/vllm-openai:qwen4 (vLLM 0.1.dev26393+gf247de72b) with"
    echo "#   patch -p1 --fuzz 0 -d <site-packages>"
    echo "# The files it changes are part of vLLM (Apache-2.0); this patch is offered under the same licence."
    git -C "$TREE" diff --no-color "$sha^" "$sha" -- vllm
  } > "$OUT/$topic.patch"
  echo "$topic.patch" >> "$OUT/series"
  echo "exported $topic.patch ($(grep -c '^[-+][^-+]' "$OUT/$topic.patch") changed lines)"
done
