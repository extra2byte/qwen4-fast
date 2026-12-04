#!/bin/bash
# Start the server from a recipe file:   scripts/serve_recipe.sh recipes/fast-4bit.env [start|stop|logs|status]
# Recipe lines are KEY=value with the value taken verbatim (JSON included), so they are read here, not sourced.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RECIPE=${1:?usage: serve_recipe.sh recipes/<name>.env [start|stop|logs|status]}
[ -f "$RECIPE" ] || { echo "no such recipe: $RECIPE"; exit 2; }
while IFS='=' read -r k v; do [ -n "$k" ] && export "$k=$v"; done < <(grep -vE '^\s*(#|$)' "$RECIPE")
exec "$HERE/serve_vllm.sh" "${2:-start}"
