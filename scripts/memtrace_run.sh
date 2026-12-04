#!/bin/bash
# Run one experiment while sampling GPU memory every 250 ms; prints the peak above the baseline measured before the start.
#   scripts/memtrace_run.sh <label>      (environment as for run_experiment.sh)
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; REPO="$(dirname "$HERE")"; L=${1:?label}
BASE=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -lms 250 > "$REPO/results/$L-memtrace.txt" 2>/dev/null & SMI=$!
"$HERE/run_experiment.sh" "$L" > "$REPO/results/$L.run.log" 2>&1; RC=$?
kill $SMI 2>/dev/null
python3 - "$REPO/results/$L-memtrace.txt" "$BASE" <<'PY'
import sys
v=[int(x) for x in open(sys.argv[1]) if x.strip().isdigit()]; b=int(sys.argv[2])
print(f"MEMTRACE baseline {b} MiB | peak {max(v)-b} MiB = {(max(v)-b)/1024:.2f} GiB | last quarter max {(max(v[3*len(v)//4:])-b)/1024:.2f} GiB | samples {len(v)}")
PY
exit $RC
