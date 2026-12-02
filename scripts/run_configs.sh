#!/usr/bin/env bash
# Run configs x seeds sequentially, seed-major order (all configs for seed 0 first).
# Usage: scripts/run_configs.sh "0 1 2" configs/a.yaml configs/b.yaml ...
set -euo pipefail
cd "$(dirname "$0")/.."
seeds=$1; shift
for s in $seeds; do
  for c in "$@"; do
    echo "=== $(date '+%F %T') $c seed $s"
    env -u PYTHONPATH .venv/bin/python -m src.train --config "$c" --seed "$s"
  done
done
echo "=== $(date '+%F %T') all done"
