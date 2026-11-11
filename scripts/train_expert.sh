#!/usr/bin/env bash
# Versioned team defaults; the underlying trainer remains byte-for-byte unchanged.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
if [[ $# -lt 1 || "$1" == "--help" || "$1" == "-h" ]]; then
  echo 'Usage: bash scripts/train_expert.sh ACTION [--dry-run] [native trainer options]'
  echo 'Defaults: 4096 envs, 2000 total iterations, TensorBoard, contact/adaptive/delay/future joints ON.'
  exit 0
fi
action="$1"
shift
if [[ ! "$action" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]]; then
  echo 'ACTION must contain only letters, numbers, underscore or hyphen, starting with a letter/number.' >&2
  exit 2
fi
dry_run=0
extra=()
for argument in "$@"; do
  if [[ "$argument" == '--dry-run' ]]; then dry_run=1; else extra+=("$argument"); fi
done
command=("$ISAAC_PYTHON" "$BM_REPO/scripts/train_delayed_contact_future.py"
  --motion_file "$MOTION_DATA_ROOT/$action/beyondmimic/motion.npz"
  --num_envs 4096 --iterations 2000 --seed 42
  --contact_supervision on --adaptive_tolerance on
  --control_delay on --delay_min_ms 0 --delay_max_ms 20
  --future_reference on --future_offsets 0.02 0.10 0.20 0.40
  --future_root_reference off --future_contact_reference off
  --save_interval 50 --eval_interval 100 --logger tensorboard
  --device cuda:0 --livestream 0 --viz none "${extra[@]}")
printf 'HEADLESS=1 '
printf '%q ' "${command[@]}"
printf '\n'
if (( dry_run )); then exit 0; fi
if [[ -n "${CONDA_PREFIX:-}" ]]; then
  echo 'Deactivate Conda before using Isaac Sim bundled Python.' >&2
  exit 2
fi
if [[ ! -x "$ISAAC_PYTHON" ]]; then
  echo "Set ISAAC_PYTHON in config/local.env: $ISAAC_PYTHON" >&2
  exit 2
fi
if [[ ! -f "$MOTION_DATA_ROOT/$action/beyondmimic/motion.npz" ]]; then
  echo "Missing motion: $MOTION_DATA_ROOT/$action/beyondmimic/motion.npz" >&2
  exit 2
fi
export HEADLESS=1
exec "${command[@]}"
