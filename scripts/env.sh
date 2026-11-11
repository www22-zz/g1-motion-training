#!/usr/bin/env bash
# Source this file; it does not activate Conda or start a process.
G1_CODE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export G1_CODE_ROOT
if [[ -f "$G1_CODE_ROOT/config/local.env" ]]; then
  source "$G1_CODE_ROOT/config/local.env"
fi
export GVHMR_REPO="$G1_CODE_ROOT/GVHMR"
export GMR_REPO="$G1_CODE_ROOT/GMR"
export BM_REPO="$G1_CODE_ROOT/BeyondMimic_G1"
export CONDA_BASE="${CONDA_BASE:-$HOME/miniconda3}"
export GVHMR_ENV="${GVHMR_ENV:-gvhmr}"
export GMR_ENV="${GMR_ENV:-gmr}"
export ISAAC_SIM_ROOT="${ISAAC_SIM_ROOT:-$HOME/isaacsim-6.1}"
export ISAAC_PYTHON="${ISAAC_PYTHON:-$ISAAC_SIM_ROOT/python.sh}"
export ISAACLAB_ROOT="${ISAACLAB_ROOT:-$HOME/IsaacLab}"
export MOTION_DATA_ROOT="${MOTION_DATA_ROOT:-$HOME/motion_data}"
export MOTION_MODELS_ROOT="${MOTION_MODELS_ROOT:-$HOME/motion_models}"
