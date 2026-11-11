#!/usr/bin/env bash
# Restore both environment archives into NEW directories only.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"
if [[ $# -ne 1 ]]; then echo 'Usage: bash scripts/unpack_envs.sh /path/to/environment/archives' >&2; exit 2; fi
delivery="$1"
if [[ "$GVHMR_ENV" == "$GMR_ENV" ]]; then
  echo 'GVHMR_ENV and GMR_ENV must be different environment names.' >&2
  exit 2
fi
for env_name in "$GVHMR_ENV" "$GMR_ENV"; do
  if [[ -e "$CONDA_BASE/envs/$env_name" || -L "$CONDA_BASE/envs/$env_name" ]]; then
    echo "Refusing to unpack over existing environment: $CONDA_BASE/envs/$env_name" >&2
    echo 'Choose new names in config/local.env, then run again.' >&2
    exit 2
  fi
done
for archive in gvhmr-linux-x86_64.tar.gz gmr-linux-x86_64.tar.gz; do
  if [[ ! -f "$delivery/$archive" ]]; then echo "Missing archive: $delivery/$archive" >&2; exit 2; fi
done
source "$CONDA_BASE/etc/profile.d/conda.sh"
install_environment() {
  local env_name="$1" archive="$2" repo="$3"
  local prefix="$CONDA_BASE/envs/$env_name"
  mkdir -p "$CONDA_BASE/envs"
  mkdir "$prefix"
  tar -xzf "$delivery/$archive" -C "$prefix"
  conda activate "$env_name"
  python "$prefix/bin/conda-unpack"
  python -m pip install --no-deps --no-build-isolation -e "$repo"
  conda deactivate
}
install_environment "$GVHMR_ENV" gvhmr-linux-x86_64.tar.gz "$GVHMR_REPO"
install_environment "$GMR_ENV" gmr-linux-x86_64.tar.gz "$GMR_REPO"
echo 'Environments restored and reconnected to this repository. Run the documented import checks next.'
