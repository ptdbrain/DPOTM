#!/usr/bin/env bash

set -euo pipefail

usage() {
  cat <<'EOF'
Usage:
  bash/run_models_by_name.sh [options] MODEL [MODEL ...] -- [main.py args...]

Examples:
  bash/run_models_by_name.sh ECRTM NSTM ETM -- --dataset 20NG --num_topics 50 --epochs 200
  bash/run_models_by_name.sh --repeat 3 SAE_NTM -- --dataset BBC_new --num_topics 100
  bash/run_models_by_name.sh --forever ECRTM FASTOPIC -- --dataset IMDB --num_topics 70
  bash/run_models_by_name.sh --dry-run ECRTM NSTM -- --dataset 20NG

Options:
  --repeat N     Repeat the full model list N times (default: 1)
  --forever      Repeat the full model list forever
  --python CMD   Python executable to use (default: python)
  --dry-run      Print commands without executing
  -h, --help     Show this help
EOF
}

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd "${script_dir}/.." && pwd)"
cd "${project_root}"

repeat=1
forever=0
dry_run=0
python_cmd="python"
models=()
main_args=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --repeat)
      if [[ $# -lt 2 ]]; then
        echo "Error: --repeat requires a value." >&2
        exit 1
      fi
      repeat="$2"
      shift 2
      ;;
    --forever)
      forever=1
      shift
      ;;
    --python)
      if [[ $# -lt 2 ]]; then
        echo "Error: --python requires a value." >&2
        exit 1
      fi
      python_cmd="$2"
      shift 2
      ;;
    --dry-run)
      dry_run=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      main_args=("$@")
      break
      ;;
    *)
      models+=("$1")
      shift
      ;;
  esac
done

if [[ ${#models[@]} -eq 0 ]]; then
  echo "Error: provide at least one MODEL." >&2
  usage
  exit 1
fi

if [[ "${forever}" -eq 0 ]]; then
  if ! [[ "${repeat}" =~ ^[1-9][0-9]*$ ]]; then
    echo "Error: --repeat must be a positive integer." >&2
    exit 1
  fi
fi

run_once() {
  local model
  for model in "${models[@]}"; do
    local cmd=("${python_cmd}" "main.py" "--model" "${model}" "${main_args[@]}")
    echo ">>> Running model: ${model}"
    echo ">>> Command: ${cmd[*]}"
    if [[ "${dry_run}" -eq 0 ]]; then
      "${cmd[@]}"
    fi
  done
}

if [[ "${forever}" -eq 1 ]]; then
  round=1
  while true; do
    echo "=== Round ${round} ==="
    run_once
    round=$((round + 1))
  done
else
  for ((i = 1; i <= repeat; i++)); do
    echo "=== Round ${i}/${repeat} ==="
    run_once
  done
fi
