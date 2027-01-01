#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${REPO_ROOT}/.venv/bin/python"
if [[ ! -x "${PYTHON}" ]]; then
  PYTHON="python3"
fi
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

echo "[Task 3] Using Python: ${PYTHON}"
"${PYTHON}" "${REPO_ROOT}/task3_object_detection/scripts/prepare_data.py"
"${PYTHON}" "${REPO_ROOT}/task3_object_detection/scripts/run_experiments.py" --skip-existing "$@"
