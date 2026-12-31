#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
PYTHON="${REPO_ROOT}/.venv/bin/python"
if [[ ! -x "${PYTHON}" ]]; then
  PYTHON="python3"
fi

echo "[Task 1] Using Python: ${PYTHON}"
"${PYTHON}" "${REPO_ROOT}/task1_cls_robustness/scripts/prepare_data.py"
"${PYTHON}" "${REPO_ROOT}/task1_cls_robustness/scripts/run_experiments.py" --skip-existing "$@"
