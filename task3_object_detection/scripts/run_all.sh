#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
  PYTHON="${REPO_ROOT}/.venv/bin/python"
elif command -v python >/dev/null 2>&1 && python -c "import torch" >/dev/null 2>&1; then
  PYTHON="$(command -v python)"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON="$(command -v python3)"
else
  PYTHON="python"
fi

if [[ -z "${HF_ENDPOINT:-}" ]]; then
  if ! "${PYTHON}" -c "import urllib.request; urllib.request.urlopen('https://huggingface.co', timeout=3)" >/dev/null 2>&1; then
    export HF_ENDPOINT="https://hf-mirror.com"
  fi
fi

echo "[Task 3] Using Python: ${PYTHON} | HF_ENDPOINT=${HF_ENDPOINT:-https://huggingface.co}"
"${PYTHON}" "${REPO_ROOT}/task3_object_detection/scripts/prepare_data.py"
"${PYTHON}" "${REPO_ROOT}/task3_object_detection/scripts/run_experiments.py" --skip-existing "$@"
