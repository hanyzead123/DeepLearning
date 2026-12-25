#!/usr/bin/env bash
# Manual use on Linux only. Does not alter any existing environment.
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ "$(uname -s)" == "Linux" ]] || { echo "Linux only" >&2; exit 1; }
: "${STAGE4_TORCH_SPEC:?Set an explicitly reviewed Linux torch==VERSION package spec}"
: "${STAGE4_TORCH_INDEX_URL:?Set the reviewed official CUDA wheel index URL}"
[[ "$STAGE4_TORCH_SPEC" == torch==* ]] || { echo "Use a pinned torch==VERSION spec" >&2; exit 1; }
case "$STAGE4_TORCH_SPEC" in *win_amd64*|*file:*|*D:*|*.whl*) echo "Do not use the Windows wheel" >&2; exit 1;; esac
PYTHON="${STAGE4_PYTHON:-python3.13}"
ENV=".venv-linux-stage4"
[[ ! -e "$ENV" ]] || { echo "$ENV already exists; preserve/reuse it, do not reinstall" >&2; exit 1; }
"$PYTHON" -m venv "$ENV"
"$ENV/bin/python" -m pip install --index-url "$STAGE4_TORCH_INDEX_URL" "$STAGE4_TORCH_SPEC"
"$ENV/bin/python" -m pip install -r deployment/stage4/requirements-linux.txt
"$ENV/bin/python" -m pip check
mkdir -p logs/stage4/environment
STAMP="$(date -u +%Y%m%dT%H%M%SZ)"
"$ENV/bin/python" -m pip freeze > "logs/stage4/environment/linux-lock-$STAMP.txt"
nvidia-smi > "logs/stage4/environment/nvidia-smi-$STAMP.txt"
"$ENV/bin/python" deployment/stage4/manage.py environment --output "logs/stage4/environment/cuda-$STAMP.json"
echo "Environment prepared. Stage 4 training still requires explicit reviewed approval."
