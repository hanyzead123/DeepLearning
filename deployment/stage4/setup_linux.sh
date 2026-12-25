#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
[[ $(uname -s) == Linux ]] || exit 1
PYTHON="${STAGE4_PYTHON:-python3.13}"
ENV="$PWD/.venv-linux-stage4"
[[ ! -e "$ENV" ]] || { echo 'Preserve existing environment; refusing reinstall' >&2; exit 1; }
"$PYTHON" -c 'import sys,sysconfig,platform; assert sys.version_info[:2] == (3,13); assert not sysconfig.get_config_var("Py_GIL_DISABLED"); assert platform.machine() == "x86_64"'
"$PYTHON" -m venv "$ENV"
if [[ -n ${STAGE4_WHEELHOUSE:-} ]]; then
  WH=$(realpath "$STAGE4_WHEELHOUSE")
  (cd "$WH" && sha256sum -c SHA256SUMS)
  "$ENV/bin/python" -m pip install --no-index --find-links "$WH" --require-hashes -r "$WH/linux-lock-hashed.txt"
else
  "$ENV/bin/python" -m pip install --only-binary=:all: --index-url https://download.pytorch.org/whl/cu126 -c deployment/stage4/constraints-linux.txt 'torch==2.14.1+cu126'
  "$ENV/bin/python" -m pip install --only-binary=:all: -c deployment/stage4/constraints-linux.txt -r deployment/stage4/requirements-linux.txt
fi
"$ENV/bin/python" -m pip check
mkdir -p logs/stage4/environment
STAMP=$(date -u +%Y%m%dT%H%M%S)-$$
"$ENV/bin/python" -m pip freeze --all > "logs/stage4/environment/linux-lock-$STAMP.txt"
echo 'Setup complete. Run preflight on allocated GPUs. Training remains disabled.'
