#!/usr/bin/env bash
# Internet-connected standard CPython 3.13 Linux x86_64 host; never resolve Linux markers on Windows.
set -euo pipefail
cd "$(dirname "$0")/../.."
PYTHON=${STAGE4_PYTHON:-python3.13}
TARGET=${1:?New wheelhouse output directory required}
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || exit 1
[[ ! -e "$TARGET" ]] || { echo 'Refuse overwrite' >&2; exit 1; }
mkdir -p "$TARGET"
TARGET=$(realpath "$TARGET")
BUILD="$TARGET/build-env"
"$PYTHON" -m venv "$BUILD"
"$BUILD/bin/python" -m pip install --only-binary=:all: --index-url https://download.pytorch.org/whl/cu126 -c deployment/stage4/constraints-linux.txt 'torch==2.14.1+cu126'
"$BUILD/bin/python" -m pip install --only-binary=:all: -c deployment/stage4/constraints-linux.txt -r deployment/stage4/requirements-linux.txt
"$BUILD/bin/python" -m pip check
"$BUILD/bin/python" -m pip freeze --all > "$TARGET/linux-lock.txt"
"$BUILD/bin/python" -m pip download --only-binary=:all: --extra-index-url https://download.pytorch.org/whl/cu126 -r "$TARGET/linux-lock.txt" -d "$TARGET"
"$BUILD/bin/python" deployment/stage4/wheelhouse_lock.py "$TARGET"
(cd "$TARGET" && sha256sum -- *.whl linux-lock*.txt > SHA256SUMS)
"$PYTHON" -m venv "$TARGET/offline-test-env"
"$TARGET/offline-test-env/bin/python" -m pip install --no-index --find-links "$TARGET" --require-hashes -r "$TARGET/linux-lock-hashed.txt"
"$TARGET/offline-test-env/bin/python" -m pip check
"$TARGET/offline-test-env/bin/python" -c 'import torch,numpy,pandas,scipy,sklearn,matplotlib,PIL,yaml; print(torch.__version__,torch.version.cuda)'
echo 'Transfer only *.whl, linux-lock*.txt and SHA256SUMS; environments are not portable.'
