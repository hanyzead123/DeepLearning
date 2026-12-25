#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
PY="$PWD/.venv-linux-stage4/bin/python"
STAMP=$(date -u +%Y%m%dT%H%M%S)-$$
TIERS=(a_core b_msgc_controls c_class_balanced d_ir10 e_retention f_permutation g_cifar100 h_resnet18)
ACTION=${1:?Supply an action}; shift
case "$ACTION" in
  preflight)
    GPUS=${1:?Explicit allocated GPU IDs required, e.g. 1,3}
    mkdir -p logs/stage4/environment
    "$PY" deployment/stage4/server.py preflight --gpus "$GPUS" --output "logs/stage4/environment/preflight-$STAMP.json"
    ;;
  dry-run)
    COHORT=${1:-server_confirm_v1}
    "$PY" deployment/stage4/manage.py dry-run --tiers "${TIERS[@]}" --cohort "$COHORT" --output "results/stage4/$COHORT/plans/dry-$STAMP.json"
    ;;
  smoke)
    GPUS=${1:?Explicit allocated GPU IDs required}
    bash deployment/stage4/ops.sh preflight "$GPUS"
    mkdir -p logs/stage4/environment
    IFS=',' read -ra IDS <<< "$GPUS"
    for GPU in "${IDS[@]}"; do
      CUDA_VISIBLE_DEVICES="$GPU" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
        "$PY" -m pytest tests deployment/stage4/test_manage.py deployment/stage4/test_server.py -ra \
        2>&1 | tee "logs/stage4/environment/tests-gpu$GPU-$STAMP.log"
    done
    ;;
  train|resume)
    GPUS=${1:?Allocated GPU IDs required}; COHORT=${2:?Cohort required}; APPROVAL=${3:?Reviewed approval file required}
    EXTRA=(); [[ $ACTION != resume ]] || EXTRA+=(--resume)
    exec "$PY" deployment/stage4/server.py launch --gpus "$GPUS" --cohort "$COHORT" --approval "$APPROVAL" --tiers "${TIERS[@]}" "${EXTRA[@]}"
    ;;
  monitor)
    COHORT=${1:?Cohort required}
    [[ $COHORT =~ ^[a-zA-Z0-9_-]+$ ]] || exit 1
    nvidia-smi
    "$PY" - "$COHORT" <<'PY'
import collections,json,pathlib,sys
root=pathlib.Path('results/stage4')/sys.argv[1]
counts=collections.Counter()
for p in (root/'runs').glob('*/status.json'):
    row=json.loads(p.read_text()); counts[row.get('status','unknown')]+=1
print(dict(counts))
for p in root.glob('workers/*/exit-*.json'):
    row=json.loads(p.read_text())
    if row['returncode']: print('FAILED',p,row)
PY
    ;;
  export)
    COHORT=${1:?Cohort required}
    "$PY" deployment/stage4/manage.py export --cohort "$COHORT" --output "stage4-$COHORT-$STAMP.zip"
    sha256sum "stage4-$COHORT-$STAMP.zip"
    ;;
  *) echo 'Unknown action' >&2; exit 1 ;;
esac
