# Stage 4 server quick start

Prepared for the Lambda Quad, 4 x RTX A4000 16 GB, i9-10940X, 128 GB RAM, Ubuntu 20.04.6, driver 570.181, standard Miniconda Python 3.13.9. **Training and held-out evaluation remain disabled. Runtime verification is blocked locally; read SERVER_READINESS_REPORT.md.**

1. Transfer the final ZIP, its `.sha256` and `.identity.json`, and the two CIFAR archives. Use a new directory under your allocated `/data` space; never extract over another checkout. Verify the ZIP hash against the separately retained identity, then extract:

```bash
sha256sum -c stage4_server_final_20261208.zip.sha256
mkdir /data/YOUR_ACCOUNT/deep-stage4-final
python3 -m zipfile -e stage4_server_final_20261208.zip /data/YOUR_ACCOUNT/deep-stage4-final
cd /data/YOUR_ACCOUNT/deep-stage4-final
python3 deployment/stage4/manage.py check
```

2. Copy `cifar-10-python.tar.gz` and `cifar-100-python.tar.gz` into `data/raw/`. Import only into this new package directory:

```bash
python3.13 deployment/stage4/raw_transfer.py --extract
export STAGE4_PYTHON=python3.13   # or the absolute path to Miniconda's standard Python 3.13.9
# For restricted internet, first set STAGE4_WHEELHOUSE=/absolute/path/to/wheelhouse
bash deployment/stage4/setup_linux.sh
```

The selected Linux artifact is `torch==2.14.1+cu126`, `cp313-cp313-manylinux_2_28_x86_64`, from the official cu126 index. No torchvision, nvcc, system CUDA toolkit, driver installation or Windows wheel is required. Binary-only resolution fails rather than compiling or changing pins. Offline instructions: OFFLINE_TRANSFER.md.

3. Obtain explicit GPU allocation from the workstation owner. The examples use **allocated IDs 1 and 3**; substitute your actual allocation. These commands perform compatibility checks, unit tests and matrix expansion only:

```bash
bash deployment/stage4/ops.sh preflight 1,3
bash deployment/stage4/ops.sh smoke 1,3
bash deployment/stage4/ops.sh dry-run server_confirm_v1
```

Require all 145 unique runs, counts A30/B20/C10/D15/E10/F20/G20/H20, all five seeds, immutable manifests and intended CUDA tests passing. Skips are not GPU verification. Check the logs under `logs/stage4/environment/`. The runtime tests have **not** run in this preparation session. Resolve any failure before approval. The server needs at least 80 GiB free on the output filesystem and 8 GiB + 8 GiB available RAM per concurrent worker. Keep the entire project on `/data` to avoid the system-drive limit.

4. Stop here until explicit research approval. Both templates remain false. An authorized reviewer must create a separate UTF-8 `approval.local.json` binding the package manifest hash, source hash, cohort, exact five seeds, approved whole tiers and `environment_freeze_sha256` from the successful Linux preflight; retain `held_out_test_authorized=false`. Nothing here creates approval.

Only after that review, all-tier commands are:

```bash
bash deployment/stage4/ops.sh train 1,3 server_confirm_v1 /absolute/path/to/approval.local.json
# Following interruption, same IDs, ordered tiers, shard count, cohort, package and environment:
bash deployment/stage4/ops.sh resume 1,3 server_confirm_v1 /absolute/path/to/approval.local.json
bash deployment/stage4/ops.sh monitor server_confirm_v1
bash deployment/stage4/ops.sh export server_confirm_v1
```

One experiment per GPU; any 1-4 distinct allocated numeric IDs are supported. `ops.sh train` requests all A-H and fails if approval covers fewer tiers. For reviewed subsets use `server.py launch --gpus IDS --cohort NAME --approval FILE --tiers TIER...`. Preserve the ordered tier list and shard count on resume. Use the college's scheduler/tmux policy. Ctrl-C requests a safe stop; do not reset GPUs or kill other users' processes.

The raw review ZIP hashes but does not embed checkpoints. Copy `checkpoints/stage4/COHORT`, the reviewed approval and `logs/stage4/environment` separately, verify hashes, and retain originals. No official test evaluation command is provided. Tiny ImageNet-LT is an unimplemented optional assessment, excluded from all commands.
