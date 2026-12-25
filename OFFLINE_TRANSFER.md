# Offline dependency and raw data transfer

Do not transfer `.venv`, a Windows torch wheel, Miniconda directories, credentials or historical checkpoint trees as dependencies. Runtime libraries and dependencies come from Linux wheels. Driver-reported CUDA 12.8 is a compatibility ceiling, not an installed toolkit. The chosen cu126 runtime needs no nvcc for this project's eager Python reference code.

The exact direct specification is `deployment/stage4/requirements-linux.txt` plus `torch==2.14.1+cu126` from `https://download.pytorch.org/whl/cu126`. `constraints-linux.txt` pins the existing reference environment's reusable package versions, without its Windows torch file URL. **It is not a resolved Linux lock.** Linux-only CUDA/Triton dependencies must be resolved from the selected wheel's metadata. No full wheelhouse has been downloaded or validated in this session. Do not travel relying on the recipe alone if server internet is unavailable.

On an internet-connected Linux x86_64 machine with standard CPython 3.13 (prefer Ubuntu 20.04/3.13.9, glibc 2.31), in this package:

```bash
export STAGE4_PYTHON=/absolute/path/to/python3.13
bash deployment/stage4/build_wheelhouse.sh /absolute/path/to/NEW-wheelhouse
```

This creates a separate build environment, installs pinned binary dependencies, runs pip check, downloads the full resolved dependency closure, creates `linux-lock.txt`, `linux-lock-hashed.txt`, and `SHA256SUMS`, and tests a second `--no-index --require-hashes` install. It does not launch training. Save stdout/stderr and exit status. A wheelhouse built on a newer glibc can select wheels unusable on Ubuntu 20.04; require glibc <=2.31 compatibility and test on the target. Python 3.13 cp313t/free-threaded, musllinux, aarch64, Windows and CUDA 13 wheels are unsuitable.

Transfer only `*.whl`, `linux-lock*.txt` and `SHA256SUMS`; exclude `build-env` and `offline-test-env`. Reserve 15 GiB for downloads and another 20 GiB on the build machine for temporary environments; these are conservative allowances, not measured sizes. Keep additional server space for the installed environment. On the server:

```bash
export STAGE4_WHEELHOUSE=/absolute/path/to/transferred-wheelhouse
(cd "$STAGE4_WHEELHOUSE" && sha256sum -c SHA256SUMS)
bash deployment/stage4/setup_linux.sh
```

Setup refuses an existing environment. Failure leaves it for inspection; do not blindly rerun or delete it. The wheelhouse lock and checksum file are transfer artifacts with separate identities; retain them with the deployment ZIP and environment receipts. Training approval binds the actual sorted Linux `pip freeze --all` hash printed in the preflight receipt. A change to dependencies requires new verification and review, never automatic version loosening.

For raw data, the existing local archives are:

| File under `D:\Deep\data\raw` | Bytes | Official MD5 |
| --- | ---: | --- |
| cifar-10-python.tar.gz | 170498071 | c58f30108f718f92721af3b95e74349a |
| cifar-100-python.tar.gz | 169001437 | eb9058c3a382ffc7106e4002c42a8d85 |

Record SHA256 before transferring, then copy the two files directly to the server's new `data/raw` directory using approved transport. No new dataset download is necessary:

```powershell
Set-Location -LiteralPath 'D:\Deep'
Get-FileHash -LiteralPath data/raw/cifar-10-python.tar.gz,data/raw/cifar-100-python.tar.gz -Algorithm SHA256
# Substitute the college host/account and your allocated /data destination:
scp data/raw/cifar-10-python.tar.gz data/raw/cifar-100-python.tar.gz ACCOUNT@HOST:/data/ACCOUNT/deep-stage4-final/data/raw/
```

Create the destination directory first. On Linux compare `sha256sum data/raw/*.tar.gz` with the recorded Windows values, then run `python3.13 deployment/stage4/raw_transfer.py --extract`. It checks official archive MD5, safely extracts using the Python data filter and verifies all eight raw training/metadata SHA256 identities against `RAW_TRAIN_MANIFEST.json`. Extraction carries official test files but never loads them for evaluation. Do this only in the newly extracted package directory. Training preflight does not download anything and requires the extracted training data to match byte-for-byte.

The five required manifests are shipped, hashed and reused; never run a split builder over them. CIFAR10 balanced N11165 and IR100 share the same 5000-example validation split; all CIFAR splits derive validation from original training data. Neither offline import nor preflight computes official test metrics. Raw CIFAR plus archives/extraction/cache allowance is 2 GiB; all-tier artifacts and retry/export headroom require at least 80 GiB free overall. Use `/data`, not system storage, for this project.
