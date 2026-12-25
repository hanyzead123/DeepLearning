"""Linux deployment controls. Does not modify the frozen training implementation."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import platform
import re
import shutil
import socket
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from deployment.stage4 import manage


def record(path, payload):
    manage.write_new(path, payload)


def assignment(path, payload):
    """Publish a complete immutable cohort assignment atomically across workers."""
    import tempfile
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix="assignment-", suffix=".tmp")
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(name, path)
        except FileExistsError:
            if json.loads(path.read_text()) != payload:
                raise RuntimeError("Cohort assignment changed; preserve existing plan and review")
    finally:
        Path(name).unlink(missing_ok=True)


def label(value):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", value):
        raise ValueError("Invalid cohort")
    return value


def gpu_ids(value):
    ids = value.split(",")
    if not 1 <= len(ids) <= 4 or len(set(ids)) != len(ids) or not all(re.fullmatch(r"[0-9]+", i) for i in ids):
        raise ValueError("Specify 1-4 distinct allocated physical GPU IDs, e.g. 1,3")
    return ids


def smi(query, kind="gpu"):
    return list(csv.reader(subprocess.check_output(
        ["nvidia-smi", f"--query-{kind}={query}", "--format=csv,noheader,nounits"],
        text=True, timeout=20).splitlines(), skipinitialspace=True))


def hardware(ids):
    rows = {r[0]: r for r in smi("index,uuid,name,driver_version,memory.total,memory.free,utilization.gpu")}
    apps = smi("gpu_uuid,pid", "compute-apps")
    selected = []
    for gpu in ids:
        if gpu not in rows:
            raise RuntimeError(f"Unavailable allocated GPU {gpu}")
        row = rows[gpu]
        if any(a[0] == row[1] for a in apps):
            raise RuntimeError(f"GPU {gpu} already has compute processes; do not interfere")
        if "RTX A4000" not in row[2] or tuple(map(int, row[3].split("."))) < (570, 181):
            raise RuntimeError(f"Unexpected GPU/driver: {row}")
        if float(row[5]) < 14000 or float(row[6]) > 5:
            raise RuntimeError(f"GPU {gpu} lacks free memory or is busy: {row}")
        selected.append(row)
    return selected


def verify_data():
    """Hash raw training inputs only; never unpickle official test arrays."""
    expected = json.loads((ROOT / "deployment/stage4/RAW_TRAIN_MANIFEST.json").read_text())
    for row in expected["files"]:
        path = ROOT / row["path"]
        if not path.is_file() or manage.digest(path) != row["sha256"]:
            raise RuntimeError(f"Missing/corrupt raw training input: {path}; transfer raw data first")
    from src.datasets.long_tailed import load_manifest
    for name in expected["required_manifests"]:
        loaded = load_manifest(ROOT / "data/manifests" / name)
        train, val = loaded["train_indices"], loaded["val_indices"]
        if len(set(train)) != len(train) or len(set(val)) != len(val) or set(train) & set(val):
            raise RuntimeError(f"Invalid immutable split: {name}")
        if min(train + val) < 0 or max(train + val) >= 50000:
            raise RuntimeError(f"Out-of-range split: {name}")
    return expected


def host_check():
    if platform.system() != "Linux" or platform.machine() != "x86_64" or sys.version_info[:2] != (3, 13):
        raise RuntimeError("Requires standard CPython 3.13 on Linux x86_64")
    import sysconfig
    if sysconfig.get_config_var("Py_GIL_DISABLED"):
        raise RuntimeError("Free-threaded Python ABI is not the selected cp313 build")
    if tuple(map(int, platform.libc_ver()[1].split(".")[:2])) < (2, 28):
        raise RuntimeError("glibc >= 2.28 required")
    import importlib.metadata as md
    for line in (ROOT / "deployment/stage4/requirements-linux.txt").read_text().splitlines():
        if line and not line.startswith("#"):
            name, version = line.split("==")
            if md.version(name) != version:
                raise RuntimeError(f"Dependency mismatch: {name}, expected {version}, got {md.version(name)}")
    import torch
    if torch.__version__ != "2.14.1+cu126" or torch.version.cuda != "12.6":
        raise RuntimeError("Require the selected Linux torch 2.14.1+cu126 build")
    subprocess.run([sys.executable, "-m", "pip", "check"], check=True, timeout=120)


def capacity(jobs):
    import psutil
    if shutil.disk_usage(ROOT).free < 80 * 2**30:
        raise RuntimeError("Need >=80 GiB free on package/output filesystem; use /data")
    if psutil.virtual_memory().available < (8 + 8 * jobs) * 2**30:
        raise RuntimeError("Insufficient available host RAM: reserve 8 GiB + 8 GiB per worker")


def environment_approval(path):
    approval = json.loads(Path(path).read_text())
    freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze", "--all"], text=True)
    canonical = "\n".join(sorted(freeze.splitlines())) + "\n"
    actual = hashlib.sha256(canonical.encode()).hexdigest()
    if approval.get("environment_freeze_sha256") != actual:
        raise RuntimeError(f"Approval does not bind the installed Linux environment; actual freeze SHA256={actual}")
    return actual


def cost(spec):
    tier = spec["tier"]
    # Planning weights only; no scientific setting is changed.
    method = spec["config"]["compression"]["method"]
    base = {"a_core": .10, "b_msgc_controls": .14, "c_class_balanced": .11,
            "d_ir10": .17, "e_retention": .10, "f_permutation": .11,
            "g_cifar100": .15, "h_resnet18": .40}[tier]
    return base * (1.4 if method == "msgc" and tier in {"f_permutation", "g_cifar100", "h_resnet18"} else 1)


def schedule(specs, jobs):
    if jobs not in range(1, 5):
        raise ValueError("Use 1-4 workers")
    bins, loads = [[] for _ in range(jobs)], [0.] * jobs
    for spec in sorted(specs, key=lambda s: (-cost(s), s["run_id"])):
        index = min(range(jobs), key=lambda i: (loads[i], i))
        bins[index].append(spec)
        loads[index] += cost(spec)
    return bins


def locks(paths):
    """Advisory locks are released by the kernel after crashes; files remain as evidence."""
    import fcntl
    held = []
    try:
        for path in paths:
            path.parent.mkdir(parents=True, exist_ok=True)
            stream = path.open("a+")
            try:
                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BaseException:
                stream.close()
                raise RuntimeError(f"Active deployment lock: {path}")
            held.append(stream)
            stream.seek(0)
            stream.truncate()
            json.dump(dict(pid=os.getpid(), host=socket.gethostname(), utc=time.time()), stream)
            stream.flush()
        return held
    except BaseException:
        for stream in held:
            stream.close()
        raise


def run_worker(args):
    """Single GPU shard; each experiment gets an isolated process and legacy log directory."""
    manage.check_package()
    manage.approved(args.approval, args.tiers, args.cohort)
    os.environ["STAGE4_APPROVAL"] = str(Path(args.approval).resolve())
    ids = gpu_ids(os.environ.get("CUDA_VISIBLE_DEVICES", ""))
    if len(ids) != 1 or not 1 <= args.shards <= 4 or not 0 <= args.shard_index < args.shards:
        raise ValueError("Each worker requires one explicit GPU and a valid 1-4 way shard")
    host_check()
    environment_hash = environment_approval(args.approval)
    capacity(args.shards)
    verify_data()
    row = hardware(ids)[0]
    specs = manage.expand(args.tiers, args.cohort)
    selected = schedule(specs, args.shards)[args.shard_index]
    gpu_lock = locks([Path("/tmp") / f"deep-stage4-{row[1]}.lock"])
    try:
        hardware(ids)  # Close check/lock race between cooperating launchers.
        plan = dict(cohort=args.cohort, tiers=args.tiers, shards=args.shards,
                    package_sha256=manage.digest(manage.PACKAGE), algorithm="LPT-v1",
                    environment_freeze_sha256=environment_hash,
                    gpu_ids=gpu_ids(os.environ.get("STAGE4_GPU_IDS", ids[0])))
        if len(plan["gpu_ids"]) != args.shards or plan["gpu_ids"][args.shard_index] != ids[0]:
            raise RuntimeError("Shard GPU allocation differs; use server.py launch")
        plan_path = ROOT / f"results/stage4/{args.cohort}/assignment.json"
        assignment(plan_path, plan)
        record(args.output, dict(status="APPROVED_EXECUTION_PLAN", gpu=row, runs=selected, **plan))
        for spec in selected:
            run_id = spec["run_id"]
            if (ROOT / f"results/stage4/{args.cohort}/locks/{run_id}.lock").exists():
                raise RuntimeError("Legacy lock exists; review its owner before using the new launcher")
            held = locks([ROOT / f"results/stage4/{args.cohort}/locks/{run_id}.flock"])
            try:
                capacity(1)
                work = ROOT / f"results/stage4/{args.cohort}/workers/{run_id}"
                work.mkdir(parents=True, exist_ok=True)
                for name in ["data", "results", "checkpoints"]:
                    link = work / name
                    if not link.exists():
                        link.symlink_to(ROOT / name, target_is_directory=True)
                    if link.resolve() != (ROOT / name).resolve():
                        raise RuntimeError(f"Unexpected worker link: {link}")
                receipt = work / f"attempt-{time.time_ns()}.json"
                payload = dict(spec=spec, resume=args.resume, package_sha256=manage.digest(manage.PACKAGE))
                record(receipt, payload)
                env = os.environ.copy()
                env.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                           NUMEXPR_NUM_THREADS="1", PYTHONHASHSEED=str(spec["config"]["training"]["seed"]),
                           CUBLAS_WORKSPACE_CONFIG=":4096:8")
                with (work / f"process-{receipt.stem}.log").open("x") as stream:
                    process = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "execute", str(receipt)],
                                               cwd=work, env=env, stdout=stream, stderr=subprocess.STDOUT)
                    try:
                        code = process.wait()
                    except KeyboardInterrupt:
                        process.send_signal(__import__("signal").SIGINT)
                        code = process.wait()
                        record(work / f"interrupted-{receipt.stem}.json", dict(returncode=code, run_id=run_id))
                        raise
                record(work / f"exit-{receipt.stem}.json", dict(returncode=code, run_id=run_id,
                    gpu=ids[0], utc=time.time(), checkpoint_policy="preserve last completed epoch"))
                if code:
                    raise RuntimeError(f"Worker failed: {run_id}; inspect {work}")
            finally:
                for stream in held:
                    stream.close()
    finally:
        for stream in gpu_lock:
            stream.close()


def execute(receipt):
    payload = json.loads(Path(receipt).read_text())
    manage.check_package()
    if payload["package_sha256"] != manage.digest(manage.PACKAGE):
        raise RuntimeError("Package changed after worker plan")
    spec = payload["spec"]
    cohort = spec["config"]["experiment"]["stage"].removeprefix("stage4_confirmatory_")
    # An execute command is not an alternate authorization route.
    approval_path = os.environ.get("STAGE4_APPROVAL", "")
    manage.approved(approval_path, [spec["tier"]], cohort)
    environment_approval(approval_path)
    expected = {s["run_id"]: s for s in manage.expand([spec["tier"]], cohort)}
    if expected.get(spec["run_id"]) != spec:
        raise RuntimeError("Receipt config is outside the frozen matrix")
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one visible CUDA GPU required")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from src.training.trainer import run_single_experiment
    result = run_single_experiment(spec["config"], spec["run_id"], resume=payload["resume"])
    if result.get("status", "completed") != "completed":
        raise RuntimeError(f"Incomplete run: {result}")
    meta = json.loads((ROOT / spec["config"]["output"]["results_dir"] / spec["run_id"] / "metadata.json").read_text())
    if meta["matmul_allow_tf32"] or meta["cudnn_allow_tf32"] or not meta["validation_only"]:
        raise RuntimeError("Post-run precision/evaluation guard failure")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("preflight")
    p.add_argument("--gpus", required=True)
    p.add_argument("--output", required=True)
    p = sub.add_parser("launch")
    p.add_argument("--gpus", required=True)
    p.add_argument("--cohort", required=True)
    p.add_argument("--approval", required=True)
    p.add_argument("--tiers", nargs="+", choices=list(manage.COUNTS), default=list(manage.COUNTS))
    p.add_argument("--resume", action="store_true")
    p = sub.add_parser("execute")
    p.add_argument("receipt")
    args = parser.parse_args()
    if args.command == "execute":
        execute(args.receipt)
        return
    os.chdir(ROOT)
    manage.check_package()
    ids = gpu_ids(args.gpus)
    # Validate authorization before importing CUDA/allocating resources on launch.
    if args.command == "launch":
        label(args.cohort)
        manage.approved(args.approval, args.tiers, args.cohort)
        environment_approval(args.approval)
    host_check()
    capacity(len(ids))
    verify_data()
    rows = hardware(ids)
    if args.command == "preflight":
        for gpu in ids:
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = gpu
            subprocess.run([sys.executable, str(ROOT / "deployment/stage4/manage.py"), "environment",
                            "--output", f"{args.output}.gpu{gpu}.json"], env=env, check=True)
        record(args.output, dict(status="PREFLIGHT_PASSED", gpus=rows, python=sys.version,
               platform=platform.platform(), package_sha256=manage.digest(manage.PACKAGE),
               environment_freeze_sha256=hashlib.sha256(("\n".join(sorted(subprocess.check_output(
                   [sys.executable, "-m", "pip", "freeze", "--all"], text=True).splitlines())) + "\n").encode()).hexdigest()))
        return
    cohort = args.cohort
    logdir = ROOT / f"logs/stage4/{cohort}"
    logdir.mkdir(parents=True, exist_ok=True)
    handles, processes = [], []
    try:
        for index, gpu in enumerate(ids):
            stamp = time.time_ns()
            env = os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES=gpu, STAGE4_GPU_IDS=args.gpus, STAGE4_APPROVAL=str(Path(args.approval).resolve()),
                       OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                       NUMEXPR_NUM_THREADS="1")
            handle = (logdir / f"gpu{gpu}-{stamp}.log").open("x")
            handles.append(handle)
            command = [sys.executable, str(ROOT / "deployment/stage4/manage.py"), "run", "--tiers", *args.tiers,
                       "--cohort", cohort, "--approval", env["STAGE4_APPROVAL"], "--shards", str(len(ids)),
                       "--shard-index", str(index), "--output", str(logdir / f"plan-gpu{gpu}-{stamp}.json")]
            if args.resume:
                command.append("--resume")
            processes.append(subprocess.Popen(command, env=env, stdout=handle, stderr=subprocess.STDOUT))
        codes = [process.wait() for process in processes]
        record(logdir / f"launcher-{time.time_ns()}.json", dict(gpus=ids, exit_codes=codes,
               package_sha256=manage.digest(manage.PACKAGE)))
        if any(codes):
            raise RuntimeError(f"Failed shards {codes}; preserve logs and checkpoints")
    except BaseException:
        # Do not kill unrelated processes. Child trainers retain epoch checkpoint safety.
        for process in processes:
            if process.poll() is None:
                process.send_signal(__import__("signal").SIGINT)
        for process in processes:
            process.wait()
        raise
    finally:
        for handle in handles:
            handle.close()


if __name__ == "__main__":
    main()
