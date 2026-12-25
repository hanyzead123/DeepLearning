"""Separate Windows Stage 4 profile. No confirmatory execution without reviewed approval."""
from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import ctypes
import hashlib
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from deployment.stage4 import manage, server

COHORT = "local4060_confirm_v1"
PROFILE = "windows4060-v1"
MANIFEST = ROOT / "deployment/stage4/WINDOWS_PACKAGE_MANIFEST.json"
BASE = ROOT / f"results/stage4/{COHORT}"
SMOKE = ROOT / "results/stage4/windows4060_nonconfirmatory"
QUERY = "index,uuid,name,driver_version,memory.total,memory.free,utilization.gpu,temperature.gpu,power.draw,power.limit"


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def read(path):
    # Windows PowerShell 5.1's -Encoding UTF8 emits a BOM.
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def check_package():
    # Keep the original Linux package and all its safeguards independently valid.
    manage.check_package()
    package = read(MANIFEST)
    if package["training_source_sha256"] != manage.SOURCE:
        raise ValueError("Windows package training source identity differs")
    for row in package["files"]:
        p = ROOT / row["path"]
        if p.stat().st_size != row["size_bytes"] or manage.digest(p) != row["sha256"]:
            raise ValueError(f"Windows package file mismatch: {row['path']}")
    return package


def specs():
    runs = manage.expand(list(manage.COUNTS), COHORT)
    if len(runs) != 145 or sum(s["config"]["training"]["epochs"] for s in runs) != 14500:
        raise ValueError("Full eight-tier assignment required")
    for s in runs:
        if s["config"]["training"].get("device", "cuda") != "cuda":
            raise ValueError("CUDA exclusively required")
    return runs


def smoke_specs(threads=1, full_epoch=False):
    """Every distinct frozen configuration, one seed; diagnostic epoch included."""
    seen, selected = set(), []
    for original in specs():
        s = copy.deepcopy(original)
        cfg = s["config"]
        cfg["training"].pop("seed")
        key = canonical(cfg)
        if key in seen:
            continue
        seen.add(key)
        cfg["training"]["seed"] = manage.SEEDS[0]
        cfg["experiment"].update(stage="windows4060_nonconfirmatory", is_smoke_test=True)
        cfg["training"].update(epochs=1, diag_freq=1)
        if not full_epoch:
            cfg["dataset"].update(subset_train_size=256, subset_eval_size=256)
        tag = f"t{threads}-{'full' if full_epoch else 'capacity'}"
        cfg["output"] = dict(results_dir=f"results/stage4/windows4060_nonconfirmatory/{tag}/runs",
                             checkpoints_dir=f"checkpoints/stage4/windows4060_nonconfirmatory/{tag}")
        s["run_id"] = "NONCONFIRM_" + s["run_id"]
        from src.utils.reproducibility import compute_config_hash
        s["config_hash"] = compute_config_hash(cfg)
        selected.append(s)
    # Test the largest architecture and MSGC first; fail fast on insufficient VRAM.
    return sorted(selected, key=lambda s: (s["config"]["model"]["name"] != "resnet18",
                                          s["config"]["compression"]["method"] != "msgc", s["run_id"]))


def environment():
    # CUDA discovery initializes a context. Do it in a short-lived subprocess so
    # the launcher itself never retains GPU allocations or appears as a competitor.
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = "0"
    output = subprocess.check_output([sys.executable, str(Path(__file__).resolve()), "probe"],
                                     env=env, text=True, timeout=180)
    return json.loads(output)


def probe_environment():
    if platform.system() != "Windows" or platform.machine().lower() not in {"amd64", "x86_64"}:
        raise RuntimeError("Windows x64 required by the separate Windows profile")
    if sys.version_info[:3] != (3, 13, 5) or Path(sys.prefix).resolve() != (ROOT / ".venv").resolve():
        raise RuntimeError("Use the existing project .venv with CPython 3.13.5")
    import torch
    if torch.__version__ != "2.14.1+cu126" or torch.version.cuda != "12.6":
        raise RuntimeError("Existing torch 2.14.1+cu126 / CUDA 12.6 required")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one visible CUDA GPU required; CPU fallback prohibited")
    rows = server.smi(QUERY)
    if len(rows) != 1:
        raise RuntimeError("Exactly one physical GPU required")
    row = rows[0]
    if (row[0] != "0" or "RTX 4060 Laptop GPU" not in row[2] or float(row[4]) < 8000
            or tuple(map(int, row[3].split("."))) < (621, 47)):
        raise RuntimeError(f"Unexpected Windows GPU: {row}")
    if "RTX 4060 Laptop GPU" not in torch.cuda.get_device_name(0):
        raise RuntimeError("CUDA device differs from NVIDIA telemetry device")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    x = torch.ones((32, 32), device="cuda", dtype=torch.float32, requires_grad=True)
    loss = (x @ x).square().mean()
    loss.backward()
    torch.cuda.synchronize()
    if not torch.isfinite(loss).item() or not torch.isfinite(x.grad).all().item():
        raise RuntimeError("FP32 CUDA forward/backward compatibility failed")
    freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze", "--all"], text=True, timeout=120)
    binding = dict(profile=PROFILE, host=platform.node(), platform=platform.platform(),
                   python=sys.version, executable=str(Path(sys.executable).resolve()),
                   torch=torch.__version__, cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
                   gpu_uuid=row[1], gpu_name=row[2], driver=row[3], gpu_memory_mib=row[4],
                   environment_freeze_sha256=hashlib.sha256(("\n".join(sorted(freeze.splitlines())) + "\n").encode()).hexdigest())
    return dict(binding=binding, environment_sha256=canonical(binding), gpu=row)


def measurements(selected, base):
    """Descriptive raw measurements only; no scientific outcome analysis."""
    output = {}
    for s in selected:
        values = {}
        folder = ROOT / s["config"]["output"]["results_dir"] / s["run_id"]
        path = folder / "resource_metrics.csv"
        if path.exists():
            with path.open(newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            for key in ["epoch_duration_sec", "peak_gpu_memory_allocated_mb", "peak_gpu_memory_reserved_mb"]:
                values[key] = [float(r[key]) for r in rows]
        for path in (base / "workers" / s["run_id"]).glob("telemetry-*.jsonl"):
            for line in path.read_text(encoding="utf-8").splitlines():
                for row in json.loads(line)["gpu"]:
                    for key, index in [("gpu_utilization_percent", 6), ("temperature_c", 7), ("power_w", 8)]:
                        try:
                            values.setdefault(key, []).append(float(row[index]))
                        except ValueError:
                            pass  # Unsupported telemetry is missing, never fabricated as zero.
        stats = {k: dict(samples=len(v), minimum=min(v), maximum=max(v), mean=sum(v)/len(v))
                 for k, v in values.items() if v}
        if "epoch_duration_sec" in stats and stats["epoch_duration_sec"]["mean"] > 0:
            stats["training_epochs_per_hour"] = 3600 / stats["epoch_duration_sec"]["mean"]
        output[s["run_id"]] = stats
    return output


def capacity():
    import psutil
    resources = dict(available_ram_bytes=psutil.virtual_memory().available,
                     free_disk_bytes=__import__("shutil").disk_usage(ROOT).free)
    if resources["free_disk_bytes"] < 80 * 2**30:
        raise RuntimeError(f"Need >=80 GiB free disk for one worker: {resources}")
    return resources


def idle():
    row = server.smi(QUERY)[0]
    apps = server.smi("gpu_uuid,pid", "compute-apps")
    if apps or float(row[5]) < 6000 or float(row[6]) > 10:
        raise RuntimeError(f"GPU busy or less than 6000 MiB free; close competing work: {row}, {apps}")
    return row


@contextlib.contextmanager
def lock(path):
    """Kernel byte lock; persistent file, automatically released on process death."""
    import msvcrt
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a+b") as stream:
        if not path.stat().st_size:
            stream.write(b"0")
            stream.flush()
        stream.seek(0)
        try:
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError as error:
            raise RuntimeError(f"Active Windows deployment lock: {path}") from error
        try:
            yield
        finally:
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)


def gpu_lock():
    # Global across project copies and smoke/confirmatory namespaces on this account.
    return Path(tempfile.gettempdir()) / "deep-stage4-rtx4060.lock"


def approved(path, env, threads):
    a = read(path)
    expected = dict(approved=True, profile=PROFILE, cohort=COHORT, training_seeds=manage.SEEDS,
                    approved_tiers=list(manage.COUNTS), held_out_test_authorized=False,
                    source_sha256=manage.SOURCE, linux_package_manifest_sha256=manage.digest(manage.PACKAGE),
                    windows_package_manifest_sha256=manage.digest(MANIFEST),
                    environment_sha256=env["environment_sha256"], cpu_threads=threads,
                    assignment_sha256=canonical(specs()))
    if not a.get("review_id") or any(a.get(k) != v for k, v in expected.items()):
        raise ValueError("No matching explicit Windows review approval; training remains disabled")
    validate_smoke(a, env, threads)
    return a


def validate_smoke(a, env, threads):
    path = Path(a.get("smoke_report", ""))
    report = read(path)
    if (manage.digest(path) != a.get("smoke_report_sha256") or report.get("status") != "SMOKE_PASSED"
            or report.get("full_epoch") is not True
            or report.get("environment_sha256") != env["environment_sha256"]
            or report.get("windows_package_manifest_sha256") != manage.digest(MANIFEST)
            or report.get("threads") != threads
            or report.get("run_ids") != [s["run_id"] for s in smoke_specs(threads, report.get("full_epoch", False))]):
        raise ValueError("Approval requires matching successful configuration smoke evidence")


def identity(s):
    return dict(run_id=s["run_id"], config_hash=s["config_hash"], source_sha256=manage.SOURCE)


def completed(s):
    """Do not accept the trainer's status-only skip without complete evidence."""
    folder = ROOT / s["config"]["output"]["results_dir"] / s["run_id"]
    if not (folder / "status.json").exists():
        if any(folder.glob("*.json")):
            raise RuntimeError(f"Orphaned run evidence requires review: {folder}")
        return False
    meta = read(folder / "metadata.json")
    for k, v in identity(s).items():
        if meta.get(k) != v:
            raise ValueError("Immutable experiment identity mismatch")
    if read(folder / "status.json")["status"] != "completed":
        return False
    final = read(folder / "final_metrics.json")
    epochs = s["config"]["training"]["epochs"]
    with (folder / "epoch_metrics.csv").open(newline="", encoding="utf-8") as f:
        history = list(csv.DictReader(f))
    if ([int(r["epoch"]) for r in history] != list(range(1, epochs + 1))
            or final.get("metadata") != meta or final.get("run_id") != s["run_id"]
            or not meta.get("validation_only") or "test" in final
            or "best_val_checkpoint_test" in final or not meta["device"].startswith("cuda")
            or meta["matmul_allow_tf32"] or meta["cudnn_allow_tf32"]):
        raise ValueError("Completed-run validation failed")
    checkpoint(s, expected_epoch=epochs)
    return True


def checkpoint(s, expected_epoch=None):
    import torch
    p = ROOT / s["config"]["output"]["checkpoints_dir"] / s["run_id"] / "latest.pt"
    payload = torch.load(p, map_location="cpu", weights_only=False)
    checkpoint_identity = {k: v for k, v in identity(s).items() if k != "run_id"}
    if (payload.get("run_identity") != checkpoint_identity or not 1 <= payload["epoch"] <= s["config"]["training"]["epochs"]
            or (expected_epoch is not None and payload["epoch"] != expected_epoch)
            or any(k not in payload for k in ["rng_states", "data_rng_states", "optimizer_state_dict",
                                              "scheduler_state_dict", "compressor_state_dict", "history"])):
        raise ValueError("Checkpoint identity/state mismatch")
    return payload["epoch"]


def junction(link, target):
    if not link.exists():
        subprocess.run(["cmd.exe", "/c", "mklink", "/J", str(link), str(target)], check=True,
                       capture_output=True, text=True)
    if link.resolve() != target.resolve():
        raise ValueError(f"Worker junction target differs: {link}")


class ChildJob:
    """Windows Job Object: an orphan cannot keep training after launcher death."""
    def __init__(self, process):
        from ctypes import wintypes as w
        self.api = ctypes.WinDLL("kernel32", use_last_error=True)
        self.api.CreateJobObjectW.restype = w.HANDLE
        self.api.CreateJobObjectW.argtypes = [ctypes.c_void_p, w.LPCWSTR]
        self.api.SetInformationJobObject.argtypes = [w.HANDLE, ctypes.c_int, ctypes.c_void_p, w.DWORD]
        self.api.AssignProcessToJobObject.argtypes = [w.HANDLE, w.HANDLE]
        self.api.CloseHandle.argtypes = [w.HANDLE]
        class IO(ctypes.Structure):
            _fields_ = [(n, ctypes.c_ulonglong) for n in ["ro", "wo", "oo", "rt", "wt", "ot"]]
        class Basic(ctypes.Structure):
            _fields_ = [("process_time", ctypes.c_longlong), ("job_time", ctypes.c_longlong),
                        ("flags", w.DWORD), ("min_working", ctypes.c_size_t), ("max_working", ctypes.c_size_t),
                        ("active", w.DWORD), ("affinity", ctypes.c_size_t), ("priority", w.DWORD), ("schedule", w.DWORD)]
        class Extended(ctypes.Structure):
            _fields_ = [("basic", Basic), ("io", IO), ("process_memory", ctypes.c_size_t),
                        ("job_memory", ctypes.c_size_t), ("peak_process", ctypes.c_size_t), ("peak_job", ctypes.c_size_t)]
        self.handle = self.api.CreateJobObjectW(None, None)
        limits = Extended()
        limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not self.handle or not self.api.SetInformationJobObject(self.handle, 9, ctypes.byref(limits), ctypes.sizeof(limits)):
            self.close()
            raise ctypes.WinError(ctypes.get_last_error())
        if not self.api.AssignProcessToJobObject(self.handle, w.HANDLE(int(process._handle))):
            self.close()
            raise ctypes.WinError(ctypes.get_last_error())

    def close(self):
        if self.handle:
            self.api.CloseHandle(self.handle)
            self.handle = None


def dispatch(s, base, env_info, approval, resume, threads, stop):
    work = base / "workers" / s["run_id"]
    work.mkdir(parents=True, exist_ok=True)
    for name in ["data", "results", "checkpoints"]:
        (ROOT / name).mkdir(exist_ok=True)
        junction(work / name, ROOT / name)
    stamp = str(time.time_ns())
    receipt = work / f"attempt-{stamp}.json"
    gate = work / f"gate-{stamp}"
    manage.write_new(receipt, dict(spec=s, resume=resume, threads=threads, approval=approval,
        approval_sha256=manage.digest(approval) if approval else None,
        environment_sha256=env_info["environment_sha256"], stop=str(stop), gate=str(gate),
        windows_package_manifest_sha256=manage.digest(MANIFEST)))
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="0", CUBLAS_WORKSPACE_CONFIG=":4096:8",
               PYTHONHASHSEED=str(s["config"]["training"]["seed"]), OMP_NUM_THREADS=str(threads),
               MKL_NUM_THREADS=str(threads), OPENBLAS_NUM_THREADS=str(threads), NUMEXPR_NUM_THREADS=str(threads))
    started = time.time()
    with (work / f"process-{stamp}.log").open("x", encoding="utf-8") as log:
        child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), "execute", str(receipt)],
            cwd=work, env=env, stdout=log, stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        job = None
        interrupted = False
        try:
            job = ChildJob(child)
            gate.touch(exist_ok=False)  # Worker cannot allocate before assignment to Job Object.
            with (work / f"telemetry-{stamp}.jsonl").open("x", encoding="utf-8") as telemetry:
                while child.poll() is None:
                    try:
                        telemetry.write(json.dumps(dict(utc=time.time(), pid=child.pid, columns=QUERY,
                                                        gpu=server.smi(QUERY))) + "\n")
                        telemetry.flush()
                        child.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        pass
                    except KeyboardInterrupt:
                        interrupted = True
                        stop.touch(exist_ok=True)
                        print("Stop requested; waiting for completed-epoch checkpoint. Do not close this window.", flush=True)
            code = child.wait()
        except BaseException:
            # Job cleanup kills only this child; latest completed checkpoint stays atomic.
            if job is None and child.poll() is None:
                child.terminate()
            raise
        finally:
            if job:
                job.close()
            child.wait()
            manage.write_new(work / f"exit-{stamp}.json", dict(run_id=s["run_id"], returncode=child.returncode,
                started=started, ended=time.time(), pid=child.pid, interrupted=interrupted, stop_requested=stop.exists()))
    if stop.exists():
        raise KeyboardInterrupt("Stopped safely; preserve evidence and use launch --resume")
    if code:
        raise RuntimeError(f"Worker failed ({code}): {s['run_id']}; stop matrix, inspect {work}. No settings reduced.")
    if not completed(s):
        raise RuntimeError("Worker exited without validated completion")


def execute(receipt):
    p = read(receipt)
    # A receipt is single-use. Resumption creates a fresh immutable attempt receipt.
    with Path(str(receipt) + ".consumed").open("x", encoding="utf-8") as stream:
        stream.write(str(os.getpid()))
    # Wait for parent Job Object ownership. A failed launcher cannot leave a trainer running.
    for _ in range(600):
        if Path(p["gate"]).exists():
            break
        time.sleep(.1)
    else:
        raise RuntimeError("Launcher did not release worker gate")
    check_package()
    if p["windows_package_manifest_sha256"] != manage.digest(MANIFEST):
        raise ValueError("Worker package changed")
    e = environment()
    if e["environment_sha256"] != p["environment_sha256"]:
        raise ValueError("Worker environment changed")
    s = p["spec"]
    worker_cwd = Path.cwd()
    try:
        os.chdir(ROOT)
        if p["approval"]:
            if manage.digest(p["approval"]) != p["approval_sha256"]:
                raise ValueError("Approval changed after worker dispatch")
            approved(p["approval"], e, p["threads"])
            expected = specs()
        else:
            expected = smoke_specs(p["threads"], "-full/" in s["config"]["output"]["results_dir"])
        if s not in expected:
            raise ValueError("Worker experiment outside immutable assignment")
    finally:
        os.chdir(worker_cwd)
    import torch
    torch.set_num_threads(p["threads"])
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    # Preserve the trainer's deterministic policy including its warn_only semantics.
    done = threading.Event()
    def watch():
        while not done.wait(.2):
            if Path(p["stop"]).exists():
                __import__("_thread").interrupt_main()
                return
    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    signal.signal(signal.SIGBREAK, lambda *_: __import__("_thread").interrupt_main())
    from src.training.trainer import run_single_experiment
    try:
        result = run_single_experiment(s["config"], s["run_id"], resume=p["resume"])
        if result.get("status", "completed") != "completed":
            raise RuntimeError(f"Worker incomplete: {result}")
    finally:
        done.set()


def preflight(output):
    report = dict(status="PREFLIGHT_FAILED", training_authorized=False, held_out_test_authorized=False)
    try:
        check_package()
        report.update(environment())
        report["capacity"] = capacity()
        report["idle_gpu"] = idle()
        server.verify_data()
        subprocess.run([sys.executable, "-m", "pip", "check"], check=True, timeout=120)
        with lock(gpu_lock()):
            with lock(ROOT / "logs/stage4/windows_preflight.lock"):
                pass
        report.update(status="PREFLIGHT_PASSED", assignment_sha256=canonical(specs()), runs=145, epochs=14500)
    except Exception:
        report["error"] = traceback.format_exc()
        raise
    finally:
        manage.write_new(output, report)


def launch(args, smoke=False):
    check_package()
    e = environment()
    approval = None if smoke else str(Path(args.approval).resolve())
    if not smoke:
        approved(approval, e, args.threads)
    base = SMOKE / f"t{args.threads}-{'full' if args.full_epoch else 'capacity'}" if smoke else BASE
    with lock(gpu_lock()), lock(base / "launcher.lock"):
        capacity()
        idle()
        server.verify_data()
        selected = smoke_specs(args.threads, args.full_epoch) if smoke else specs()
        plan = dict(profile=PROFILE, environment_sha256=e["environment_sha256"], threads=args.threads,
                    windows_package_manifest_sha256=manage.digest(MANIFEST), runs=selected)
        server.assignment(base / "assignment.json", plan)
        stop = base / "STOP"
        if stop.exists():
            raise RuntimeError(f"Stop request exists: {stop}; review previous exit evidence before removing it")
        report = dict(status="SMOKE_FAILED" if smoke else "EXECUTION_FAILED", **e,
                      windows_package_manifest_sha256=manage.digest(MANIFEST), threads=args.threads,
                      full_epoch=args.full_epoch, run_ids=[s["run_id"] for s in selected],
                      nonconfirmatory=smoke, started=time.time(), approval=read(approval) if approval else None)
        try:
            for s in selected:
                if stop.exists():
                    raise KeyboardInterrupt("Stop request present")
                if completed(s):
                    print(f"Validated completed run, skipping: {s['run_id']}", flush=True)
                    continue
                folder = ROOT / s["config"]["output"]["results_dir"] / s["run_id"]
                if (folder / "status.json").exists():
                    if not args.resume:
                        raise ValueError("Incomplete experiment requires explicit --resume")
                    checkpoint(s)
                capacity()
                idle()
                print(f"Starting isolated {'NONCONFIRMATORY' if smoke else 'APPROVED'} worker: {s['run_id']}", flush=True)
                dispatch(s, base, e, approval, args.resume, args.threads, stop)
            report["status"] = "SMOKE_PASSED" if smoke else "MATRIX_COMPLETED"
        except BaseException:
            report["error"] = traceback.format_exc()
            raise
        finally:
            report["ended"] = time.time()
            try:
                report["measurements"] = measurements(selected, base)
            except Exception:
                report["measurement_error"] = traceback.format_exc()
            report["measurement_scope"] = "Trainer training intervals; telemetry spans all attempts including startup, diagnostics and validation. Not a sustained thermal certification."
            manage.write_new(base / f"report-{time.time_ns()}.json", report)


def export(output):
    files = set()
    for folder in [BASE, SMOKE, ROOT / f"checkpoints/stage4/{COHORT}",
                   ROOT / "checkpoints/stage4/windows4060_nonconfirmatory", ROOT / "logs/stage4/windows_verification"]:
        for directory, dirs, names in os.walk(folder, followlinks=False):
            # Junctions are reparse points, not necessarily symbolic links on Windows.
            dirs[:] = [d for d in dirs if not (Path(directory) / d).is_junction()
                       and not (Path(directory) / d).is_symlink()]
            files.update(Path(directory) / n for n in names if not n.endswith(".lock"))
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as z:
        hashes = {}
        for p in sorted(files):
            name = p.relative_to(ROOT).as_posix()
            hashes[name] = dict(sha256=manage.digest(p), size_bytes=p.stat().st_size)
            z.write(p, name)
        z.writestr("WINDOWS_RAW_EVIDENCE_SHA256.json", json.dumps(hashes, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("preflight")
    p.add_argument("--output", required=True)
    sub.add_parser("check")
    sub.add_parser("probe", help=argparse.SUPPRESS)
    sub.add_parser("plan")
    for name in ["launch", "smoke"]:
        p = sub.add_parser(name)
        p.add_argument("--threads", type=int, choices=[1, 2, 4], default=1)
        p.add_argument("--resume", action="store_true")
        if name == "launch":
            p.add_argument("--approval", required=True)
            p.set_defaults(full_epoch=False)
        else:
            p.add_argument("--full-epoch", action="store_true")
    p = sub.add_parser("execute")
    p.add_argument("receipt")
    sub.add_parser("stop")
    sub.add_parser("status")
    p = sub.add_parser("export")
    p.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "probe":
        print(json.dumps(probe_environment()))
        return
    if args.command == "execute":
        execute(args.receipt)
        return
    os.chdir(ROOT)
    if args.command == "preflight":
        preflight(args.output)
    elif args.command == "check":
        check_package()
        print("Linux and Windows package hashes and frozen source verified.")
    elif args.command == "plan":
        print(json.dumps(dict(status="NOT_AUTHORIZED", cohort=COHORT, runs=specs(), assignment_sha256=canonical(specs())), indent=2))
    elif args.command in {"smoke", "launch"}:
        launch(args, smoke=args.command == "smoke")
    elif args.command == "stop":
        BASE.mkdir(parents=True, exist_ok=True)
        (BASE / "STOP").touch(exist_ok=True)
        print("Stop requested; active worker finishes its epoch and saves latest.pt.")
    elif args.command == "status":
        for s in specs():
            p = ROOT / s["config"]["output"]["results_dir"] / s["run_id"] / "status.json"
            print(s["run_id"], read(p)["status"] if p.exists() else "not_started")
    elif args.command == "export":
        with lock(gpu_lock()):
            export(args.output)


if __name__ == "__main__":
    main()
