"""Additive Stage 4 Windows concurrency pilot. NONCONFIRMATORY ONLY.

No production training/approval path. Does not change the original Windows
launcher, source, configs, package manifests, or existing evidence.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
import traceback

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = Path(__file__).resolve()
sys.path.insert(0, str(ROOT))
from deployment.stage4 import windows as win, manage, server

PILOT = ROOT / "results/stage4/windows4060_nonconfirmatory/parallel-pilot"
THREADS = 2
EPOCHS = 5
CASES = {
    "r20": ("cifar10_ir100_resnet20_s4_a_dense_r1_s314159",
            "cifar10_ir100_resnet20_s4_b_msgc_score_r0.01_s314159",
            "cifar10_ir100_resnet20_s4_a_topk_ef_r0.01_s314159",
            "cifar10_ir10_resnet20_s4_d_topk_ef_r0.01_s314159"),
    "r18": ("cifar10_ir100_resnet18_s4_h_dense_r1_s314159",
            "cifar10_ir100_resnet18_s4_h_msgc_r0.01_s314159",
            "cifar10_ir100_resnet18_s4_h_topk_r0.01_s314159",
            "cifar10_ir100_resnet18_s4_h_topk_ef_r0.01_s314159"),
}
LIMITS = {"r20": 4, "r18": 2}


def folder(session, model, jobs):
    if not re.fullmatch(r"session-\d{16,22}", session):
        raise ValueError("Invalid pilot session")
    if model not in CASES or type(jobs) is not int or not 1 <= jobs <= LIMITS[model]:
        raise ValueError("Invalid pilot model or concurrency")
    return PILOT / session / f"{model}-p{jobs}"


def selected_specs(session, model, jobs):
    base = folder(session, model, jobs)
    originals = {s["run_id"]: s for s in win.specs()}
    result = []
    for key in CASES[model]:
        s = copy.deepcopy(originals[key])
        cfg = s["config"]
        cfg["experiment"].update(stage="windows4060_nonconfirmatory_parallel_pilot",
                                 is_smoke_test=True)
        cfg["training"]["epochs"] = EPOCHS
        cfg["output"] = {"results_dir": (base / "runs").relative_to(ROOT).as_posix(),
                         "checkpoints_dir": (ROOT / "checkpoints/stage4/windows4060_nonconfirmatory/parallel-pilot"
                                             / session / base.name).relative_to(ROOT).as_posix()}
        s["run_id"] = "NONCONFIRM_PARALLEL_" + key
        from src.utils.reproducibility import compute_config_hash
        s["config_hash"] = compute_config_hash(cfg)
        if (not cfg["evaluation"]["validation_only"] or cfg["dataset"]["download"]
                or cfg["training"]["batch_size"] != 128
                or cfg["training"].get("device", "cuda") != "cuda"
                or any(k.startswith("subset_") for k in cfg["dataset"])):
            raise ValueError("Pilot protocol guard failed")
        result.append(s)
    return json.loads(json.dumps(result))


def read_resources():
    import psutil
    row = server.smi(win.QUERY)[0]
    return {"utc": time.time(), "available_ram_mib": psutil.virtual_memory().available / 2**20,
            "gpu_free_mib": float(row[5]), "gpu_total_mib": float(row[4]),
            "gpu_util_percent": float(row[6]), "temperature_c": float(row[7]), "gpu": row}


def admission(model, jobs, r):
    # Provisional, deliberately conservative estimates; allocator peaks alone
    # omit CUDA contexts and WDDM memory. Never pad allocations to use VRAM.
    per_gpu_mib = 1400 if model == "r20" else 3300
    min_gpu = 768 + jobs * per_gpu_mib
    min_ram = 1536 + jobs * 1536
    if r["gpu_free_mib"] < min_gpu or r["available_ram_mib"] < min_ram:
        raise RuntimeError(f"Pilot admission requires {min_gpu} MiB free VRAM and "
                           f"{min_ram} MiB available RAM; observed {r}. Close other apps or use fewer jobs.")


def pressure(r):
    return (r["gpu_free_mib"] < 512 or r["available_ram_mib"] < 1024
            or r["temperature_c"] >= 85)


def worker_env(s):
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="0", CUBLAS_WORKSPACE_CONFIG=":4096:8",
               PYTHONHASHSEED=str(s["config"]["training"]["seed"]),
               OMP_NUM_THREADS=str(THREADS), MKL_NUM_THREADS=str(THREADS),
               OPENBLAS_NUM_THREADS=str(THREADS), NUMEXPR_NUM_THREADS=str(THREADS),
               PYTHONUNBUFFERED="1")
    return env


def worker(receipt):
    # This entry point can only execute one of the fixed five-epoch pilot specs.
    p = win.read(receipt)
    base = folder(p["session"], p["model"], p["jobs"])
    s = p["spec"]
    work = base / "workers" / s["run_id"]
    if (Path(receipt).resolve() != (work / "receipt.json").resolve()
            or Path.cwd().resolve() != work.resolve()):
        raise ValueError("Pilot receipt path or working directory mismatch")
    with (work / "receipt.consumed").open("x", encoding="utf-8") as f:
        f.write(str(os.getpid()))
    gate = work / "gate"
    stop = base / "STOP"
    for _ in range(600):
        if stop.exists():
            raise RuntimeError("Pilot stopped before worker release")
        if gate.exists():
            break
        time.sleep(.1)
    else:
        raise RuntimeError("Pilot worker release gate timed out")
    win.check_package()
    if (manage.digest(SCRIPT) != p["pilot_sha256"]
            or manage.digest(win.MANIFEST) != p["windows_manifest_sha256"]):
        raise ValueError("Pilot or original package changed")
    old = Path.cwd()
    try:
        os.chdir(ROOT)
        expected = selected_specs(p["session"], p["model"], p["jobs"])
    finally:
        os.chdir(old)
    if s not in expected:
        raise ValueError("Worker is outside fixed NONCONFIRMATORY pilot assignment")
    if stop.exists():
        raise RuntimeError("Pilot stopped before CUDA initialization")
    import torch
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    # Same verified environment binding as the original Windows launcher;
    # run in this worker to avoid extra concurrent probe CUDA contexts.
    e = win.probe_environment()
    if e["environment_sha256"] != p["environment_sha256"]:
        raise ValueError("Pilot worker environment differs from parent")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    from src.training.trainer import run_single_experiment
    done = threading.Event()
    def watch():
        while not done.wait(.2):
            if stop.exists():
                __import__("_thread").interrupt_main()
                return
    signal.signal(signal.SIGBREAK, lambda *_: __import__("_thread").interrupt_main())
    threading.Thread(target=watch, daemon=True).start()
    try:
        if stop.exists():
            raise RuntimeError("Pilot stopped before training")
        result = run_single_experiment(s["config"], s["run_id"], resume=False)
        if result.get("status", "completed") != "completed":
            raise RuntimeError("Pilot worker did not complete")
    finally:
        done.set()


def start_child(s, base, plan):
    work = base / "workers" / s["run_id"]
    work.mkdir(parents=True, exist_ok=False)
    for name in ("data", "results", "checkpoints"):
        (ROOT / name).mkdir(exist_ok=True)
        win.junction(work / name, ROOT / name)
    receipt = work / "receipt.json"
    manage.write_new(receipt, {**{k: plan[k] for k in (
        "session", "model", "jobs", "environment_sha256", "pilot_sha256", "windows_manifest_sha256")}, "spec": s})
    log = (work / "process.log").open("x", encoding="utf-8")
    child, job = None, None
    try:
        child = subprocess.Popen([sys.executable, str(SCRIPT), "worker", str(receipt)],
                                 cwd=work, env=worker_env(s), stdout=log,
                                 stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
        job = win.ChildJob(child)
        return dict(spec=s, work=work, child=child, job=job, log=log, started=time.time())
    except BaseException:
        if job is not None:
            job.close()
        if child is not None:
            if child.poll() is None:
                child.terminate()
            child.wait(timeout=30)
        log.close()
        raise


def close_child(item):
    child = item["child"]
    try:
        item["job"].close()
        child.wait(timeout=30)
    finally:
        item["log"].close()
    manage.write_new(item["work"] / "exit.json", dict(pid=child.pid, returncode=child.returncode,
                      started=item["started"], ended=time.time()))


def run_wave(wave, base, plan, telemetry):
    active = []
    stop = base / "STOP"
    reason = None
    pressure_count = 0
    stop_started = None
    try:
        for s in wave:
            active.append(start_child(s, base, plan))
        for item in active:
            (item["work"] / "gate").touch(exist_ok=False)
        print("Started:", ", ".join(i["spec"]["run_id"] for i in active), flush=True)
        while any(i["child"].poll() is None for i in active):
            if stop.exists():
                stop_started = stop_started or time.monotonic()
                if time.monotonic() - stop_started > 180:
                    raise RuntimeError("Pilot stop grace period expired; closing owned jobs and preserving last checkpoints")
            try:
                r = read_resources()
                telemetry.write(json.dumps({**r, "worker_pids": [i["child"].pid for i in active
                                        if i["child"].poll() is None]}) + "\n")
                telemetry.flush()
                pressure_count = pressure_count + 1 if pressure(r) else 0
                if any(i["child"].poll() not in (None, 0) for i in active):
                    reason = reason or "A pilot worker failed"
                if pressure_count >= 2:
                    reason = reason or "Sustained pilot resource/temperature pressure"
                if stop.exists():
                    reason = reason or "Operator requested stop"
                if reason and not stop.exists():
                    stop.touch(exist_ok=True)
                    print(reason + "; waiting for active workers to exit.", flush=True)
                time.sleep(2)
            except KeyboardInterrupt:
                reason = reason or "Keyboard interrupt"
                stop.touch(exist_ok=True)
                print("Stop requested; waiting for worker checkpoints/exits.", flush=True)
            except Exception as exc:
                reason = reason or f"Telemetry failed: {exc}"
                stop.touch(exist_ok=True)
                time.sleep(2)
        if stop.exists() or reason or any(i["child"].returncode != 0 for i in active):
            raise RuntimeError(reason or "Pilot failed/stopped; review process.log and exit.json")
    finally:
        # On unexpected launcher failure the owned jobs are closed; no unrelated
        # Python/CUDA processes are terminated. Preserve all pilot evidence.
        cleanup_errors = []
        for item in active:
            try:
                close_child(item)
            except BaseException as exc:
                cleanup_errors.append(str(exc))
        if cleanup_errors:
            raise RuntimeError(f"Pilot owned-job cleanup errors: {cleanup_errors}")
    for s in wave:
        if not win.completed(s):
            raise RuntimeError("Pilot worker exited without validated completion")


def compare_checkpoint(reference, candidate):
    import torch
    def tensors(s):
        p = ROOT / s["config"]["output"]["checkpoints_dir"] / s["run_id"] / "latest.pt"
        return torch.load(p, map_location="cpu", weights_only=False)["model_state_dict"]
    a, b = tensors(reference), tensors(candidate)
    if a.keys() != b.keys():
        raise ValueError("Model state keys differ")
    max_abs = 0.0
    exact = True
    for k in a:
        if a[k].shape != b[k].shape or a[k].dtype != b[k].dtype:
            raise ValueError("Model tensor shape/dtype differs")
        exact = exact and torch.equal(a[k], b[k])
        if a[k].numel():
            diff = (a[k].to(torch.float64) - b[k].to(torch.float64)).abs().max().item()
            if not __import__("math").isfinite(diff):
                raise ValueError("Nonfinite checkpoint comparison")
            max_abs = max(max_abs, diff)
    return {"run_id": reference["run_id"], "exact_model_state": exact, "max_abs_difference": max_abs}


def run_case(session, model, jobs, environment):
    base = folder(session, model, jobs)
    base.mkdir(parents=True, exist_ok=False)
    specs = selected_specs(session, model, jobs)
    plan = dict(session=session, model=model, jobs=jobs, cpu_threads=THREADS,
                pilot_sha256=manage.digest(SCRIPT), windows_manifest_sha256=manage.digest(win.MANIFEST),
                environment_sha256=environment["environment_sha256"], runs=specs,
                nonconfirmatory=True, training_authorized=False, held_out_test_authorized=False)
    manage.write_new(base / "assignment.json", plan)
    report = {"status": "FAILED", "model": model, "jobs": jobs, "epochs_per_run": EPOCHS,
              "runs": len(specs), "cpu_threads": THREADS, "path": str(base),
              "nonconfirmatory": True, "training_authorized": False}
    started = None
    try:
        win.capacity()
        win.idle()
        admission(model, jobs, read_resources())
        print(f"\n=== {model}, {jobs} concurrent experiment(s), {len(specs)} x {EPOCHS} epochs ===", flush=True)
        with (base / "aggregate-telemetry.jsonl").open("x", encoding="utf-8") as telemetry:
            started = time.monotonic()
            for start in range(0, len(specs), jobs):
                run_wave(specs[start:start+jobs], base, plan, telemetry)
            elapsed = time.monotonic() - started
        report.update(status="PASSED", wall_seconds=elapsed,
                      aggregate_epochs_per_hour=len(specs)*EPOCHS*3600/elapsed)
        samples = [json.loads(line) for line in (base / "aggregate-telemetry.jsonl").read_text(encoding="utf-8").splitlines()]
        if samples:
            report.update(peak_observed_vram_used_mib=max(r["gpu_total_mib"]-r["gpu_free_mib"] for r in samples),
                          minimum_available_ram_mib=min(r["available_ram_mib"] for r in samples),
                          peak_temperature_c=max(r["temperature_c"] for r in samples),
                          mean_sampled_gpu_util_percent=sum(r["gpu_util_percent"] for r in samples)/len(samples))
        if jobs > 1:
            reference = selected_specs(session, model, 1)
            baseline = win.read(folder(session, model, 1) / "report.json")
            if baseline["status"] != "PASSED":
                raise RuntimeError("Missing successful sequential baseline")
            report["speedup_vs_sequential"] = baseline["wall_seconds"] / elapsed
            report["model_state_comparison"] = [compare_checkpoint(a, b) for a, b in zip(reference, specs)]
        print(json.dumps(report, indent=2), flush=True)
        return report
    except BaseException:
        report.update(status="FAILED", error=traceback.format_exc())
        print(report["error"], flush=True)
        raise
    finally:
        manage.write_new(base / "report.json", report)


def suite(model, max_jobs):
    os.chdir(ROOT)
    session = "session-" + str(time.time_ns())
    summary = {"session": session, "nonconfirmatory": True, "cases": []}
    with win.lock(win.gpu_lock()):
        win.check_package()
        win.capacity()
        win.idle()
        e = win.environment()
        server.verify_data()
        path = PILOT / session
        path.mkdir(parents=True, exist_ok=False)
        try:
            for name in (["r20", "r18"] if model == "all" else [model]):
                for jobs in range(1, min(max_jobs, LIMITS[name])+1):
                    summary["cases"].append(run_case(session, name, jobs, e))
            summary["status"] = "PASSED"
        except BaseException:
            summary.update(status="FAILED", error=traceback.format_exc())
            raise
        finally:
            manage.write_new(path / "summary.json", summary)
            print(f"\nPilot summary: {path / 'summary.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("run")
    p.add_argument("--model", choices=["r20", "r18", "all"], default="r20")
    p.add_argument("--max-jobs", type=int, choices=[1, 2, 3, 4], default=2)
    p = sub.add_parser("worker", help=argparse.SUPPRESS)
    p.add_argument("receipt")
    sub.add_parser("plan")
    a = parser.parse_args()
    if a.command == "worker":
        worker(Path(a.receipt))
    elif a.command == "plan":
        os.chdir(ROOT)
        print(json.dumps({m: [s["run_id"] for s in selected_specs("session-1000000000000000", m, 1)]
                          for m in CASES}, indent=2))
    else:
        suite(a.model, a.max_jobs)


if __name__ == "__main__":
    main()
