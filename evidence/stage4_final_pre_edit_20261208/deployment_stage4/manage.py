"""Stage 4 proposal/package manager. No training without explicit reviewed approval."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
SOURCE = "717070920cc0e6f7fce3e9e4f70cc79dc13b3ea7cc079062ef51949c9490a10e"
SEEDS = [314159, 271828, 161803, 141421, 173205]
COUNTS = {"a_core": 30, "b_msgc_controls": 20, "c_class_balanced": 10, "d_ir10": 15,
          "e_retention": 10, "f_permutation": 20, "g_cifar100": 20, "h_resnet18": 20}
PACKAGE = ROOT / "deployment/stage4/PACKAGE_MANIFEST.json"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_package():
    manifest = json.loads(PACKAGE.read_text(encoding="utf-8"))
    for row in manifest["files"]:
        p = ROOT / row["path"]
        if p.stat().st_size != row["size_bytes"] or digest(p) != row["sha256"]:
            raise ValueError(f"Package file mismatch: {row['path']}")
    h = hashlib.sha256()
    for p in sorted([*ROOT.glob("src/**/*.py"), *ROOT.glob("scripts/**/*.py")]):
        h.update(p.relative_to(ROOT).as_posix().encode())
        h.update(p.read_bytes())
    if h.hexdigest() != SOURCE:
        raise ValueError("Verified training source changed")
    return manifest


def write_new(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2, default=str)


def expand(tiers, cohort):
    from scripts.run_experiments import expand_experiment_suite
    from src.utils.config import load_config_with_defaults
    from src.utils.reproducibility import compute_config_hash
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", cohort):
        raise ValueError("Use a simple, unique cohort label")
    specs = []
    for tier in tiers:
        suite = load_config_with_defaults(ROOT / f"configs/stage4/{tier}.yaml")
        runs = expand_experiment_suite(suite)
        if len(runs) != COUNTS[tier]:
            raise ValueError(f"Wrong proposed run count: {tier}")
        for spec in runs:
            cfg = spec["config"]
            cfg["experiment"]["stage"] = f"stage4_confirmatory_{cohort}"
            cfg["output"] = {"results_dir": f"results/stage4/{cohort}/runs",
                             "checkpoints_dir": f"checkpoints/stage4/{cohort}"}
            tr = cfg["training"]
            if not (cfg["evaluation"]["validation_only"] is True
                    and tr["execution_path"] == "reference" and tr["batch_size"] == 128
                    and tr["lr"] == .1 and tr["epochs"] == 100 and tr["deterministic"]
                    and tr["num_workers"] == 0 and tr["seed"] in SEEDS
                    and cfg["dataset"]["data_seed"] == 42 and not cfg["dataset"]["download"]
                    and cfg["distributed"]["num_workers"] == 1
                    and not any(tr.get(k, False) for k in ["amp", "torch_compile", "gpu_resident_data", "gpu_augmentation"])
                    and not any(k.startswith("subset_") for k in cfg["dataset"])):
                raise ValueError(f"Primary protocol guard failed: {spec['run_id']}")
            if "s4_" not in spec["run_id"]:
                raise ValueError("Stage 4 ID isolation missing")
            spec.update(tier=tier, config_hash=compute_config_hash(cfg), source_sha256=SOURCE)
            specs.append(spec)
    if len({s["run_id"] for s in specs}) != len(specs):
        raise ValueError("Duplicate proposed run IDs")
    return specs


def approved(path, tiers, cohort):
    approval = json.loads(Path(path).read_text(encoding="utf-8"))
    if (approval.get("approved") is not True or not approval.get("review_id")
            or approval.get("source_sha256") != SOURCE
            or approval.get("package_manifest_sha256") != digest(PACKAGE)
            or approval.get("cohort") != cohort
            or approval.get("training_seeds") != SEEDS
            or not set(tiers).issubset(approval.get("approved_tiers", []))):
        raise ValueError("No matching explicit review approval; Stage 4 remains proposed")
    return approval


def run(args):
    import torch
    from src.training.trainer import run_single_experiment
    approved(args.approval, args.tiers, args.cohort)
    if args.shards < 1 or not 0 <= args.shard_index < args.shards:
        raise ValueError("Invalid independent-run shard")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required; no CPU fallback")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    specs = expand(args.tiers, args.cohort)
    selected = [s for i, s in enumerate(specs) if i % args.shards == args.shard_index]
    write_new(args.output, dict(status="execution_plan", cohort=args.cohort,
        shard_index=args.shard_index, shards=args.shards, source_sha256=SOURCE,
        package_manifest_sha256=digest(PACKAGE), cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        hostname=socket.gethostname(), runs=selected))
    for spec in selected:
        lock = ROOT / f"results/stage4/{args.cohort}/locks/{spec['run_id']}.lock"
        lock.parent.mkdir(parents=True, exist_ok=True)
        with lock.open("x", encoding="utf-8") as stream:
            json.dump(dict(pid=os.getpid(), host=socket.gethostname(), run_id=spec["run_id"]), stream)
        try:
            result = run_single_experiment(spec["config"], spec["run_id"], resume=args.resume)
            if result.get("status", "completed") != "completed":
                raise RuntimeError(f"Run did not complete: {spec['run_id']}: {result.get('status')}")
            meta_path = ROOT / spec["config"]["output"]["results_dir"] / spec["run_id"] / "metadata.json"
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta["matmul_allow_tf32"] or meta["cudnn_allow_tf32"] or not meta["validation_only"]:
                raise RuntimeError("Post-run precision/evaluation guard failure")
        finally:
            lock.unlink()
    print("All selected runs completed or were identity-validated completed skips.")


def environment(output):
    import platform
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA; check Linux wheel/driver/GPU assignment")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    x = torch.ones((32, 32), device="cuda", dtype=torch.float32, requires_grad=True)
    loss = (x @ x).square().mean()
    loss.backward()
    torch.cuda.synchronize()
    if not torch.isfinite(loss) or not torch.isfinite(x.grad).all():
        raise RuntimeError("CUDA FP32 forward/backward check failed")
    write_new(output, dict(status="passed_cuda_compatibility_check", source_sha256=SOURCE,
        platform=platform.platform(), python=platform.python_version(), torch=torch.__version__,
        torch_cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version(),
        gpu=torch.cuda.get_device_name(0), total_memory_bytes=torch.cuda.get_device_properties(0).total_memory,
        cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
        matmul_tf32=torch.backends.cuda.matmul.allow_tf32, cudnn_tf32=torch.backends.cudnn.allow_tf32,
        note="Compatibility check, not performance measurement or cross-platform bitwise guarantee."))


def data():
    from src.datasets.cifar import ensure_cifar_downloaded
    from src.datasets.long_tailed import load_manifest
    for dataset in ["cifar10", "cifar100"]:
        ensure_cifar_downloaded(dataset, data_root="data/raw")
    for name in ["cifar10_ir100_seed42", "cifar10_ir1_seed42_n11165", "cifar10_ir10_seed42",
                 "cifar10_ir100_seed42_perm101", "cifar100_ir100_seed42"]:
        loaded = load_manifest(Path("data/manifests") / name)
        if set(loaded["train_indices"]) & set(loaded["val_indices"]):
            raise ValueError(f"Split overlap: {name}")
        print(name, loaded["manifest"]["manifest_sha256"])
    print("Raw archives verified and frozen manifests reused. No manifests regenerated; no test evaluation.")


def package(output):
    manifest = check_package()
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for row in manifest["files"]:
            archive.write(ROOT / row["path"], row["path"])
        archive.write(PACKAGE, "deployment/stage4/PACKAGE_MANIFEST.json")


def export(output, cohort):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", cohort):
        raise ValueError("Invalid cohort")
    files = []
    for folder in [f"results/stage4/{cohort}", f"logs/stage4/{cohort}"]:
        files.extend(p for p in (ROOT / folder).rglob("*") if p.is_file() and p.suffix in
                     {".json", ".csv", ".yaml", ".log", ".txt", ".md"})
    checks = {}
    with zipfile.ZipFile(output, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for p in sorted(files):
            relative = p.relative_to(ROOT).as_posix()
            checks[relative] = dict(sha256=digest(p), size_bytes=p.stat().st_size)
            archive.write(p, relative)
        cp = {p.relative_to(ROOT).as_posix(): dict(sha256=digest(p), size_bytes=p.stat().st_size)
              for p in (ROOT / f"checkpoints/stage4/{cohort}").rglob("*.pt")}
        archive.writestr("SHA256_MANIFEST.json", json.dumps(dict(files=checks, checkpoints_not_embedded=cp,
            source_sha256=SOURCE, package_manifest_sha256=digest(PACKAGE),
            note="Raw cohort export; no held-out evaluation or automatic inferential analysis."), indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check")
    p = commands.add_parser("environment")
    p.add_argument("--output", required=True)
    commands.add_parser("prepare-data")
    for command in ["dry-run", "run"]:
        p = commands.add_parser(command)
        p.add_argument("--tiers", nargs="+", choices=list(COUNTS), required=True)
        p.add_argument("--cohort", required=True)
        p.add_argument("--output", required=True, help="New plan/manifest file")
        if command == "run":
            p.add_argument("--approval", required=True)
            p.add_argument("--resume", action="store_true")
            p.add_argument("--shards", type=int, default=1)
            p.add_argument("--shard-index", type=int, default=0)
    p = commands.add_parser("package")
    p.add_argument("--output", required=True)
    p = commands.add_parser("export")
    p.add_argument("--cohort", required=True)
    p.add_argument("--output", required=True)
    args = parser.parse_args()
    os.chdir(ROOT)
    check_package()
    if args.command == "check":
        print("Package hashes and verified training source match.")
    elif args.command == "dry-run":
        write_new(args.output, dict(status="PROPOSED_NOT_AUTHORIZED", cohort=args.cohort,
            source_sha256=SOURCE, package_manifest_sha256=digest(PACKAGE),
            runs=expand(args.tiers, args.cohort)))
    elif args.command == "run":
        run(args)
    elif args.command == "environment":
        environment(args.output)
    elif args.command == "prepare-data":
        data()
    elif args.command == "package":
        package(args.output)
    elif args.command == "export":
        export(args.output, args.cohort)


if __name__ == "__main__":
    main()
