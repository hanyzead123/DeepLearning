"""Safety tests; synthetic/mocked execution, no research training."""
import json
import subprocess
import sys
from types import SimpleNamespace
import pytest
from deployment.stage4 import manage, server

@pytest.mark.parametrize("value", ["", "0,0", "-1", "0,1,2,3,4", "GPU-other", "0;1"])
def test_gpu_ids_rejected(value):
    with pytest.raises(ValueError):
        server.gpu_ids(value)

def test_allocated_ids():
    assert server.gpu_ids("1,3") == ["1", "3"]

@pytest.mark.parametrize("jobs", [1, 2, 3, 4])
def test_balanced_assignment_exact_membership(jobs):
    specs = manage.expand(list(manage.COUNTS), "test_only")
    bins = server.schedule(specs, jobs)
    flat = [s["run_id"] for b in bins for s in b]
    assert len(flat) == len(set(flat)) == 145
    assert set(flat) == {s["run_id"] for s in specs}
    assert bins == server.schedule(specs, jobs)
    loads = [sum(map(server.cost, b)) for b in bins]
    assert max(loads) - min(loads) <= max(map(server.cost, specs)) + 1e-9

@pytest.mark.parametrize("heldout", [True, None])
def test_heldout_approval_rejected(tmp_path, heldout):
    approval = dict(approved=True, review_id="fixture", source_sha256=manage.SOURCE,
        package_manifest_sha256=manage.digest(manage.PACKAGE), cohort="test_only",
        training_seeds=manage.SEEDS, approved_tiers=list(manage.COUNTS), held_out_test_authorized=heldout)
    path = tmp_path / "approval.json"
    path.write_text(json.dumps(approval))
    with pytest.raises(ValueError, match="No matching"):
        manage.approved(path, ["a_core"], "test_only")

def test_busy_gpu_rejected(monkeypatch):
    row = ["1", "GPU-fixture", "NVIDIA RTX A4000", "570.181", "16384", "16000", "0"]
    monkeypatch.setattr(server, "smi", lambda query, kind="gpu": [row] if kind == "gpu" else [["GPU-fixture", "123"]])
    with pytest.raises(RuntimeError, match="already has"):
        server.hardware(["1"])

def test_missing_raw_fails_before_training(tmp_path, monkeypatch):
    monkeypatch.setattr(server, "ROOT", tmp_path)
    path = tmp_path / "deployment/stage4/RAW_TRAIN_MANIFEST.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(dict(files=[dict(path="missing", sha256="bad")], required_manifests=[])))
    with pytest.raises(RuntimeError, match="Missing/corrupt"):
        server.verify_data()

@pytest.mark.skipif(sys.platform != "linux", reason="fcntl requires Linux")
def test_duplicate_lock_and_release(tmp_path):
    path = tmp_path / "run.flock"
    held = server.locks([path])
    try:
        with pytest.raises(RuntimeError, match="Active"):
            server.locks([path])
    finally:
        for stream in held: stream.close()
    held = server.locks([path])
    for stream in held: stream.close()

def test_launcher_rejects_disabled_approval_subprocess():
    result = subprocess.run([sys.executable, str(server.ROOT / "deployment/stage4/server.py"), "launch",
        "--gpus", "0", "--cohort", "test_only", "--approval",
        str(server.ROOT / "deployment/stage4/approval.template.json")], capture_output=True, text=True)
    assert result.returncode != 0
    assert "No matching explicit review approval" in result.stderr

def test_templates_stay_disabled():
    for name in ["approval.template.json", "heldout_release.template.json"]:
        row = json.loads((server.ROOT / "deployment/stage4" / name).read_text())
        assert row.get("approved", False) is False

@pytest.mark.skipif(sys.platform != "linux", reason="worker filesystem/locks require Linux")
@pytest.mark.parametrize("exit_code", [0, 7])
def test_isolated_worker_dispatch_records_success_or_failure(tmp_path, monkeypatch, exit_code):
    # Real directory/link/log/receipt operations, synthetic child, no trainer import.
    monkeypatch.setattr(server, "ROOT", tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    monkeypatch.setattr(manage, "check_package", lambda: None)
    monkeypatch.setattr(manage, "approved", lambda *a: None)
    monkeypatch.setattr(manage, "digest", lambda *a: "fixture")
    monkeypatch.setattr(server, "host_check", lambda: None)
    monkeypatch.setattr(server, "environment_approval", lambda *a: None)
    monkeypatch.setattr(server, "verify_data", lambda: None)
    monkeypatch.setattr(server, "capacity", lambda *a: None)
    monkeypatch.setattr(server, "hardware", lambda *a: [["2", "GPU-fixture"]])
    monkeypatch.setattr(server, "locks", lambda *a: [])
    spec = dict(run_id="fixture_run", tier="a_core", config=dict(compression=dict(method="dense"),training=dict(seed=314159)))
    monkeypatch.setattr(manage, "expand", lambda *a: [spec])
    seen = []
    class Child:
        def __init__(self, command, **kwargs):
            seen.append(kwargs)
        def wait(self): return exit_code
    monkeypatch.setattr(server.subprocess, "Popen", Child)
    args = SimpleNamespace(approval=tmp_path/"approval.json",tiers=["a_core"],cohort="fixture",shards=1,
        shard_index=0,output=tmp_path/"plan.json",resume=False)
    if exit_code:
        with pytest.raises(RuntimeError, match="Worker failed"):
            server.run_worker(args)
    else:
        server.run_worker(args)
    work = tmp_path/"results/stage4/fixture/workers/fixture_run"
    assert (work/"data").is_symlink()
    assert seen[0]["env"]["OMP_NUM_THREADS"] == "1"
    assert seen[0]["cwd"] == work
    receipts = list(work.glob("exit-*.json"))
    assert len(receipts) == 1
    assert json.loads(receipts[0].read_text())["returncode"] == exit_code
