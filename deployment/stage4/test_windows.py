"""Windows deployment controls: mocked workers and real OS isolation/locks, no research training."""
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import pytest
from deployment.stage4 import windows as win, manage, server


def test_full_assignment_and_protocol():
    runs = win.specs()
    assert len(runs) == len({s['run_id'] for s in runs}) == 145
    assert sum(s['config']['training']['epochs'] for s in runs) == 14500
    for tier, count in manage.COUNTS.items():
        subset = [s for s in runs if s['tier'] == tier]
        assert len(subset) == count
        assert {s['config']['training']['seed'] for s in subset} == set(manage.SEEDS)
    assert all(s['config']['evaluation']['validation_only'] for s in runs)
    assert all(s['config']['training'].get('device', 'cuda') == 'cuda' for s in runs)


def test_smoke_separate_covers_all_configurations():
    runs = win.smoke_specs()
    assert len(runs) == 29
    assert runs[0]['config']['model']['name'] == 'resnet18'
    assert runs[0]['config']['compression']['method'] == 'msgc'
    assert len([s for s in runs if s['config']['model']['name'] == 'resnet18']) == 4
    assert all(s['run_id'].startswith('NONCONFIRM_') and s['config']['experiment']['is_smoke_test'] for s in runs)
    assert all(s['config']['training']['batch_size'] == 128 for s in runs)
    assert all(s['config']['training']['diag_freq'] == 1 for s in runs)
    assert all('subset_train_size' not in s['config']['dataset'] for s in win.smoke_specs(full_epoch=True))


def approval_fixture():
    return dict(approved=True, review_id='test_only', profile=win.PROFILE, cohort=win.COHORT,
        training_seeds=manage.SEEDS, approved_tiers=list(manage.COUNTS), held_out_test_authorized=False,
        source_sha256=manage.SOURCE, linux_package_manifest_sha256=manage.digest(manage.PACKAGE),
        windows_package_manifest_sha256=manage.digest(win.MANIFEST), environment_sha256='fixture',
        cpu_threads=1, assignment_sha256=win.canonical(win.specs()))


@pytest.mark.parametrize('key,value', [('approved', False), ('held_out_test_authorized', True),
    ('held_out_test_authorized', None), ('environment_sha256', 'other'), ('cpu_threads', 4),
    ('assignment_sha256', 'changed'), ('windows_package_manifest_sha256', 'changed'),
    ('training_seeds', [42]), ('approved_tiers', ['a_core'])])
def test_approval_rejection(tmp_path, key, value):
    row = approval_fixture()
    row[key] = value
    path = tmp_path/'approval.json'
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match='explicit Windows review'):
        win.approved(path, dict(environment_sha256='fixture'), 1)


def test_approval_requires_smoke(tmp_path):
    path = tmp_path/'approval.json'
    path.write_text(json.dumps(approval_fixture()))
    with pytest.raises((OSError, ValueError)):
        win.approved(path, dict(environment_sha256='fixture'), 1)


def test_templates_disabled():
    assert win.read(win.ROOT/'deployment/stage4/windows.approval.template.json')['approved'] is False


def test_powershell51_utf8_bom_approval_reading(tmp_path):
    p = tmp_path/'approval.json'
    p.write_text('{"approved": false}', encoding='utf-8-sig')
    assert win.read(p)['approved'] is False


def test_package_integrity_and_tamper(tmp_path, monkeypatch):
    win.check_package()
    p = tmp_path/'manifest.json'
    manifest = win.read(win.MANIFEST)
    manifest['files'][0]['sha256'] = 'tampered'
    p.write_text(json.dumps(manifest))
    monkeypatch.setattr(win, 'MANIFEST', p)
    with pytest.raises(ValueError, match='Windows package file mismatch'):
        win.check_package()


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows kernel locks')
def test_duplicate_launcher_lock_release_and_child(tmp_path):
    path = tmp_path/'launcher.lock'
    code = 'from deployment.stage4.windows import lock; import sys\nwith lock(sys.argv[1]): print("acquired")'
    with win.lock(path):
        child = subprocess.run([sys.executable, '-c', code, str(path)], capture_output=True, text=True)
        assert child.returncode != 0 and 'Active Windows deployment lock' in child.stderr
    child = subprocess.run([sys.executable, '-c', code, str(path)], capture_output=True, text=True)
    assert child.returncode == 0


def test_assignment_is_immutable(tmp_path):
    p = tmp_path/'assignment.json'
    value = dict(runs=win.specs())
    server.assignment(p, value)
    server.assignment(p, value)
    changed = copy.deepcopy(value)
    changed['runs'][0]['config']['training']['lr'] = .01
    with pytest.raises(RuntimeError, match='assignment changed'):
        server.assignment(p, changed)
    assert win.read(p) == value


def test_capacity_rejects_low_ram(monkeypatch):
    import psutil
    monkeypatch.setattr(psutil, 'virtual_memory', lambda: SimpleNamespace(available=1024))
    with pytest.raises(RuntimeError, match='6 GiB'):
        win.capacity()


def test_gpu_busy_and_insufficient_vram(monkeypatch):
    row = ['0', 'GPU-fixture', 'RTX 4060 Laptop GPU', '621.47', '8188', '5000', '0']
    monkeypatch.setattr(server, 'smi', lambda q, kind='gpu': [row] if kind == 'gpu' else [])
    with pytest.raises(RuntimeError, match='6000 MiB'):
        win.idle()


@pytest.mark.parametrize('available,count,version', [(False, 1, '2.14.1+cu126'),
                                                   (True, 2, '2.14.1+cu126'), (True, 1, 'other')])
def test_cuda_environment_rejection(monkeypatch, available, count, version):
    import torch
    monkeypatch.setattr(win.platform, 'system', lambda: 'Windows')
    monkeypatch.setattr(win.platform, 'machine', lambda: 'AMD64')
    monkeypatch.setattr(sys, 'prefix', str(win.ROOT/'.venv'))
    monkeypatch.setattr(torch, '__version__', version)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: available)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: count)
    with pytest.raises(RuntimeError):
        win.probe_environment()


def test_checkpoint_identity_and_resume(tmp_path, monkeypatch):
    import torch
    monkeypatch.setattr(win, 'ROOT', tmp_path)
    s = win.specs()[0]
    p = tmp_path/s['config']['output']['checkpoints_dir']/s['run_id']/'latest.pt'
    p.parent.mkdir(parents=True)
    payload = dict(run_identity={k:v for k,v in win.identity(s).items() if k != 'run_id'}, epoch=7,
        rng_states={}, data_rng_states={}, optimizer_state_dict={}, scheduler_state_dict={},
        compressor_state_dict={}, history=[])
    torch.save(payload, p)
    assert win.checkpoint(s) == 7
    payload['run_identity']['config_hash'] = 'changed'
    torch.save(payload, p)
    with pytest.raises(ValueError, match='Checkpoint identity'):
        win.checkpoint(s)


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows process groups and Job Objects')
@pytest.mark.parametrize('exit_code', [0, 7])
def test_isolated_dispatch_and_failure(tmp_path, monkeypatch, exit_code):
    monkeypatch.setattr(win, 'ROOT', tmp_path)
    monkeypatch.setattr(win, 'junction', lambda *a: None)
    monkeypatch.setattr(win, 'completed', lambda *a: True)
    monkeypatch.setattr(win, 'ChildJob', lambda p: SimpleNamespace(close=lambda: None))
    seen = []
    class Child:
        pid = 123
        returncode = exit_code
        def __init__(self, command, **kwargs): seen.append((command, kwargs))
        def poll(self): return exit_code
        def wait(self, **kwargs): return exit_code
    monkeypatch.setattr(subprocess, 'Popen', Child)
    s = win.specs()[0]
    approval = tmp_path/'approval.json'
    approval.write_text('{}')
    if exit_code:
        with pytest.raises(RuntimeError, match='Worker failed'):
            win.dispatch(s, tmp_path/'work', dict(environment_sha256='fixture'), str(approval), True, 1, tmp_path/'STOP')
    else:
        win.dispatch(s, tmp_path/'work', dict(environment_sha256='fixture'), str(approval), True, 1, tmp_path/'STOP')
    assert seen[0][1]['creationflags'] == subprocess.CREATE_NEW_PROCESS_GROUP
    assert seen[0][1]['env']['CUBLAS_WORKSPACE_CONFIG'] == ':4096:8'
    assert seen[0][1]['cwd'] != win.ROOT
    receipts = list((tmp_path/'work').rglob('attempt-*.json'))
    assert len(receipts) == 1 and win.read(receipts[0])['resume'] is True
    assert win.read(next((tmp_path/'work').rglob('exit-*.json')))['returncode'] == exit_code


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows Job Object')
def test_real_job_kills_only_owned_child(tmp_path):
    marker = tmp_path/'finished'
    child = subprocess.Popen([sys.executable, '-c',
                             'import time,sys; from pathlib import Path; time.sleep(30); Path(sys.argv[1]).touch()', str(marker)],
                             creationflags=subprocess.CREATE_NEW_PROCESS_GROUP)
    try:
        job = win.ChildJob(child)
        job.close()
        child.wait(timeout=10)
        assert child.poll() is not None and not marker.exists()
    finally:
        if child.poll() is None:
            child.terminate()
            child.wait()


def test_preflight_failure_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(win, 'check_package', lambda: (_ for _ in ()).throw(ValueError('fixture')))
    p = tmp_path/'failure.json'
    with pytest.raises(ValueError):
        win.preflight(p)
    assert win.read(p)['status'] == 'PREFLIGHT_FAILED'


def test_direct_execute_cannot_bypass_matrix(tmp_path, monkeypatch):
    gate = tmp_path/'gate'
    gate.touch()
    p = tmp_path/'receipt.json'
    payload = dict(gate=str(gate), windows_package_manifest_sha256=manage.digest(win.MANIFEST),
        environment_sha256='fixture', approval=None, threads=1, spec=win.specs()[0])
    p.write_text(json.dumps(payload))
    monkeypatch.setattr(win, 'check_package', lambda: None)
    monkeypatch.setattr(win, 'environment', lambda: dict(environment_sha256='fixture'))
    with pytest.raises(ValueError, match='outside immutable assignment'):
        win.execute(p)


def test_matching_approval_and_full_smoke_required(tmp_path):
    report = tmp_path/'smoke.json'
    payload = dict(status='SMOKE_PASSED', full_epoch=True, threads=1, environment_sha256='fixture',
        windows_package_manifest_sha256=manage.digest(win.MANIFEST),
        run_ids=[s['run_id'] for s in win.smoke_specs(full_epoch=True)])
    report.write_text(json.dumps(payload))
    a = approval_fixture()
    a.update(smoke_report=str(report), smoke_report_sha256=manage.digest(report))
    p = tmp_path/'approval.json'
    p.write_text(json.dumps(a))
    assert win.approved(p, dict(environment_sha256='fixture'), 1)['approved'] is True
    payload['full_epoch'] = False
    report.write_text(json.dumps(payload))
    a['smoke_report_sha256'] = manage.digest(report)
    p.write_text(json.dumps(a))
    with pytest.raises(ValueError, match='smoke evidence'):
        win.approved(p, dict(environment_sha256='fixture'), 1)


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows junctions')
def test_real_junction_and_export_does_not_follow_it(tmp_path, monkeypatch):
    target = tmp_path/'outside'
    target.mkdir()
    (target/'secret.txt').write_text('outside export scope')
    base = tmp_path/'cohort'
    base.mkdir()
    win.junction(base/'data', target)
    (base/'receipt.json').write_text('{}')
    monkeypatch.setattr(win, 'ROOT', tmp_path)
    monkeypatch.setattr(win, 'BASE', base)
    monkeypatch.setattr(win, 'SMOKE', tmp_path/'smoke')
    output = tmp_path/'export.zip'
    win.export(output)
    import zipfile
    with zipfile.ZipFile(output) as archive:
        assert 'cohort/receipt.json' in archive.namelist()
        assert not any('secret' in n for n in archive.namelist())
    # Remove the junction itself, never its target, so pytest can clean the temp tree safely.
    os.rmdir(base/'data')
    assert (target/'secret.txt').exists()


def test_completed_run_validation_and_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(win, 'ROOT', tmp_path)
    s = win.specs()[0]
    folder = tmp_path/s['config']['output']['results_dir']/s['run_id']
    folder.mkdir(parents=True)
    meta = dict(**win.identity(s), validation_only=True, device='cuda:0',
                matmul_allow_tf32=False, cudnn_allow_tf32=False)
    (folder/'metadata.json').write_text(json.dumps(meta))
    (folder/'status.json').write_text(json.dumps(dict(status='completed')))
    (folder/'final_metrics.json').write_text(json.dumps(dict(metadata=meta, run_id=s['run_id'])))
    (folder/'epoch_metrics.csv').write_text('epoch\n' + '\n'.join(map(str, range(1,101))))
    monkeypatch.setattr(win, 'checkpoint', lambda *a, **k: 100)
    assert win.completed(s) is True
    meta['validation_only'] = False
    (folder/'metadata.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='Completed-run validation'):
        win.completed(s)
    meta['config_hash'] = 'tamper'
    (folder/'metadata.json').write_text(json.dumps(meta))
    with pytest.raises(ValueError, match='Immutable experiment identity'):
        win.completed(s)


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows CUDA checkpoint verification')
def test_windows_cuda_exact_checkpoint_continuation(tmp_path):
    # Tiny synthetic GPU state only; no research dataset, experiment or training run.
    # Separate process establishes CUBLAS_WORKSPACE_CONFIG before CUDA initialization.
    code = '''
import sys, torch
from src.compression import build_compressor
from src.training.checkpoints import save_checkpoint, load_checkpoint
from src.utils.reproducibility import set_global_seed
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
set_global_seed(314159)
m = torch.nn.Linear(8, 4).cuda()
opt = torch.optim.SGD(m.parameters(), lr=.1, momentum=.9)
sch = torch.optim.lr_scheduler.StepLR(opt, step_size=1)
c = build_compressor('topk_ef', retention_ratio=.5, seed=314159)
gen = torch.Generator().manual_seed(314159)
def step():
    opt.zero_grad()
    x = torch.randn(128, 8, device='cuda')
    torch.rand(3, generator=gen)
    m(x).square().mean().backward()
    g = torch.cat([p.grad.flatten() for p in m.parameters()])
    q = c.compress(g).compressed_grad
    pos = 0
    for p in m.parameters():
        p.grad.copy_(q[pos:pos+p.numel()].reshape_as(p)); pos += p.numel()
    opt.step(); sch.step()
step()
save_checkpoint(sys.argv[1], epoch=1, model=m, optimizer=opt, scheduler=sch, compressor=c,
                best_val_metrics={}, history=[{'epoch':1}], loader_generator=gen)
step()
expected = [p.detach().clone() for p in m.parameters()]
residual = c.residual.clone()
rng = torch.cuda.get_rng_state().clone()
data_rng = gen.get_state().clone()
load_checkpoint(sys.argv[1], model=m, optimizer=opt, scheduler=sch, compressor=c,
                map_location='cuda', loader_generator=gen)
step()
assert all(torch.equal(a,b) for a,b in zip(expected,m.parameters()))
assert torch.equal(c.residual,residual)
assert torch.equal(torch.cuda.get_rng_state(),rng)
assert torch.equal(gen.get_state(),data_rng)
print('EXACT_SYNTHETIC_CUDA_CONTINUATION_PASSED')
'''
    env = os.environ.copy()
    env['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    child = subprocess.run([sys.executable, '-c', code, str(tmp_path/'cuda.pt')],
                           env=env, capture_output=True, text=True, timeout=120)
    assert child.returncode == 0, child.stdout + child.stderr


def test_measurements_preserve_missing_power_and_epoch_throughput(tmp_path, monkeypatch):
    monkeypatch.setattr(win, 'ROOT', tmp_path)
    s = win.specs()[0]
    folder = tmp_path/s['config']['output']['results_dir']/s['run_id']
    folder.mkdir(parents=True)
    (folder/'resource_metrics.csv').write_text('epoch_duration_sec,peak_gpu_memory_allocated_mb,peak_gpu_memory_reserved_mb\n60,500,600\n')
    work = tmp_path/'workers'/s['run_id']
    work.mkdir(parents=True)
    (work/'telemetry-1.jsonl').write_text(json.dumps(dict(gpu=[['0','uuid','name','driver','8188','7000','80','60','[N/A]']]))+'\n')
    stats = win.measurements([s], tmp_path)[s['run_id']]
    assert stats['training_epochs_per_hour'] == 60
    assert stats['gpu_utilization_percent']['mean'] == 80
    assert 'power_w' not in stats


@pytest.mark.skipif(sys.platform != 'win32', reason='Windows process groups')
def test_interrupt_waits_for_owned_worker(tmp_path, monkeypatch):
    monkeypatch.setattr(win, 'ROOT', tmp_path)
    monkeypatch.setattr(win, 'junction', lambda *a: None)
    monkeypatch.setattr(win, 'ChildJob', lambda p: SimpleNamespace(close=lambda: None))
    monkeypatch.setattr(server, 'smi', lambda *a: [])
    stop = tmp_path/'STOP'
    class Child:
        pid = 123
        returncode = None
        def __init__(self, *a, **k): self.calls = 0
        def poll(self): return self.returncode
        def wait(self, **kwargs):
            self.calls += 1
            if self.calls == 1: raise KeyboardInterrupt()
            assert stop.exists()
            self.returncode = 3
            return 3
    monkeypatch.setattr(subprocess, 'Popen', Child)
    with pytest.raises(KeyboardInterrupt, match='Stopped safely'):
        win.dispatch(win.specs()[0], tmp_path/'work', dict(environment_sha256='fixture'), None, False, 1, stop)
    assert stop.exists()
    assert win.read(next((tmp_path/'work').rglob('exit-*.json')))['interrupted'] is True
