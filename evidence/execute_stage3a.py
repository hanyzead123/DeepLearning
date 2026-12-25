"""Execute only the authorized suites from a frozen, verified source snapshot."""
from pathlib import Path
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / 'evidence' / 'stage3a_frozen'
LOGS = ROOT / 'logs' / 'stage3a'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def run(name, args):
    start = time.perf_counter()
    command = [sys.executable, '-u', *args]
    with (LOGS / f'{name}.log').open('x', encoding='utf-8') as log:
        log.write('Command: ' + repr(command) + '\nCWD: ' + str(FROZEN) + '\n')
        log.flush()
        process = subprocess.Popen(command, cwd=FROZEN, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
        for line in process.stdout:
            log.write(line)
            log.flush()
            print(line, end='', flush=True)
        result = process.wait()
        elapsed = time.perf_counter() - start
        log.write(f'\nExit code: {result}; elapsed seconds: {elapsed:.4f}\n')
    measurements[name] = dict(command=command, exit_code=result, elapsed_sec=elapsed)
    (LOGS / 'execution_measurements.json').write_text(json.dumps(measurements, indent=2))
    if result:
        raise RuntimeError(f'{name} failed with exit code {result}; no dependent work launched')


if __name__ == '__main__':
    if FROZEN.exists():
        raise RuntimeError('Frozen evidence already exists; do not overwrite it')
    FROZEN.mkdir(parents=True)
    for folder in ('src', 'scripts', 'configs', 'tests'):
        shutil.copytree(ROOT / folder, FROZEN / folder,
            ignore=shutil.ignore_patterns('__pycache__', '*.pyc'))
    for name in ('pyproject.toml', 'requirements.txt', 'requirements-lock.txt'):
        shutil.copy2(ROOT / name, FROZEN / name)
    # Same data and output destinations, resolved independently of snapshot CWD.
    import yaml
    p = FROZEN / 'configs/default.yaml'
    cfg = yaml.safe_load(p.read_text())
    cfg['dataset']['data_root'] = str(ROOT / 'data/raw')
    cfg['dataset']['manifest_root'] = str(ROOT / 'data/manifests')
    cfg['dataset']['download'] = False
    cfg['output']['results_dir'] = str(ROOT / 'results/runs')
    cfg['output']['checkpoints_dir'] = str(ROOT / 'checkpoints')
    p.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
    for name in ('core_validation', 'randomk_lr_tuning'):
        p = FROZEN / f'configs/{name}.yaml'
        cfg = yaml.safe_load(p.read_text())
        cfg['experiment']['manifest_out'] = str(ROOT / cfg['experiment']['manifest_out'])
        assert cfg['evaluation']['validation_only']
        p.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding='utf-8')
    files = {p.relative_to(FROZEN).as_posix(): sha(p) for p in FROZEN.rglob('*') if p.is_file()}
    (LOGS / 'frozen_source_manifest.json').write_text(json.dumps(files, indent=2))
    historical = {}
    for folder in ('data/manifests', 'results/runs'):
        for p in (ROOT / folder).rglob('*'):
            if p.is_file():
                historical[p.relative_to(ROOT).as_posix()] = sha(p)
    (LOGS / 'historical_evidence_before.json').write_text(json.dumps(historical, indent=2))
    measurements = {}
    run('frozen_environment', ['-c', 'import sys,torch; print(sys.version); print(torch.__version__); print(torch.cuda.get_device_name(0)); print("threads",torch.get_num_threads())'])
    run('frozen_pytest', ['-m', 'pytest', 'tests', '-v', '--basetemp', str(LOGS / 'frozen_pytest_tmp')])
    run('frozen_gpu_smoke', ['-m', 'scripts.train', '--config', 'configs/stage3a_smoke.yaml', '--run-id', 'stage3a_frozen_msgc_cuda'])
    smoke = json.loads((ROOT / 'results/runs/stage3a_frozen_msgc_cuda/final_metrics.json').read_text())
    assert 'test' not in smoke and 'best_val_checkpoint_test' not in smoke
    run('stage3a_suite', ['-m', 'scripts.run_experiments', '--config', 'configs/core_validation.yaml'])
    run('lr_tuning_suite', ['-m', 'scripts.run_experiments', '--config', 'configs/randomk_lr_tuning.yaml'])
    sys.path.insert(0, str(FROZEN))
    from scripts.run_experiments import expand_experiment_suite
    from src.utils.config import load_config_with_defaults
    for name, count in (('core_validation', 14), ('randomk_lr_tuning', 32)):
        os.chdir(FROZEN)
        specs = expand_experiment_suite(load_config_with_defaults(f'configs/{name}.yaml'))
        assert len(specs) == count
        for spec in specs:
            p = ROOT / 'results/runs' / spec['run_id']
            status = json.loads((p / 'status.json').read_text())['status']
            assert status in ('completed', 'failed'), (spec['run_id'], status)
            if status == 'completed':
                final = json.loads((p / 'final_metrics.json').read_text())
                assert 'test' not in final and 'best_val_checkpoint_test' not in final
    changed = [name for name, digest in historical.items() if sha(ROOT / name) != digest]
    (LOGS / 'historical_evidence_after.json').write_text(json.dumps({'changed_files': changed, 'checked_files': len(historical)}, indent=2))
    assert not changed, 'Historical evidence changed; review before exporting'
    print('AUTHORIZED SUITES TERMINAL; analysis and export remain required', flush=True)
