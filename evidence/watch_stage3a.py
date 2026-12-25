"""Read-only progress watcher; finish reports only after authorized suite verification."""
from pathlib import Path
import json
import subprocess
import sys
import time

root = Path(__file__).resolve().parents[1]
logs = root / 'logs/stage3a'
while True:
    p = logs / 'execution_measurements.json'
    measured = json.loads(p.read_text()) if p.exists() else {}
    for stage in ('stage3a_suite', 'lr_tuning_suite'):
        if stage in measured and measured[stage]['exit_code']:
            raise RuntimeError(f'{stage} failed; analysis blocked')
    if 'lr_tuning_suite' in measured:
        # The executor writes this only after its terminal-status and preservation checks.
        if (logs / 'historical_evidence_after.json').exists():
            assert not json.loads((logs / 'historical_evidence_after.json').read_text())['changed_files']
            with (logs / 'analysis_and_export.log').open('x', encoding='utf-8') as out:
                code = subprocess.call([sys.executable, '-u', str(root / 'evidence/analyze_stage3a.py')],
                    cwd=root, stdout=out, stderr=subprocess.STDOUT)
            if code:
                raise RuntimeError('Analysis/export failed; inspect analysis_and_export.log')
            print('ANALYSIS AND VERIFIED EXPORT COMPLETE', flush=True)
            break
    time.sleep(30)
