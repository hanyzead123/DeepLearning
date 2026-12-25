"""Generate dedicated Stage 3A evidence without changing historical pilot analyses."""
from pathlib import Path
from datetime import datetime
import hashlib
import json
import os
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / 'evidence/stage3a_frozen'
sys.path.insert(0, str(FROZEN))
os.chdir(ROOT)
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.analysis.validation import read_validation_runs, validation_comparisons, collect_validation_runs
from scripts.summarize_tuning import summarize, SELECTION_RULE

OUT = ROOT / 'results/stage3a'
FIG = OUT / 'figures'


def md(frame):
    if frame.empty:
        return 'No available observations.\n'
    cols = list(frame.columns)
    lines = ['| ' + ' | '.join(cols) + ' |', '| ' + ' | '.join(['---'] * len(cols)) + ' |']
    for _, row in frame.iterrows():
        vals = []
        for value in row:
            if isinstance(value, (float, np.floating)):
                value = f'{value:.3f}' if np.isfinite(value) else 'N/A'
            vals.append(str(value).replace('|', '/').replace('\n', ' '))
        lines.append('| ' + ' | '.join(vals) + ' |')
    return '\n'.join(lines) + '\n'


def savefig(fig, name):
    fig.tight_layout()
    for suffix in ('png', 'pdf', 'svg'):
        fig.savefig(FIG / f'{name}.{suffix}', dpi=200, bbox_inches='tight')
    plt.close(fig)


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def analyze():
    recorded = json.loads((ROOT / 'logs/stage3a/frozen_source_manifest.json').read_text())
    changed = [name for name, expected in recorded.items() if digest(FROZEN / name) != expected]
    assert not changed, f'Frozen execution snapshot changed: {changed}'
    verification = json.loads((ROOT / 'logs/stage3a/execution_measurements.json').read_text())
    assert all(verification[name]['exit_code'] == 0 for name in
        ('frozen_pytest', 'frozen_gpu_smoke', 'stage3a_suite', 'lr_tuning_suite'))
    (ROOT / 'logs/stage3a/frozen_source_after.json').write_text(json.dumps({
        'checked_files': len(recorded), 'changed_files': changed, 'verified': True}, indent=2))
    OUT.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    for stage in ('core_validation', 'lr_tuning'):
        collect_validation_runs(ROOT / 'results/runs', ROOT / 'results/aggregated', ROOT / 'results/tables', stage)
    df, pc, diag, curves = read_validation_runs(ROOT / 'results/runs', 'core_validation')
    tuning, _, _, _ = read_validation_runs(ROOT / 'results/runs', 'lr_tuning')
    assert len(df) == 14 and len(tuning) == 32
    assert df.status.isin(['completed', 'failed']).all() and tuning.status.isin(['completed', 'failed']).all()
    disparity, paired = validation_comparisons(df)
    done = df[df.status == 'completed'].copy()
    all_comm, all_resource, configs = [], [], []
    for _, r in df.iterrows():
        p = ROOT / 'results/runs' / r.run_id
        import yaml
        config = yaml.safe_load((p / 'config.yaml').read_text())
        configs.append(dict(run_id=r.run_id, config=config))
        for name, dest in (('communication_metrics.csv', all_comm), ('resource_metrics.csv', all_resource)):
            if (p / name).exists():
                f = pd.read_csv(p / name)
                f['run_id'] = r.run_id
                dest.extend(f.to_dict('records'))
        if r.status == 'completed':
            f = json.loads((p / 'final_metrics.json').read_text())
            elapsed = (datetime.fromisoformat(f['completed_at_utc']) - datetime.fromisoformat(f['metadata']['started_at_utc'])).total_seconds()
            done.loc[done.run_id == r.run_id, 'end_to_end_sec'] = elapsed
    (OUT / 'exact_configurations.json').write_text(json.dumps(configs, indent=2))
    resources = pd.DataFrame(all_resource)
    for name, frame in [('individual_results', done), ('all_statuses', df), ('per_class', pc),
            ('gradient_diagnostics', diag), ('learning_curves', curves), ('compression_disparity', disparity),
            ('msgc_vs_topk_ef', paired), ('communication_by_epoch', pd.DataFrame(all_comm)),
            ('resources_by_epoch', resources)]:
        frame.to_csv(OUT / f'{name}.csv', index=False)
    labels = done[['run_id', 'imbalance_ratio', 'method', 'retention_ratio']].copy()
    labels['label'] = labels.apply(lambda r: f'{r.method} r={r.retention_ratio:g}', axis=1)
    curves = curves.merge(labels, on='run_id')
    diag = diag.merge(labels, on='run_id')
    pc = pc.merge(labels, on='run_id')
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    for j, ir in enumerate((10, 100)):
        for label, g in curves[curves.imbalance_ratio == ir].groupby('label'):
            for k, metric in enumerate(('train_loss', 'val_overall_accuracy', 'val_tail_accuracy')):
                axes[j, k].plot(g.epoch, g[metric] * (1 if k == 0 else 100), label=label, linewidth=1)
                axes[j, k].set_title(f'IR={ir}: {metric}')
                axes[j, k].set_xlabel('Epoch')
        axes[j, 0].legend(fontsize=7)
    savefig(fig, 'training_validation_curves')
    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    for ax, ir in zip(axes, (10, 100)):
        g = done[done.imbalance_ratio == ir].copy()
        x = np.arange(len(g))
        for i, group in enumerate(('head', 'medium', 'tail')):
            ax.bar(x + (i - 1) * .24, 100 * g[f'val_final_{group}_accuracy'], .24, label=group)
        ax.set_xticks(x, [f'{r.method}\nr={r.retention_ratio:g}' for _, r in g.iterrows()], rotation=40, ha='right')
        ax.set_title(f'IR={ir}: final validation group accuracy')
        ax.set_ylabel('Accuracy (%)')
        ax.legend()
    savefig(fig, 'group_accuracy')
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, ir in zip(axes, (10, 100)):
        heat = pc[pc.imbalance_ratio == ir].pivot(index='label', columns='class_id', values='accuracy') * 100
        im = ax.imshow(heat, vmin=0, vmax=100, aspect='auto', cmap='viridis')
        ax.set_yticks(range(len(heat)), heat.index)
        ax.set_xticks(range(len(heat.columns)), heat.columns)
        ax.set_xlabel('Class ID')
        ax.set_title(f'IR={ir}: final validation accuracy (%)')
    fig.colorbar(im, ax=axes.tolist(), shrink=.75)
    savefig(fig, 'per_class_accuracy')
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    for j, ir in enumerate((10, 100)):
        for label, g in diag[diag.imbalance_ratio == ir].groupby('label'):
            for k, metric in enumerate(('tail_energy_retention', 'tail_direction_cosine', 'residual_l2_mean')):
                axes[j, k].plot(g.epoch, g[metric], marker='.', label=label, linewidth=1)
                axes[j, k].set_title(f'IR={ir}: {metric}')
                axes[j, k].set_xlabel('Diagnostic epoch')
        axes[j, 0].legend(fontsize=7)
    savefig(fig, 'gradient_and_residual_diagnostics')
    diag_cols = [c for c in diag if c.endswith(('energy_retention', 'direction_cosine')) or c in
        ('residual_l2_mean', 'valid_tail_update_freq', 'tail_batch_presence_freq', 'cosine_similarity_mean')]
    diag_summary = diag.groupby('run_id')[diag_cols].mean().reset_index()
    diag_summary.to_csv(OUT / 'diagnostic_summary.csv', index=False)
    table = done[['run_id', 'imbalance_ratio', 'method', 'retention_ratio']].copy()
    for short, column in [('Final acc %', 'overall_accuracy'), ('Best bal %', 'balanced_accuracy'),
            ('Head %', 'head_accuracy'), ('Medium %', 'medium_accuracy'), ('Tail %', 'tail_accuracy'),
            ('Macro F1 %', 'macro_f1'), ('Worst %', 'worst_class_accuracy')]:
        table[short] = 100 * done[f'val_{"best" if short == "Best bal %" else "final"}_{column}']
    eff = done[['run_id', 'comm_estimated_transmitted_bytes', 'comm_estimated_compression_factor',
        'comm_cumulative_estimated_bytes', 'system_total_wall_clock_sec', 'end_to_end_sec',
        'system_max_gpu_memory_allocated_mb', 'system_max_gpu_memory_reserved_mb']]
    eff.to_csv(OUT / 'efficiency.csv', index=False)
    paired_context = paired.merge(labels.drop(columns='label'), on='run_id')
    disparity_context = disparity.merge(labels.drop(columns='label'), on='run_id')
    source_hashes = done.source_sha256.unique().tolist()
    lines = ['# Stage 3A focused validation', '',
        f'Planned 14; completed {len(done)}; failed {sum(df.status == "failed")}. Seed 42 only; no statistical significance claim, seed variance, confidence interval or p-value is supported.', '',
        '## Exact configuration and provenance', '',
        'CIFAR-10-LT, IR 10 and 100; ResNet-20 with BatchNorm; 100 epochs; batch 128; SGD LR 0.1, momentum 0.9, weight decay 0.0005; cosine schedule over 100 epochs. Dense once per IR; Top-K, Top-K+EF and MSGC at retention 0.1 and 0.01. MSGC alpha 0.25, beta 0.95, L2 importance normalization, update frequency 1, score variant, error feedback enabled. Unweighted cross-entropy; one worker. Validation split is the pre-existing balanced 5,000-example split. Official test arrays were not loaded or evaluated.', '',
        'Exact expanded configurations: results/stage3a/exact_configurations.json. Dataset manifest hashes, configuration hashes and code hashes appear in individual_results.csv and per-run metadata. Absolute path resolution and download=false are the only execution-snapshot changes to suite defaults. Source snapshot: evidence/stage3a_frozen; source SHA-256: ' + ', '.join(source_hashes) + '.', '',
        '## Individual final-epoch and best-checkpoint validation results', '', md(table),
        'All head/medium/tail, macro F1 and worst-class values above refer to the final epoch; Best bal uses the best validation checkpoint. Full metrics, confusion matrices and per-class results are saved for both final and best checkpoints in each raw run.', '',
        '## Dense versus compressed validation performance and disparity', '',
        'Compression disparity (percentage points) = (Dense tail − compressed tail) − (Dense head − compressed head). Positive values indicate greater tail degradation. References match seed, LR, training budget, normalization, loss, manifest/source hashes and worker context.', '', md(disparity_context),
        '## MSGC versus Top-K+EF at matched retention', '', md(paired_context),
        'Positive deltas favor MSGC. These are descriptive within-seed differences; equal LR 0.1 does not establish equally tuned methods.', '',
        '## Per-class performance', '', md(pc[['run_id', 'class_id', 'group', 'support', 'accuracy', 'f1']]),
        '## Learning curves', '',
        '![Training loss and validation curves](results/stage3a/figures/training_validation_curves.png)', '',
        '![Head, medium and tail validation accuracy](results/stage3a/figures/group_accuracy.png)', '',
        '![Per-class validation accuracy](results/stage3a/figures/per_class_accuracy.png)', '',
        '## Gradient energy, alignment, residuals and valid tail updates', '', md(diag_summary),
        '![Gradient and residual diagnostic curves](results/stage3a/figures/gradient_and_residual_diagnostics.png)', '',
        'Diagnostics sample five evenly spaced pre-step batches at each diagnostic epoch (every 10 epochs, plus trainer boundary epochs). Means above average recorded diagnostic epochs. Valid tail-importance update frequency uses all steps within those diagnostic epochs; it is not a count over every training epoch. Non-MSGC methods have no importance-update mechanism; their zero update frequency is not a failure. Residual L2 refers to the untransmitted error-feedback buffer, not a communication payload.', '',
        'Fixed balanced training probes run in evaluation mode and measure coordinate coverage and directional alignment. They are not an exact decomposition of the original augmented training-batch gradient, which uses training-mode normalization. Probe code restores gradients, normalization state, module modes and RNG; non-intrusiveness and checkpoint continuation are regression tested.', '',
        '## Communication, resource use and measured duration', '', md(eff),
        'Bytes are estimated per-worker sparse payloads (float32 values plus 32-bit indices and metadata), not measured network traffic. Compression factors therefore differ from inverse retention. Dense has no coordinate-index overhead. Cumulative bytes cover all recorded steps. GPU memory is allocated/reserved MiB. system_total_wall_clock_sec sums timed training epochs, including training diagnostics but excluding validation, setup and checkpoint I/O; end_to_end_sec comes from actual start/completion timestamps and includes those costs.', '',
        'Timing caveat: the first Dense run slowed during execution. A saved telemetry sample showed about 10.7 W, 870 MHz GPU clock and 50 C; a later battery query reported status 2 (AC available), with 80% charge. The cause of the slowdown was not established. Actual durations include this machine timing variation; method timing differences must not be interpreted as controlled causal overhead estimates. Telemetry is in logs/stage3a/gpu_telemetry.csv and battery_telemetry.json.', '',
        '## Failures and unexpected behavior', '', md(df[df.status != 'completed'][['run_id', 'status', 'error']]),
        'Every failed, interrupted and resumed record is preserved; no successful run is removed because its outcome is unfavorable. Tuning failures are separately reported in TUNING_RESULTS.md and tuning_results.csv. The original sandbox Python failure is retained in logs/stage3a and was resolved by approved runtime access.', '',
        '## Supported conclusions and remaining uncertainties', '']
    if not paired_context.empty:
        for _, r in paired_context.iterrows():
            lines.append(f'- IR {r.imbalance_ratio:g}, retention {r.retention_ratio:g}: MSGC − Top-K+EF final validation accuracy {r.delta_overall_accuracy_pp:+.2f} pp; tail {r.delta_tail_accuracy_pp:+.2f} pp; macro F1 {r.delta_macro_f1_pp:+.2f} pp.')
    lines += ['', 'Interpret these measurements as focused validation at a fixed LR, not a confirmatory finding. Three or more paired seeds, comparable LR tuning for MSGC/Dense/Top-K, imbalance and budget transfer checks, balanced size controls and class-rank permutation controls remain necessary. Tail accuracy depends on the chosen frequency-ranked classes. No official test result or broad generalization claim is supported. Full suites remain unlaunched pending review.', '']
    (ROOT / 'STAGE3A_REPORT.md').write_text('\n'.join(lines), encoding='utf-8')
    summarize()
    tuned = pd.read_csv(ROOT / 'tuning_results.csv')
    selection = tuned.drop_duplicates(['method', 'dataset', 'imbalance_ratio', 'retention_ratio'])[
        ['method', 'dataset', 'imbalance_ratio', 'retention_ratio', 'selected_learning_rate']]
    with (ROOT / 'TUNING_RESULTS.md').open('a', encoding='utf-8') as f:
        f.write('\n## Selected preliminary learning rates\n\n' + md(selection))
        f.write('\n## All attempted configurations\n\n' + md(tuned.drop(columns=['justification'])))
    create_proposal(done, selection)
    update_documents(done, tuning, paired_context)
    print(json.dumps({'stage3a_completed': len(done), 'tuning_completed': int(sum(tuning.status == 'completed')),
        'tuning_failed': int(sum(tuning.status == 'failed')), 'figures': len(list(FIG.glob('*.png')))}, indent=2))


def create_proposal(done, selection):
    # Counts are a prespecified scientific matrix, not conditioned on favorable outcomes.
    rate_by_ir = done.groupby('imbalance_ratio').end_to_end_sec.mean()
    ir10, ir100 = float(rate_by_ir.loc[10]), float(rate_by_ir.loc[100])
    phases = pd.DataFrame([
        ['Primary IR10 + IR100', 96, (48 * ir10 + 48 * ir100) / 3600],
        ['Two size-matched balanced controls', 96, (48 * ir10 + 48 * ir100) / 3600],
        ['IR100 class-rank permutation', 48, 48 * ir100 / 3600],
        ['Full balanced control', 48, 48 * ir10 * 45000 / 18388 / 3600],
    ], columns=['Priority phase', 'Runs', 'Estimated GPU hours'])
    phases.to_csv(OUT / 'core_budget_estimate.csv', index=False)
    proposal = dict(status='PROPOSED_ONLY_NOT_APPROVED_OR_LAUNCHED', epochs=100, batch_size=128,
        model='resnet20', norm_type='batchnorm', seeds=[42,123,2026], data_seed=42,
        retention_ratios=[.1,.01], optimizer=dict(name='SGD', momentum=.9, weight_decay=.0005, scheduler='cosine'),
        methods=['dense','topk','randomk','randomk_unscaled','randomk_ef','topk_ef','msgc','weighted_ce','weighted_topk_ef'],
        msgc=dict(alpha=.25,beta=.95,norm_mode='l2',use_error_feedback=True,update_freq=1,variant='score'),
        splits=['IR10','IR100','balanced_n18388','balanced_n11165','IR100_perm101','balanced_full'],
        lr_policy='BLOCKED_PENDING_COMPARABLE_VALIDATION_TUNING_AND_REVIEW',
        preliminary_lr_choices=selection.where(pd.notna(selection), None).to_dict('records'),
        test_policy='Official test evaluated only after configuration freeze and explicit review; never used for selection')
    (OUT / 'proposed_frozen_core.json').write_text(json.dumps(proposal, indent=2))
    text = ['# Prioritized core experiment proposal', '',
        'Proposal only. No full core, generalization, ablation or distributed suite has been launched. The current core.yaml uniform LR 0.1 is not approved for execution.', '',
        '## Priority and scientific coverage', '',
        '1. Complete comparable validation-only LR tuning for MSGC, Dense and Top-K, plus weighted-loss controls. Use identical grids, seeds, budget and selection rules. Check all finalists at IR100 and the intended 100-epoch budget; include a second tuning seed if resources permit. The preliminary 20-epoch IR10 results below do not freeze final learning rates.', '', md(selection),
        '2. Primary study: IR10 and IR100, all nine methods listed below, both sparse retentions, three paired seeds (96 runs).',
        '3. Control study: both size-matched balanced controls (96 runs), IR100 permutation with rank seed 101 (48), and full balanced control (48). Preserve these control questions and matrix membership independently of whether MSGC wins or loses.', '',
        'Methods: Dense; Top-K; unbiased Random-K; unscaled Random-K; Random-K+EF; Top-K+EF; MSGC; weighted CE; weighted Top-K+EF. Dense and weighted CE each run once per split/seed; all seven sparse methods run at 0.1 and 0.01. This is 16 conditions per split/seed, 288 total across six splits and three seeds. The original 252 matrix omitted the unbiased Random-K scaling control; include it with suitable validation-based tuning and retain divergence evidence. Random-K scaling and EF controls answer different questions and are not redundant.', '',
        'If computational constraints require a smaller first paper, complete and report the primary 96 as an explicitly narrower LT study and label remaining controls as deferred; do not claim those controls have been satisfied. Do not prune particular unfavorable method/IR/retention cells.', '',
        '## Redundancy and reuse rule', '',
        'Avoid duplicate Dense or weighted-CE runs per retention, repeated identical seed/config attempts treated as independent observations, and redundant regeneration of immutable dataset manifests. Do not discard failed configurations, severe imbalance, 1% retention or unfavorable controls.', '',
        'Reuse a completed run only when all scientifically relevant training fields, seed, data/validation indices and manifest content hashes, initialization, augmentation, normalization, loss/weights, optimizer, schedule, worker semantics, MSGC settings and training-source hash match a frozen protocol. Require intact final/best checkpoints, exact metadata, successful integrity verification and a reuse ledger. Differences in stage labels or output paths may be excluded only in an explicitly audited training-equivalence fingerprint; do not bypass current strict config/source skip/resume checks. Existing pilot runs have different budgets/code and cannot substitute. Stage3A checkpoints may be reused only after exact training equivalence is independently established; this proposal conservatively budgets zero reuse. Evaluate held-out test only after review and final freeze. Repeated attempts from a single seed remain one experimental unit.', '',
        '## Computational budget from actual Stage3A measurements', '',
        f'Mean measured end-to-end duration per 100-epoch run: IR10 {ir10:.1f} s; IR100 {ir100:.1f} s. Method-specific times are in results/stage3a/efficiency.csv. The estimates below extrapolate those averages; balanced-size controls use matched sample counts, and the 45,000-sample balanced split scales IR10 by sample count. Methods not in Stage3A (Random-K and weighted controls) and thermal changes may alter runtime; reserve at least 30% contingency. Validation tuning is additional.', '', md(phases),
        f'Estimated total {phases["Estimated GPU hours"].sum():.1f} GPU hours; with 30% reserve {phases["Estimated GPU hours"].sum()*1.3:.1f} hours. These are single-GPU serial estimates, not distributed throughput measurements.', '',
        '## Proposed frozen protocol for subsequent review', '',
        'The non-LR configuration is in results/stage3a/proposed_frozen_core.json: CIFAR10 splits above, ResNet20 BatchNorm, 100 epochs, batch 128, SGD momentum 0.9 / weight decay 0.0005, cosine schedule, data seed42, training seeds42/123/2026, MSGC alpha0.25 beta0.95 L2 EF frequency1. Use the same fixed balanced training probes and validation split, with official test metrics isolated until final confirmation. Report all attempted conditions, final-epoch and validation-selected checkpoint outcomes, paired seed differences with N/A inference for n=1, per-class/group metrics and resource costs.', '',
        'The learning-rate map is deliberately unresolved pending comparable tuning and review. A scientifically defensible final configuration cannot freeze untested 100-epoch/IR100 transfers from a single 20-epoch tuning seed. Review the proposed matrix and fill that map before generating an executable final suite; this document does not authorize it.', '']
    (ROOT / 'CORE_EXPERIMENT_PROPOSAL.md').write_text('\n'.join(text), encoding='utf-8')


def update_documents(done, tuning, paired):
    note = '\n\n## Stage 3A and preliminary LR tuning — completed evidence\n\n'
    note += f'Stage3A: {len(done)}/14 completed; LR tuning: {sum(tuning.status == "completed")}/32 completed, {sum(tuning.status == "failed")} failed attempts retained. Both stages use validation-only evaluation. No official test metric was used for tuning or exposed by these runs.\n\n'
    note += 'See STAGE3A_REPORT.md, TUNING_RESULTS.md, tuning_results.csv and CORE_EXPERIMENT_PROPOSAL.md. Dedicated tables and figures are in results/stage3a and results/aggregated/validation_only. Exact executed sources/configs/tests are in evidence/stage3a_frozen; raw runs, checkpoint states and actual command logs are preserved. logs/stage3a/execution_measurements.json records test/suite end-to-end timings; frozen_source_manifest.json records source integrity. Historical pilot/audit outputs were not regenerated.\n\n'
    note += 'Single-seed differences are descriptive, with no significance claim. LR selection is predefined by validation balanced accuracy among finite full-budget completions (ties to lower LR). The 20-epoch IR10 choices require comparable MSGC/baseline tuning and transfer checks before the final LR map is frozen. Core/generalization/ablation/distributed suites remain unlaunched pending review.\n'
    for name in ('README.md','PROJECT_LOG.md','CHANGELOG.md','DECISIONS.md','RESULTS_SUMMARY.md',
                 'EXPERIMENT_PROTOCOL.md','REPRODUCIBILITY.md','AUDIT_REPORT.md'):
        path = ROOT / name
        if name in ('README.md', 'RESULTS_SUMMARY.md', 'EXPERIMENT_PROTOCOL.md', 'REPRODUCIBILITY.md', 'AUDIT_REPORT.md'):
            historical = path.read_text(encoding='utf-8')
            path.write_text(note.lstrip() + '\n---\n\n' + historical, encoding='utf-8')
        else:
            with path.open('a', encoding='utf-8') as f:
                f.write(note)


def export():
    export_dir = ROOT / 'research_export_stage3a'
    if export_dir.exists():
        raise RuntimeError('Preserve prior export; use a new destination')
    export_dir.mkdir()
    import shutil
    ignore = shutil.ignore_patterns('__pycache__', '.pytest_cache', '*.pyc', 'pytest_tmp',
        'pytest_final_tmp', 'frozen_pytest_tmp')
    for folder, dest in [('research_export','original_export'), ('evidence','evidence'),
            ('src','current_source/src'), ('scripts','current_source/scripts'), ('tests','current_source/tests'),
            ('configs','configs'), ('logs','logs'), ('results','results'), ('data/manifests','manifests'),
            ('checkpoints','checkpoints')]:
        shutil.copytree(ROOT / folder, export_dir / dest, ignore=ignore)
    for p in ROOT.iterdir():
        if p.is_file() and (p.suffix in ('.md','.csv','.bib','.toml') or p.name.startswith('requirements')):
            shutil.copy2(p, export_dir / p.name)
    (export_dir / 'START_HERE.md').write_text(
        '# Stage3A evidence export\n\nRead STAGE3A_REPORT.md, TUNING_RESULTS.md and CORE_EXPERIMENT_PROPOSAL.md. '
        'Exact executed source is evidence/stage3a_frozen; current_source is the working-tree source at export time. '
        'Original pilot and audit exports are retained under original_export and evidence/stage25_snapshot. '
        'New validation results remain separate from historical test results. Checkpoints, raw runs, logs, manifests '
        'and dedicated figures/tables are included. No full suite was launched.\n', encoding='utf-8')
    records = [{'path': p.relative_to(export_dir).as_posix(), 'size_bytes': p.stat().st_size,
        'sha256': digest(p)} for p in sorted(export_dir.rglob('*')) if p.is_file()]
    (export_dir / 'SHA256_MANIFEST.json').write_text(json.dumps({'files': records}, indent=2))
    zip_path = ROOT / 'research_export.zip'
    if zip_path.exists():
        backup = ROOT / 'evidence/stage25_snapshot/research_export.zip'
        assert backup.exists(), 'Preserve original export first'
    with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for p in sorted(export_dir.rglob('*')):
            if p.is_file():
                z.write(p, p.relative_to(export_dir).as_posix())
    # Independently verify every archived file, rather than just hashing the source files.
    with zipfile.ZipFile(zip_path) as z:
        assert z.testzip() is None
        for record in records:
            assert hashlib.sha256(z.read(record['path'])).hexdigest() == record['sha256']
    result = dict(zip_path=str(zip_path), files=len(records) + 1, size_bytes=zip_path.stat().st_size,
        sha256=digest(zip_path), verified=True)
    (ROOT / 'logs/stage3a/export_verification.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    analyze()
    export()
