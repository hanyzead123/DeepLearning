"""Stage 3A gates: compatible references, experimental units and identity-safe reuse."""
import json
from pathlib import Path
import pandas as pd
import pytest

from src.analysis.aggregation import compute_matched_disparity_df
from src.analysis.identity import assert_unique_units
from src.utils.reproducibility import compute_config_hash, validate_existing_run
from tests.test_audit_regressions import _make_fake_run


def test_authorized_suite_sizes_and_validation_mode():
    from scripts.run_experiments import expand_experiment_suite
    from src.utils.config import load_config_with_defaults
    for name, count in (("core_validation", 14), ("randomk_lr_tuning", 32)):
        specs = expand_experiment_suite(load_config_with_defaults(f"configs/{name}.yaml"))
        assert len(specs) == count
        assert all(s["config"]["evaluation"]["validation_only"] for s in specs)


def test_validation_analysis_requires_no_test_metrics(tmp_path):
    from src.analysis.validation import collect_validation_runs
    p = tmp_path / "runs" / "dense"
    p.mkdir(parents=True)
    meta = dict(rows()[0], run_id="dense", validation_only=True)
    (p / "metadata.json").write_text(json.dumps(meta))
    (p / "status.json").write_text(json.dumps({"status": "completed"}))
    val = dict(overall_accuracy=.7, balanced_accuracy=.7, head_accuracy=.9,
        medium_accuracy=.7, tail_accuracy=.5, macro_f1=.65, worst_class_accuracy=.4, loss=1.)
    (p / "final_metrics.json").write_text(json.dumps({"validation": val,
        "best_val": dict(val, epoch=1), "system": {}, "communication": {}}))
    result = collect_validation_runs(tmp_path / "runs", tmp_path / "agg", tmp_path / "tables", "core_validation")
    assert result["completed_runs"] == 1
    frame = pd.read_csv(Path(result["aggregated_dir"]) / "all_runs.csv")
    assert frame.val_final_balanced_accuracy.iloc[0] == .7
    assert not any(c.startswith("test_") for c in frame)


def rows():
    base = dict(stage="core_validation", dataset="cifar10", imbalance_ratio=10.,
        manifest_id="m", manifest_sha256="hash", model="resnet20", norm_type="batchnorm",
        epochs=100, loss_type="cross_entropy", seed=42, num_virtual_workers=1,
        retention_ratio=1., randomk_scale_mode="N/A", alpha=None, beta=None,
        use_error_feedback="N/A", norm_mode="N/A", update_freq=None, msgc_variant="N/A",
        lr=.1, test_head_accuracy=.9, test_tail_accuracy=.5)
    return [dict(base, run_id="d", method="dense"),
            dict(base, run_id="m", method="msgc", retention_ratio=.01)]


@pytest.mark.parametrize("field,value", [("lr", .03), ("norm_type", "groupnorm"),
    ("loss_type", "weighted_ce"), ("num_virtual_workers", 2), ("manifest_sha256", "different")])
def test_explicit_references_cannot_override_compatibility(field, value):
    units = rows()
    units[1].update({field: value, "reference_baseline_id": "d"})
    with pytest.raises(ValueError, match="incompatible"):
        compute_matched_disparity_df(pd.DataFrame(units))


def test_missing_reference_is_error():
    units = rows()
    units[1]["reference_baseline_id"] = "missing"
    with pytest.raises(ValueError, match="missing"):
        compute_matched_disparity_df(pd.DataFrame(units))


def test_duplicate_compressed_attempt_is_not_an_independent_sample():
    units = rows()
    units.append(dict(units[1], run_id="duplicate"))
    with pytest.raises(ValueError, match="Duplicate experimental units"):
        assert_unique_units(pd.DataFrame(units))


@pytest.mark.parametrize("field,value", [("lr", .03), ("norm_type", "groupnorm"),
    ("loss_type", "weighted_ce"), ("num_virtual_workers", 2), ("manifest_sha256", "different"),
    ("alpha", .5), ("beta", .9), ("norm_mode", "l1"), ("update_freq", 5),
    ("msgc_variant", "random"), ("use_error_feedback", True)])
def test_distinct_configurations_are_distinct_units(field, value):
    unit = rows()[1]
    assert_unique_units(pd.DataFrame([unit, dict(unit, **{field: value, "run_id": "other"})]))


def test_existing_hash_mismatch_rejected_before_reuse(tmp_path):
    cfg = {"training": {"lr": .1}}
    (tmp_path / "metadata.json").write_text(json.dumps({
        "config_hash": compute_config_hash(cfg), "source_sha256": "a"}))
    validate_existing_run(tmp_path, cfg, "a")
    with pytest.raises(ValueError, match="configuration hash"):
        validate_existing_run(tmp_path, {"training": {"lr": .03}}, "a")
    with pytest.raises(ValueError, match="source hash"):
        validate_existing_run(tmp_path, cfg, "b")


def test_validation_exports_require_no_test_metrics(tmp_path):
    from src.analysis.validation import collect_validation_runs
    root = tmp_path / "runs"
    _make_fake_run(root, "dense", "core_validation", "dense", 1., 100, 42, .8, .4)
    p = root / "dense"
    meta = json.loads((p / "metadata.json").read_text())
    meta["validation_only"] = True
    (p / "metadata.json").write_text(json.dumps(meta))
    final = json.loads((p / "final_metrics.json").read_text())
    final["validation"] = final.pop("test")
    final["best_val"]["epoch"] = 1
    (p / "final_metrics.json").write_text(json.dumps(final))
    result = collect_validation_runs(root, tmp_path / "agg", tmp_path / "tables", "core_validation")
    assert result["completed_runs"] == 1
    frame = pd.read_csv(tmp_path / "agg/validation_only/core_validation/all_runs.csv")
    assert frame.val_final_overall_accuracy.iloc[0] == pytest.approx(.6)
    assert not any(c.startswith("test_") for c in frame)
    final["test"] = final["validation"]
    (p / "final_metrics.json").write_text(json.dumps(final))
    with pytest.raises(ValueError, match="leakage"):
        collect_validation_runs(root, tmp_path / "agg", tmp_path / "tables", "core_validation")
