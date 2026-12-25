"""Existing Stage 4 wrapper regressions; final-session execution status is in the readiness report."""
import json
import pytest
from deployment.stage4 import manage


def test_all_tier_counts_seeds_and_isolated_ids():
    specs = manage.expand(list(manage.COUNTS), "audit_only")
    assert len(specs) == 145
    assert len({s["run_id"] for s in specs}) == 145
    assert sum(s["config"]["training"]["epochs"] for s in specs) == 14500
    for tier, count in manage.COUNTS.items():
        subset = [s for s in specs if s["tier"] == tier]
        assert len(subset) == count
        assert set(s["config"]["training"]["seed"] for s in subset) == set(manage.SEEDS)
        assert all(s["config"]["evaluation"]["validation_only"] for s in subset)
        assert all(s["config"]["training"]["execution_path"] == "reference" for s in subset)
        assert all(s["config"]["output"]["results_dir"] == "results/stage4/audit_only/runs" for s in subset)


def test_proposed_approval_cannot_execute(tmp_path):
    p = tmp_path / "approval.json"
    p.write_text(json.dumps(dict(approved=False)), encoding="utf-8")
    with pytest.raises(ValueError, match="No matching"):
        manage.approved(p, ["a_core"], "audit_only")


def test_cohort_path_traversal_rejected():
    with pytest.raises(ValueError):
        manage.expand(["a_core"], "../old_results")


def test_package_hashes_and_verified_training_source():
    manage.check_package()
