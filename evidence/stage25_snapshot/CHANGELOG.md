# Changelog

All notable changes to the MSGC research repository will be documented in this file.

## [0.1.0] - 2026-12-04
### Added
- Initialized repository structure, environment tooling (`setup.ps1`, `requirements.txt`, `pyproject.toml`, `.gitignore`).
- Created research planning, decision log, protocol, reproducibility, literature review, and project log documents.

## [0.2.0] - 2026-12-04 (Stage 2.5 Research Integrity Audit)
### Changed
- Enforced strict stage/manifest/config isolation and duplicate-baseline checks in `src/analysis/aggregation.py`, `statistical_analysis.py`, and `plotting.py`.
- Fixed `n=1` sample std/CI reporting to return `NaN` (`N/A`) rather than `0.0`.
- Fixed checkpoint resumption in `src/training/checkpoints.py`, `trainer.py`, and `virtual_workers.py` to persist DataLoader/augmentation RNGs, all metric histories, and atomic completed-epoch checkpoints.
- Moved gradient probe diagnostics to 5 sampled pre-step points per diagnostic epoch with full state/RNG restoration and CUDA-synchronized sub-timers.
- Added cumulative byte tracking in `src/compression/accounting.py` and `communication_metrics.csv`.
### Added
- `randomk_unscaled` baseline, `configs/randomk_lr_tuning.yaml`, and `configs/core_validation.yaml` (Stage 3A).
- Size-matched balanced controls and independent `permute_seed` support in `src/datasets/long_tailed.py`.
- `tests/test_audit_regressions.py` and `AUDIT_REPORT.md`.
