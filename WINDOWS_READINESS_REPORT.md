# Windows Stage 4 readiness — 10 December 2026

Implementation and regression verification are complete. **Confirmatory training is NOT ready to start:** available host RAM is below the Windows admission floor, full configuration smoke measurements remain outstanding, and approval is disabled. No Stage 4 confirmatory worker or configuration smoke training worker was started during this implementation. Tiny synthetic CUDA verification tests were executed.

The separate launcher is `deployment/stage4/windows.py`; exact PowerShell commands for preflight, smoke, explicit approval, all 145 experiments, monitoring, interruption, resume and raw export are in [WINDOWS_QUICK_START.md](WINDOWS_QUICK_START.md). The disabled approval template is `deployment/stage4/windows.approval.template.json`.

| Verification | Actual result |
|---|---|
| Complete existing regression suite plus Windows deployment tests | **199 passed, 0 failed, 3 skipped**, 27.99 seconds; `logs/stage4/windows_verification/pytest-delivery.log` |
| Existing regressions | 165 passing tests retained; three Linux-only tests skipped on Windows |
| New Windows tests | 34 passed, including real kernel locks across processes, Job Object cleanup, junction-safe export and synthetic CUDA checkpoint continuation |
| Full frozen assignment | 145 unique experiments, eight tiers, five specified seeds, 14,500 epochs; `full-assignment.json` |
| Raw training inputs and frozen manifests | Passed; `raw-data-verification.log` |
| Small FP32 CUDA forward/backward compatibility | Passed, TF32 disabled; `cuda-compatibility.json`; also included in the Windows environment probe |
| Installed dependency consistency | Passed; `pip-check.log` |
| Disabled approval execution attempt | Rejected before any experiment; `disabled-approval-rejection.log` |
| Windows PowerShell 5.1 invocation | Package check passed under **5.1.26100.10068**; `powershell51-explicit.log` |
| Windows preflight | **Failed host-RAM admission**, recorded in `preflight-release.json` |
| Configuration smoke execution | Admission rejected before dispatch; `smoke-admission.log`; no successful smoke report exists |
| Linux and Windows package integrity | Passed; `package-release.log`; final delivery package is checked again after assembly |

Evidence paths in the table are under `logs/stage4/windows_verification/`. The passing suite exercised failed-worker handling and resume dispatch with mocked children, and actual checkpoint restoration with a tiny synthetic CUDA model. It did not execute a complete ResNet-18 research run or certify exact research trajectories across operating systems.

| Resource | Observed value | Meaning |
|---|---|---|
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU, UUID `GPU-62dea8e3-0b1e-758e-0e54-30f7b1a42f43` | Matched against CUDA device discovery |
| Driver / PyTorch / CUDA | 621.47 / 2.14.1+cu126 / 12.6 | Existing installation retained |
| Python / cuDNN | 3.13.5 / 91002 | Existing project `.venv` retained |
| Total GPU memory | 8188 MiB; PyTorch reports 8,585,216,000 bytes | Device capacity, not experiment peak |
| Free GPU memory | 7037 MiB at release preflight; earlier 7434 MiB | Above the 6000 MiB admission floor in these snapshots |
| Available host RAM | 2,502,828,032 bytes, approximately **2.33 GiB**, at release preflight | Below the **6 GiB available** admission floor |
| Free output disk | 139,509,612,544 bytes, approximately **129.93 GiB**, at release preflight | Above the 80 GiB admission floor; subsequent test evidence consumes additional space |
| GPU utilization / temperature / power | 0% / 52.55 °C / 2.84 W in the release snapshot | Discovery-time snapshot, **not training measurements** |
| GPU power limit | NVIDIA returned `[N/A]` | User-reported 132 W is not independently confirmed by this query |
| Epoch throughput / peak allocated and reserved training VRAM | **Unmeasured** | Training smoke blocked by RAM admission |
| Sustainable full-matrix duration / optimal thread count | **Unmeasured** | No extrapolation from tiny CUDA tests |

The host RAM and disk admission floors are conservative deployment policies, not measured worst-case requirements. Actual required VRAM, peak RAM, checkpoint storage growth and sustainable thermal behavior remain unknown until smoke runs execute. The default thread count of one preserves the existing Linux worker baseline; it is not claimed to maximize laptop throughput. Use the documented sequential full-epoch smoke comparisons at one, two and four CPU threads, then bind the chosen count in approval. No concurrent GPU workers are supported by this initial profile.

Remaining launch blockers:

1. Free enough host RAM for preflight to pass. No applications were closed automatically and no system settings were changed.
2. Run capacity smoke and successful full-epoch smoke across all 29 distinct configurations, including the four ResNet-18 configurations. Inspect epoch duration, allocator peaks, utilization, temperature, power, deterministic warnings and all failures. OOM stops execution; changing batch size, architecture or precision is prohibited.
3. Review and explicitly complete the local approval record. It must bind the full assignment, installed environment, package, selected thread count and successful full-epoch smoke report. The shipped template remains `approved=false`.

Preservation and identity:

- `src/`, `scripts/`, frozen scientific configurations, data manifests and the Linux deployment files were not edited. Original Linux manifest SHA256: `a538e24b4f7a7b3b4c6f8c494f94c8ca23e7930acb3d3e05065dbeb1e64d9f9d`.
- Verified training source SHA256 remains **`717070920cc0e6f7fce3e9e4f70cc79dc13b3ea7cc079062ef51949c9490a10e`**.
- Original Linux ZIP SHA256 still matches its historical sidecar: `50f6405ea46775546c00c9b60e643354aacbf44383e5ed3d36f0e844adaf99fe`.
- The additive Windows manifest and identity are `deployment/stage4/WINDOWS_PACKAGE_MANIFEST.json` and `WINDOWS_PACKAGE_IDENTITY.json`. Consult those files for the final Windows hash, rather than embedding a circular self-reference in this packaged report.
- The new archive is `stage4_windows4060_v1_20261210.zip`; its `.identity.json` sidecar records archive and manifest hashes and byte-verification status. It does not authorize training. Verification logs and future runtime evidence are exported separately through the documented raw-export command.

The frozen trainer's deterministic policy uses `warn_only=True`; that policy is retained. Exact synthetic CUDA checkpoint continuation passed on this machine, but this is not evidence of bitwise identity with Linux or across all scientific configurations. Official held-out test evaluation remains prohibited throughout this profile.
