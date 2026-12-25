"""Download, verify integrity, and pre-generate deterministic CIFAR-10 and CIFAR-100 splits."""

from __future__ import annotations

import argparse

from src.datasets.cifar import ensure_cifar_downloaded
from src.datasets.long_tailed import build_long_tailed_manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare CIFAR-10 and CIFAR-100 datasets and manifests.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=["cifar10", "cifar100"],
        help="Datasets to download and prepare.",
    )
    parser.add_argument(
        "--imbalance-ratios",
        nargs="+",
        type=float,
        default=[1.0, 10.0, 50.0, 100.0],
        help="Imbalance ratios to generate.",
    )
    parser.add_argument("--data-seed", type=int, default=42, help="Deterministic split seed.")
    parser.add_argument(
        "--include-controls",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Also generate size-matched balanced controls and class-rank permutation splits.",
    )
    parser.add_argument("--data-root", default="data/raw", help="Raw dataset cache directory.")
    parser.add_argument("--manifest-root", default="data/manifests", help="Manifest output directory.")
    args = parser.parse_args()

    manifests = []
    for ds in args.datasets:
        extracted = ensure_cifar_downloaded(ds, data_root=args.data_root)
        print(f"Verified raw dataset {ds} at {extracted}")
        ir_sizes: dict[float, int] = {}
        for ir in args.imbalance_ratios:
            m = build_long_tailed_manifest(
                dataset_name=ds,
                imbalance_ratio=ir,
                data_seed=args.data_seed,
                data_root=args.data_root,
                manifest_root=args.manifest_root,
                download=False,
            )
            manifests.append(m)
            ir_sizes[float(ir)] = int(m["train_size"])
            print(
                f"  Manifest: {m['manifest_dir']} | train={m['train_size']} "
                f"(max={m['n_max']}, min={m['n_min']}) | val={m['val_size']} | test={m['test_size']}"
            )

        if args.include_controls:
            for ir_ref in (10.0, 100.0):
                if ir_ref in ir_sizes:
                    m_ctrl = build_long_tailed_manifest(
                        dataset_name=ds,
                        imbalance_ratio=1.0,
                        data_seed=args.data_seed,
                        balanced_total_size=ir_sizes[ir_ref],
                        data_root=args.data_root,
                        manifest_root=args.manifest_root,
                        download=False,
                    )
                    manifests.append(m_ctrl)
                    print(
                        f"  Size-matched balanced control (matches IR={ir_ref:g}): "
                        f"{m_ctrl['manifest_dir']} | train={m_ctrl['train_size']}"
                    )

            m_perm = build_long_tailed_manifest(
                dataset_name=ds,
                imbalance_ratio=100.0,
                data_seed=args.data_seed,
                permute_classes=True,
                permute_seed=101,
                data_root=args.data_root,
                manifest_root=args.manifest_root,
                download=False,
            )
            manifests.append(m_perm)
            print(f"  Permuted-rank split: {m_perm['manifest_dir']} | train={m_perm['train_size']}")

    print(f"Prepared {len(manifests)} dataset manifests successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
