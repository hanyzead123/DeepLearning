"""Publication-quality figure generation with strict stage and setting isolation."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from src.analysis.aggregation import compute_matched_disparity_df

sns.set_theme(style="whitegrid", context="paper", font_scale=1.1)
plt.rcParams["figure.dpi"] = 300
plt.rcParams["savefig.dpi"] = 300
plt.rcParams["font.family"] = "sans-serif"


def _save_figure(fig: plt.Figure, out_dir: Path, stem: str, plot_df: pd.DataFrame | None = None) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    saved: list[str] = []
    for ext in ("png", "pdf", "svg"):
        p = out_dir / f"{stem}.{ext}"
        fig.savefig(p, bbox_inches="tight", dpi=300)
        saved.append(str(p))
    if plot_df is not None:
        csv_p = out_dir / f"{stem}_data.csv"
        plot_df.to_csv(csv_p, index=False)
        saved.append(str(csv_p))
    plt.close(fig)
    return saved


def plot_class_distributions(manifests_dir: str | Path, fig_dir: Path) -> list[str]:
    """Figure 1: Training class distributions across prepared manifests."""
    m_root = Path(manifests_dir)
    if not m_root.exists():
        return []
    rows = []
    for sub in sorted(m_root.iterdir()):
        mf = sub / "dataset_manifest.json"
        cd = sub / "class_distribution.csv"
        if mf.exists() and cd.exists():
            meta = json.loads(mf.read_text(encoding="utf-8"))
            df = pd.read_csv(cd)
            df["dataset"] = meta["dataset"]
            df["imbalance_ratio"] = meta["imbalance_ratio"]
            df["manifest_id"] = meta.get("manifest_id", sub.name)
            df["split_label"] = meta.get("manifest_id", f"{meta['dataset'].upper()} (IR={meta['imbalance_ratio']:g})")
            rows.append(df)
    if not rows:
        return []

    all_df = pd.concat(rows, ignore_index=True)
    generated: list[str] = []
    for ds_name, ds_df in all_df.groupby("dataset"):
        fig, ax = plt.subplots(figsize=(8.0, 4.4))
        for label, g in ds_df.groupby("split_label"):
            g_sorted = g.sort_values("rank")
            ax.plot(
                g_sorted["rank"],
                g_sorted["train_count"],
                marker="o" if len(g_sorted) <= 20 else None,
                label=label,
            )
        ax.set_yscale("log")
        ax.set_xlabel("Class Frequency Rank (0 = Head, Highest = Tail)")
        ax.set_ylabel("Training Sample Count (log scale)")
        ax.set_title(f"Training Class Distributions ({ds_name.upper()})")
        ax.legend(fontsize=7, frameon=True)
        generated.extend(_save_figure(fig, fig_dir, f"fig01_class_distribution_{ds_name}", ds_df))
    return generated


def generate_all_figures(
    runs_dir: str | Path = "results/runs",
    aggregated_dir: str | Path = "results/aggregated",
    manifests_dir: str | Path = "data/manifests",
    figures_dir: str | Path = "results/figures",
    stage_filter: str | None = None,
) -> list[str]:
    """Generate paper figures strictly stratified by stage, dataset manifest, model, and budget."""
    fig_root = Path(figures_dir)
    runs_root = Path(runs_dir)
    agg_root = Path(aggregated_dir)
    generated: list[str] = []

    generated.extend(plot_class_distributions(manifests_dir, fig_root))

    all_runs_path = agg_root / "all_runs.csv"
    if not all_runs_path.exists():
        return generated
    runs_df = pd.read_csv(all_runs_path)
    if stage_filter is not None and not runs_df.empty and "stage" in runs_df.columns:
        runs_df = runs_df[runs_df["stage"] == stage_filter]
    if runs_df.empty:
        return generated

    # 2. Learning curves (strictly per stage, dataset, ir, manifest, model, epochs)
    epoch_frames = []
    for _, r in runs_df.iterrows():
        ep_p = runs_root / r["run_id"] / "epoch_metrics.csv"
        if ep_p.exists():
            ep = pd.read_csv(ep_p)
            for col in ("run_id", "stage", "dataset", "imbalance_ratio", "manifest_id", "model", "epochs", "method", "retention_ratio"):
                ep[col] = r[col]
            epoch_frames.append(ep)
    if epoch_frames:
        ep_all = pd.concat(epoch_frames, ignore_index=True)
        for (stg, ds, ir, mid, mdl, ep_cnt), g in ep_all.groupby(
            ["stage", "dataset", "imbalance_ratio", "manifest_id", "model", "epochs"]
        ):
            fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
            for (mth, ret), mg in g.groupby(["method", "retention_ratio"]):
                lbl = f"{mth} ({ret*100:g}%)"
                summary = mg.groupby("epoch")[["val_loss", "val_tail_accuracy"]].mean().reset_index()
                axes[0].plot(summary["epoch"], summary["val_loss"], label=lbl)
                axes[1].plot(summary["epoch"], summary["val_tail_accuracy"] * 100.0, label=lbl)
            axes[0].set_title(f"[{stg}] Val Loss ({mid}, {mdl}, {int(ep_cnt)}ep)")
            axes[0].set_xlabel("Epoch")
            axes[0].set_ylabel("Validation Loss")
            axes[1].set_title(f"[{stg}] Val Tail Acc ({mid}, {mdl}, {int(ep_cnt)}ep)")
            axes[1].set_xlabel("Epoch")
            axes[1].set_ylabel("Tail Accuracy (%)")
            axes[1].legend(fontsize=7, ncol=2)
            generated.extend(
                _save_figure(fig, fig_root, f"fig02_learning_curves_{stg}_{mid}_{mdl}_{int(ep_cnt)}ep", g)
            )

    # 3, 4, 5, 7, 13, 14, 15. Stratified strictly by stage + manifest + model + epochs
    for (stg, ds, ir, mid, mdl, ep_cnt), g in runs_df.groupby(
        ["stage", "dataset", "imbalance_ratio", "manifest_id", "model", "epochs"]
    ):
        agg_g = (
            g.groupby(["method", "retention_ratio"], dropna=False)[
                ["test_overall_accuracy", "test_tail_accuracy", "test_head_accuracy"]
            ]
            .agg(["mean", "std"])
            .reset_index()
        )
        agg_g.columns = [f"{c[0]}_{c[1]}" if c[1] else c[0] for c in agg_g.columns]

        # Fig 3: Overall accuracy vs retention
        fig, ax = plt.subplots(figsize=(6.8, 4.2))
        for mth, mg in agg_g.groupby("method"):
            mg = mg.sort_values("retention_ratio")
            ax.errorbar(
                mg["retention_ratio"] * 100.0,
                mg["test_overall_accuracy_mean"] * 100.0,
                yerr=mg["test_overall_accuracy_std"].fillna(0.0) * 100.0,
                marker="o",
                capsize=3,
                label=mth,
            )
        ax.set_xscale("log")
        ax.set_xlabel("Gradient Retention Ratio (%)")
        ax.set_ylabel("Overall Test Accuracy (%)")
        ax.set_title(f"[{stg}] Overall Acc vs. Retention ({mid}, {mdl})")
        ax.legend()
        generated.extend(_save_figure(fig, fig_root, f"fig03_overall_vs_retention_{stg}_{mid}_{mdl}", agg_g))

        # Fig 4: Tail accuracy vs retention
        fig, ax = plt.subplots(figsize=(6.8, 4.2))
        for mth, mg in agg_g.groupby("method"):
            mg = mg.sort_values("retention_ratio")
            ax.errorbar(
                mg["retention_ratio"] * 100.0,
                mg["test_tail_accuracy_mean"] * 100.0,
                yerr=mg["test_tail_accuracy_std"].fillna(0.0) * 100.0,
                marker="s",
                capsize=3,
                label=mth,
            )
        ax.set_xscale("log")
        ax.set_xlabel("Gradient Retention Ratio (%)")
        ax.set_ylabel("Tail Test Accuracy (%)")
        ax.set_title(f"[{stg}] Tail Acc vs. Retention ({mid}, {mdl})")
        ax.legend()
        generated.extend(_save_figure(fig, fig_root, f"fig04_tail_vs_retention_{stg}_{mid}_{mdl}", agg_g))

        # Fig 5: Head vs Tail bar chart
        fig, ax = plt.subplots(figsize=(8.0, 4.5))
        plot_rows = []
        for _, r in agg_g.iterrows():
            label = f"{r['method']}\n({r['retention_ratio']*100:g}%)"
            plot_rows.append({"Condition": label, "Group": "Head", "Accuracy (%)": r["test_head_accuracy_mean"] * 100.0})
            plot_rows.append({"Condition": label, "Group": "Tail", "Accuracy (%)": r["test_tail_accuracy_mean"] * 100.0})
        ht_df = pd.DataFrame(plot_rows)
        sns.barplot(data=ht_df, x="Condition", y="Accuracy (%)", hue="Group", ax=ax)
        ax.set_title(f"[{stg}] Head vs. Tail Accuracy ({mid}, {mdl})")
        ax.tick_params(axis="x", rotation=30)
        generated.extend(_save_figure(fig, fig_root, f"fig05_head_vs_tail_{stg}_{mid}_{mdl}", ht_df))

        # Fig 7 & 15: Tail accuracy vs estimated communication payload (per context!)
        fig, ax = plt.subplots(figsize=(7.0, 4.5))
        pareto_df = (
            g.groupby(["method", "retention_ratio"], dropna=False)[
                ["estimated_transmitted_bytes", "test_tail_accuracy", "test_overall_accuracy"]
            ]
            .mean()
            .reset_index()
        )
        for mth, mg in pareto_df.groupby("method"):
            mg = mg.sort_values("estimated_transmitted_bytes")
            ax.plot(
                mg["estimated_transmitted_bytes"] / 1024.0,
                mg["test_tail_accuracy"] * 100.0,
                marker="o",
                label=mth,
            )
        ax.set_xscale("log")
        ax.set_xlabel("Estimated Communication Payload per Step (KiB, log scale)")
        ax.set_ylabel("Tail Test Accuracy (%)")
        ax.set_title(f"[{stg}] Tail Acc vs. Estimated Payload ({mid}, {mdl})")
        ax.legend()
        generated.extend(_save_figure(fig, fig_root, f"fig07_tail_vs_comm_pareto_{stg}_{mid}_{mdl}", pareto_df))

        # Fig 13 & 14: Runtime & GPU memory per context
        sys_df = (
            g.groupby(["method", "retention_ratio"], dropna=False)[
                ["mean_epoch_duration_sec", "max_gpu_memory_allocated_mb"]
            ]
            .mean()
            .reset_index()
        )
        sys_df["Condition"] = sys_df.apply(
            lambda x: f"{x['method']} ({x['retention_ratio']*100:g}%)", axis=1
        )
        fig, ax = plt.subplots(figsize=(8.0, 4.2))
        sns.barplot(data=sys_df, x="Condition", y="mean_epoch_duration_sec", ax=ax, color="#4C72B0")
        ax.set_ylabel("Mean Epoch Duration (s)")
        ax.set_title(f"[{stg}] Runtime Overhead ({mid}, {mdl})")
        ax.tick_params(axis="x", rotation=30)
        generated.extend(_save_figure(fig, fig_root, f"fig13_runtime_overhead_{stg}_{mid}_{mdl}", sys_df))

        fig, ax = plt.subplots(figsize=(8.0, 4.2))
        sns.barplot(data=sys_df, x="Condition", y="max_gpu_memory_allocated_mb", ax=ax, color="#55A868")
        ax.set_ylabel("Peak GPU Memory Allocated (MiB)")
        ax.set_title(f"[{stg}] Peak GPU Memory ({mid}, {mdl})")
        ax.tick_params(axis="x", rotation=30)
        generated.extend(_save_figure(fig, fig_root, f"fig14_gpu_memory_{stg}_{mid}_{mdl}", sys_df))

    # 6. Compression-induced disparity (strictly matched per stage & dataset & model & epochs)
    disp_df = compute_matched_disparity_df(runs_df)
    if not disp_df.empty:
        for (stg, ds, mdl, ep_cnt), dg in disp_df.groupby(["stage", "dataset", "model", "epochs"]):
            fig, ax = plt.subplots(figsize=(8.2, 4.5))
            dg = dg.copy()
            dg["Condition"] = dg.apply(lambda x: f"{x['method']} ({x['retention_ratio']*100:g}%)", axis=1)
            sns.barplot(
                data=dg,
                x="Condition",
                y="compression_disparity_pp",
                hue="imbalance_ratio",
                errorbar="sd" if dg["seed"].nunique() > 1 else None,
                ax=ax,
            )
            ax.axhline(0.0, color="black", linestyle="--", linewidth=1)
            ax.set_ylabel("Compression Disparity (TailDrop - HeadDrop, pp)")
            ax.set_title(f"[{stg}] Compression-Induced Minority Disparity ({ds.upper()}, {mdl}, {int(ep_cnt)}ep)")
            ax.tick_params(axis="x", rotation=30)
            generated.extend(_save_figure(fig, fig_root, f"fig06_compression_disparity_{stg}_{ds}_{mdl}_{int(ep_cnt)}ep", dg))

    # 8. Per-class accuracy heatmap (stratified by stage, manifest, model, epochs)
    pc_path = agg_root / "per_class_results.csv"
    if pc_path.exists():
        pc_df = pd.read_csv(pc_path)
        if stage_filter is not None and not pc_df.empty and "stage" in pc_df.columns:
            pc_df = pc_df[pc_df["stage"] == stage_filter]
        if not pc_df.empty:
            for (stg, mid, mdl), g in pc_df.groupby(["stage", "manifest_id", "model"]):
                if g["class_id"].nunique() <= 20:
                    g = g.copy()
                    g["cond"] = g.apply(lambda r: f"{r['method']} ({r['retention_ratio']*100:g}%)", axis=1)
                    piv = g.pivot_table(index="cond", columns="class_id", values="accuracy", aggfunc="mean") * 100.0
                    fig, ax = plt.subplots(figsize=(8.8, max(3.5, 0.52 * len(piv))))
                    sns.heatmap(piv, annot=True, fmt=".1f", cmap="YlGnBu", ax=ax)
                    ax.set_title(f"[{stg}] Per-Class Test Accuracy (%) ({mid}, {mdl})")
                    ax.set_xlabel("Class ID")
                    generated.extend(_save_figure(fig, fig_root, f"fig08_per_class_heatmap_{stg}_{mid}_{mdl}", piv.reset_index()))

    # 9, 10, 11. Gradient diagnostics stratified by stage, manifest, model, retention_ratio
    ga_path = agg_root / "gradient_analysis.csv"
    if ga_path.exists():
        ga_df = pd.read_csv(ga_path)
        if stage_filter is not None and not ga_df.empty and "stage" in ga_df.columns:
            ga_df = ga_df[ga_df["stage"] == stage_filter]
        if not ga_df.empty:
            for (stg, mid, mdl, ret), g in ga_df.groupby(["stage", "manifest_id", "model", "retention_ratio"]):
                mean_ga = g.groupby(["method", "epoch"])[
                    ["head_energy_retention", "tail_energy_retention", "relative_error_mean", "residual_l2_mean"]
                ].mean().reset_index()

                fig, ax = plt.subplots(figsize=(7.5, 4.4))
                for mth, mg in mean_ga.groupby("method"):
                    ax.plot(mg["epoch"], mg["head_energy_retention"], linestyle="-", label=f"{mth} (Head)")
                    ax.plot(mg["epoch"], mg["tail_energy_retention"], linestyle="--", label=f"{mth} (Tail)")
                ax.set_xlabel("Epoch")
                ax.set_ylabel("Gradient Energy Retention Ratio")
                ax.set_title(f"[{stg}] Head vs. Tail Energy Retention ({mid}, {mdl}, r={ret:g})")
                ax.legend(fontsize=7, ncol=2)
                generated.extend(_save_figure(fig, fig_root, f"fig09_gradient_energy_retention_{stg}_{mid}_{mdl}_r{ret:g}", mean_ga))

                fig, ax = plt.subplots(figsize=(7.0, 4.2))
                for mth, mg in mean_ga.groupby("method"):
                    ax.plot(mg["epoch"], mg["relative_error_mean"], label=mth)
                ax.set_xlabel("Epoch")
                ax.set_ylabel("Relative Reconstruction Error")
                ax.set_title(f"[{stg}] Reconstruction Error ({mid}, {mdl}, r={ret:g})")
                ax.legend()
                generated.extend(_save_figure(fig, fig_root, f"fig10_reconstruction_error_{stg}_{mid}_{mdl}_r{ret:g}", mean_ga))

                fig, ax = plt.subplots(figsize=(7.0, 4.2))
                for mth, mg in mean_ga.groupby("method"):
                    ax.plot(mg["epoch"], mg["residual_l2_mean"], label=mth)
                ax.set_xlabel("Epoch")
                ax.set_ylabel("Error-Feedback Residual L2 Norm")
                ax.set_title(f"[{stg}] Residual Magnitude ({mid}, {mdl}, r={ret:g})")
                ax.legend()
                generated.extend(_save_figure(fig, fig_root, f"fig11_residual_magnitude_{stg}_{mid}_{mdl}_r{ret:g}", mean_ga))

    # 12. MSGC Ablation results (distinctly separating ablation axes)
    abl_df = runs_df[runs_df["stage"] == "ablation"]
    if not abl_df.empty and abl_df["alpha"].notna().any():
        # Filter to canonical alpha sweep (beta=0.95, update_freq=1, norm_mode=l2, use_error_feedback=True, variant=score)
        alpha_sweep = abl_df[
            (abl_df["beta"] == 0.95)
            & (abl_df["update_freq"] == 1)
            & (abl_df["norm_mode"] == "l2")
            & (abl_df["use_error_feedback"] == True)
            & (abl_df["msgc_variant"] == "score")
        ]
        if not alpha_sweep.empty:
            fig, ax = plt.subplots(figsize=(6.8, 4.2))
            sub = alpha_sweep.groupby("alpha")[["test_tail_accuracy", "test_overall_accuracy"]].mean().reset_index()
            ax.plot(sub["alpha"], sub["test_tail_accuracy"] * 100.0, marker="o", label="Tail Accuracy (%)")
            ax.plot(sub["alpha"], sub["test_overall_accuracy"] * 100.0, marker="s", label="Overall Accuracy (%)")
            ax.set_xlabel("MSGC Minority Weight (alpha)")
            ax.set_ylabel("Test Accuracy (%)")
            ax.set_title("MSGC Ablation: Effect of Alpha (beta=0.95, freq=1, l2, EF)")
            ax.legend()
            generated.extend(_save_figure(fig, fig_root, "fig12_msgc_ablation_alpha", sub))

    # 16. Selected confusion matrices (up to 4 per stage)
    for stg, sg in runs_df.groupby("stage"):
        for _, r in sg.head(4).iterrows():
            cm_p = runs_root / r["run_id"] / "confusion_matrix.csv"
            if cm_p.exists():
                cm_df = pd.read_csv(cm_p).set_index("true_class")
                if cm_df.shape[0] <= 20:
                    fig, ax = plt.subplots(figsize=(5.5, 4.8))
                    sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues", ax=ax)
                    ax.set_title(f"Confusion Matrix: {r['run_id']}")
                    generated.extend(_save_figure(fig, fig_root, f"fig16_cm_{r['run_id']}", cm_df.reset_index()))

    return generated
