"""Held-out test evaluation, Mean ± SD aggregation, and 300-DPI figure exports."""

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
import torch

from oscc_study.data_pipeline import get_test_loader
from oscc_study.paths import (
    EXPERIMENTS,
    FIGURES_DIR,
    MAGNIFICATIONS,
    METRICS_DIR,
    MODELS,
    MODELS_DIR,
    PRIMARY_CONDITIONS,
)
from oscc_study.training import build_model

# Ordered list of test evaluation metrics reported across all conditions.
METRIC_COLS = [
    "Accuracy",
    "Precision",
    "Recall",
    "Specificity",
    "OSCC_F1",
    "Normal_F1",
    "Macro_F1",
    "ROC_AUC",
]


# Evaluate one saved checkpoint on its held-out test split and return metrics.
def evaluate_single_run(
    model_name: str,
    magnification: str,
    mode: str,
    seed: int,
    device: torch.device,
) -> Tuple[Dict[str, object], np.ndarray, np.ndarray, np.ndarray]:
    """Load one best-validation checkpoint and compute held-out test metrics."""
    exp_id = f"{model_name}_{magnification}_{mode}_seed{seed}"
    ckpt_path = MODELS_DIR / f"{exp_id}_best.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

    # Load strictly the held-out test split via the shared deterministic loader.
    test_loader, _ = get_test_loader(magnification, batch_size=16)

    # Restore model architecture and best validation weights safely.
    model = build_model(
        model_name=model_name,
        num_classes=2,
        freeze_backbone=(mode == "frozen"),
    ).to(device)
    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=True)
    state_dict = (
        checkpoint["model_state_dict"]
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
        else checkpoint
    )
    model.load_state_dict(state_dict)
    model.eval()

    # Collect ground-truth labels, hard predictions, and OSCC class probabilities.
    y_true: List[int] = []
    y_pred: List[int] = []
    y_prob: List[float] = []
    with torch.no_grad():
        for images, labels in test_loader:
            logits = model(images.to(device))
            probs = torch.softmax(logits, dim=1)[:, 1].cpu().numpy()
            preds = logits.argmax(dim=1).cpu().numpy()
            y_true.extend(labels.numpy())
            y_pred.extend(preds)
            y_prob.extend(probs)

    y_true_arr = np.array(y_true)
    y_pred_arr = np.array(y_pred)
    y_prob_arr = np.array(y_prob)

    # Compute confusion matrix counts and binary metrics with OSCC (1) as positive.
    tn, fp, fn, tp = confusion_matrix(
        y_true_arr,
        y_pred_arr,
        labels=[0, 1],
    ).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    record: Dict[str, object] = {
        "Experiment": exp_id,
        "Model": model_name,
        "Magnification": magnification,
        "Mode": mode,
        "Seed": seed,
        "Accuracy": accuracy_score(y_true_arr, y_pred_arr),
        "Precision": precision_score(
            y_true_arr,
            y_pred_arr,
            pos_label=1,
            zero_division=0,
        ),
        "Recall": recall_score(
            y_true_arr,
            y_pred_arr,
            pos_label=1,
            zero_division=0,
        ),
        "Specificity": specificity,
        "OSCC_F1": f1_score(
            y_true_arr,
            y_pred_arr,
            pos_label=1,
            zero_division=0,
        ),
        "Normal_F1": f1_score(
            y_true_arr,
            y_pred_arr,
            pos_label=0,
            zero_division=0,
        ),
        "Macro_F1": f1_score(
            y_true_arr,
            y_pred_arr,
            average="macro",
            zero_division=0,
        ),
        "ROC_AUC": roc_auc_score(y_true_arr, y_prob_arr),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }
    cm_matrix = np.array([[tn, fp], [fn, tp]])
    return record, y_true_arr, y_prob_arr, cm_matrix


# Evaluate all 14 checkpoints, export summary CSVs, and return plotting payloads.
def run_test_evaluation() -> Tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    Dict[Tuple[str, str], np.ndarray],
    Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray, float]],
]:
    """Run held-out test evaluation across all 14 runs and save CSV summaries."""
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Report exact held-out test set class counts for each magnification.
    print("Held-out test set verification:")
    for mag in MAGNIFICATIONS:
        _, df_test = get_test_loader(mag, batch_size=16)
        counts = df_test["label"].value_counts().to_dict()
        print(
            f" - {mag}: {len(df_test)} images "
            f"(Normal={counts.get('Normal', 0)}, OSCC={counts.get('OSCC', 0)})"
        )

    records: List[Dict[str, object]] = []
    roc_data: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray, float]] = {}
    cm_data: Dict[Tuple[str, str], np.ndarray] = {}

    # Evaluate every experiment defined in the shared EXPERIMENTS schedule.
    for model_name, mag, mode, seed in EXPERIMENTS:
        rec, y_true, y_prob, cm = evaluate_single_run(
            model_name,
            mag,
            mode,
            seed,
            device,
        )
        records.append(rec)

        # Store seed=42 fine-tuned outputs for confusion-matrix and ROC figures.
        if seed == 42 and mode == "finetune":
            roc_data[(model_name, mag)] = (y_true, y_prob, float(rec["ROC_AUC"]))
            cm_data[(model_name, mag)] = cm

    # Save the complete 14-run per-experiment test evaluation table.
    df_runs = pd.DataFrame(records)
    df_runs.to_csv(
        METRICS_DIR / "test_results_all_runs.csv",
        index=False,
        encoding="utf-8",
    )

    # Aggregate Mean ± SD across random seeds for every experimental condition.
    summary_rows: List[Dict[str, object]] = []
    for (model_name, mag, mode), grp in df_runs.groupby(
        ["Model", "Magnification", "Mode"],
        sort=False,
    ):
        row: Dict[str, object] = {
            "Model": model_name,
            "Magnification": mag,
            "Mode": mode,
            "Runs": len(grp),
        }
        for col in METRIC_COLS:
            mean_val = grp[col].mean()
            sd_val = grp[col].std(ddof=1) if len(grp) > 1 else 0.0
            row[col] = (
                f"{mean_val:.4f} ± {sd_val:.4f}"
                if len(grp) > 1
                else f"{mean_val:.4f}"
            )
        summary_rows.append(row)

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(
        METRICS_DIR / "results_all_conditions.csv",
        index=False,
        encoding="utf-8",
    )

    # Compute the architecture-wise magnification delta (400x - 100x) for RQ2.
    ft_runs = df_runs[df_runs["Mode"] == "finetune"]
    rq2_rows: List[Dict[str, object]] = []
    for model_name in MODELS:
        m100 = ft_runs[
            (ft_runs["Model"] == model_name)
            & (ft_runs["Magnification"] == "100x")
        ][METRIC_COLS].mean()
        m400 = ft_runs[
            (ft_runs["Model"] == model_name)
            & (ft_runs["Magnification"] == "400x")
        ][METRIC_COLS].mean()
        delta = (m400 - m100).to_dict()
        delta["Model"] = model_name
        rq2_rows.append(delta)

    df_rq2 = pd.DataFrame(rq2_rows)[["Model"] + METRIC_COLS]
    df_rq2.to_csv(
        METRICS_DIR / "rq2_magnification_delta.csv",
        index=False,
        encoding="utf-8",
    )

    return df_runs, df_summary, df_rq2, cm_data, roc_data


# Plot and save the 2x2 held-out test confusion matrices for seed=42 primary runs.
def plot_confusion_matrices(
    cm_data: Dict[Tuple[str, str], np.ndarray],
    show: bool = True,
) -> Path:
    """Render and export 2x2 confusion matrices at 300 DPI."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), dpi=300)

    # Draw one annotated heatmap per model-magnification condition.
    for ax, (model_name, mag) in zip(axes.flat, PRIMARY_CONDITIONS):
        sns.heatmap(
            cm_data[(model_name, mag)],
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=ax,
            xticklabels=["Normal", "OSCC"],
            yticklabels=["Normal", "OSCC"],
            annot_kws={"size": 13},
        )
        ax.set_title(
            f"{model_name} - {mag} (Test, seed=42)",
            fontsize=11,
            fontweight="bold",
        )
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")

    fig.tight_layout()
    out_path = FIGURES_DIR / "confusion_matrices_test.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return out_path


# Plot and save combined held-out test ROC curves for the four primary conditions.
def plot_roc_curves(
    roc_data: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray, float]],
    show: bool = True,
) -> Path:
    """Render and export combined test ROC curves at 300 DPI."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7, 6), dpi=300)

    # Overlay one ROC curve per model and magnification pair.
    for model_name, mag in PRIMARY_CONDITIONS:
        y_true, y_prob, auc_val = roc_data[(model_name, mag)]
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        ax.plot(fpr, tpr, lw=2, label=f"{model_name} {mag} (AUC = {auc_val:.4f})")

    # Add diagonal chance reference line and axis labels.
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random Chance (AUC = 0.50)")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Recall / Sensitivity)")
    ax.set_title("ROC Curves on Held-Out Test Set (seed=42)", fontweight="bold")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    out_path = FIGURES_DIR / "roc_curves_test.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return out_path


# Plot dual-axis train/val loss (left) and train/val macro-F1 (right) curves.
def plot_training_curves(seed: int = 42, show: bool = True) -> Path:
    """Render and export dual y-axis training and validation curves at 300 DPI."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), dpi=300)

    # Plot loss on the left y-axis and macro-F1 on the right y-axis per panel.
    for ax_loss, (model_name, mag) in zip(axes.flat, PRIMARY_CONDITIONS):
        hist_path = (
            METRICS_DIR / f"{model_name}_{mag}_finetune_seed{seed}_history.csv"
        )
        df_hist = pd.read_csv(hist_path)

        # Left y-axis: training and validation cross-entropy loss.
        line_tr_loss = ax_loss.plot(
            df_hist["epoch"],
            df_hist["train_loss"],
            color="tab:blue",
            linestyle="--",
            linewidth=1.6,
            label="Train Loss",
        )
        line_va_loss = ax_loss.plot(
            df_hist["epoch"],
            df_hist["val_loss"],
            color="tab:orange",
            linestyle="-",
            linewidth=2.0,
            label="Val Loss",
        )
        ax_loss.set_xlabel("Epoch")
        ax_loss.set_ylabel("Loss", color="tab:blue")
        ax_loss.tick_params(axis="y", labelcolor="tab:blue")
        ax_loss.grid(alpha=0.3)

        # Right y-axis: training and validation macro-F1 bounded in [0, 1].
        ax_f1 = ax_loss.twinx()
        line_tr_f1 = ax_f1.plot(
            df_hist["epoch"],
            df_hist["train_macro_f1"],
            color="tab:green",
            linestyle="--",
            linewidth=1.6,
            label="Train Macro-F1",
        )
        line_va_f1 = ax_f1.plot(
            df_hist["epoch"],
            df_hist["val_macro_f1"],
            color="tab:red",
            linestyle="-",
            linewidth=2.0,
            label="Val Macro-F1",
        )
        ax_f1.set_ylabel("Macro-F1", color="tab:red")
        ax_f1.tick_params(axis="y", labelcolor="tab:red")
        ax_f1.set_ylim(0.0, 1.05)

        # Combine handles from both axes into one unified legend.
        lines = line_tr_loss + line_va_loss + line_tr_f1 + line_va_f1
        labels = [line.get_label() for line in lines]
        ax_loss.legend(lines, labels, loc="center right", fontsize=8)
        ax_loss.set_title(
            f"{model_name} - {mag} (seed={seed})",
            fontsize=11,
            fontweight="bold",
        )

    fig.tight_layout()
    out_path = FIGURES_DIR / f"training_curves_seed{seed}.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return out_path


# Plot grouped Mean ± SD bars for magnification comparison and frozen ablation.
def plot_performance_comparison(show: bool = True) -> Path:
    """Render and export a 2-panel 300-DPI Mean ± SD comparison figure."""
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    df_runs = pd.read_csv(METRICS_DIR / "test_results_all_runs.csv")
    ft_runs = df_runs[df_runs["Mode"] == "finetune"]
    fr_runs = df_runs[df_runs["Mode"] == "frozen"]

    fig, (ax_mag, ax_abl) = plt.subplots(
        1,
        2,
        figsize=(14.5, 6.0),
        dpi=300,
        gridspec_kw={"width_ratios": [1.65, 1.0]},
    )

    # Panel (a): 3-seed Mean ± SD comparison across 100x vs. 400x fine-tuned runs.
    panel_a_metrics = ["Accuracy", "Specificity", "Macro_F1", "ROC_AUC"]
    panel_a_labels = ["Accuracy", "Specificity", "Macro-F1", "ROC-AUC"]
    series_spec = [
        ("ResNet50", "100x", "ResNet50 (100\u00d7)", "#1F5A96"),
        ("ResNet50", "400x", "ResNet50 (400\u00d7)", "#8EB8DC"),
        ("EfficientNetB0", "100x", "EfficientNetB0 (100\u00d7)", "#0F7B6C"),
        ("EfficientNetB0", "400x", "EfficientNetB0 (400\u00d7)", "#7ECBA9"),
    ]
    x_pos = np.arange(len(panel_a_metrics))
    bar_w = 0.19

    for idx, (model_name, mag, label, color) in enumerate(series_spec):
        subset = ft_runs[
            (ft_runs["Model"] == model_name) & (ft_runs["Magnification"] == mag)
        ]
        means = [float(subset[m].mean()) for m in panel_a_metrics]
        sds = [float(subset[m].std(ddof=1)) for m in panel_a_metrics]
        # Clamp upper error bars at 1.0 so bounded metrics never visually exceed 1.0.
        upper_errs = [min(sd, max(0.0, 1.0 - m)) for m, sd in zip(means, sds)]
        offsets = x_pos + (idx - 1.5) * bar_w
        bars = ax_mag.bar(
            offsets,
            means,
            width=bar_w,
            yerr=[sds, upper_errs],
            capsize=3,
            color=color,
            edgecolor="#222222",
            linewidth=0.6,
            error_kw={"elinewidth": 1.0, "ecolor": "#222222"},
            label=label,
            zorder=3,
        )
        for bar, mean_val, up_err in zip(bars, means, upper_errs):
            ax_mag.text(
                bar.get_x() + bar.get_width() / 2.0,
                mean_val + up_err + 0.008,
                f"{mean_val:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color="#222222",
            )

    ax_mag.set_xticks(x_pos)
    ax_mag.set_xticklabels(panel_a_labels, fontsize=10, fontweight="bold")
    ax_mag.set_ylim(0.70, 1.055)
    ax_mag.set_yticks([0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 1.00])
    ax_mag.set_ylabel("Held-Out Test Score", fontsize=10, fontweight="bold")
    ax_mag.set_title(
        "(a) Magnification & Architecture Effect (Full Fine-Tuning, 3-Seed Mean \u00b1 SD)",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    ax_mag.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax_mag.spines["top"].set_visible(False)
    ax_mag.spines["right"].set_visible(False)
    ax_mag.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.11),
        ncol=4,
        frameon=False,
        fontsize=8.6,
    )

    # Panel (b): Full fine-tuning vs. frozen-backbone ablation at 100x.
    abl_groups = ["ResNet50 (100\u00d7)", "EfficientNetB0 (100\u00d7)"]
    x_abl = np.arange(len(abl_groups))
    w_abl = 0.19

    ft_f1_means, ft_f1_sds, fr_f1_vals = [], [], []
    ft_auc_means, ft_auc_sds, fr_auc_vals = [], [], []
    for model_name in MODELS:
        s_ft = ft_runs[
            (ft_runs["Model"] == model_name) & (ft_runs["Magnification"] == "100x")
        ]
        s_fr = fr_runs[
            (fr_runs["Model"] == model_name) & (fr_runs["Magnification"] == "100x")
        ]
        ft_f1_means.append(float(s_ft["Macro_F1"].mean()))
        ft_f1_sds.append(float(s_ft["Macro_F1"].std(ddof=1)))
        fr_f1_vals.append(float(s_fr["Macro_F1"].iloc[0]))
        ft_auc_means.append(float(s_ft["ROC_AUC"].mean()))
        ft_auc_sds.append(float(s_ft["ROC_AUC"].std(ddof=1)))
        fr_auc_vals.append(float(s_fr["ROC_AUC"].iloc[0]))

    abl_bars = [
        (x_abl - 1.5 * w_abl, ft_f1_means, ft_f1_sds, "#0F7B6C", "Fine-Tuned Macro-F1"),
        (x_abl - 0.5 * w_abl, fr_f1_vals, None, "#D97757", "Frozen Macro-F1"),
        (x_abl + 0.5 * w_abl, ft_auc_means, ft_auc_sds, "#1F5A96", "Fine-Tuned ROC-AUC"),
        (x_abl + 1.5 * w_abl, fr_auc_vals, None, "#A8BDD4", "Frozen ROC-AUC"),
    ]
    for positions, vals, errs, color, label in abl_bars:
        if errs is not None:
            up_errs = [min(sd, max(0.0, 1.0 - m)) for m, sd in zip(vals, errs)]
            yerr_arg = [errs, up_errs]
        else:
            up_errs = [0.0] * len(vals)
            yerr_arg = None
        bars = ax_abl.bar(
            positions,
            vals,
            width=w_abl,
            yerr=yerr_arg,
            capsize=3 if errs is not None else 0,
            color=color,
            edgecolor="#222222",
            linewidth=0.6,
            error_kw={"elinewidth": 1.0, "ecolor": "#222222"},
            label=label,
            zorder=3,
        )
        for bar, val, up_pad in zip(bars, vals, up_errs):
            ax_abl.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + up_pad + 0.008,
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=7.6,
                fontweight="bold",
                color="#222222",
            )

    ax_abl.set_xticks(x_abl)
    ax_abl.set_xticklabels(abl_groups, fontsize=10, fontweight="bold")
    ax_abl.set_ylim(0.55, 1.055)
    ax_abl.set_yticks([0.60, 0.70, 0.80, 0.90, 1.00])
    ax_abl.set_ylabel("Held-Out Test Score", fontsize=10, fontweight="bold")
    ax_abl.set_title(
        "(b) Full Fine-Tuning vs. Frozen Backbone (100\u00d7)",
        fontsize=10.5,
        fontweight="bold",
        pad=10,
    )
    ax_abl.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax_abl.spines["top"].set_visible(False)
    ax_abl.spines["right"].set_visible(False)
    ax_abl.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.11),
        ncol=2,
        frameon=False,
        fontsize=8.6,
    )

    fig.tight_layout()
    out_path = FIGURES_DIR / "performance_comparison_test.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    return out_path
