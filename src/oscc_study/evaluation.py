"""Held-out test evaluation, statistical aggregation, and figure generation."""

from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from torch.utils.data import DataLoader

from oscc_study.data_pipeline import EVAL_TRANSFORM, LABEL_MAP, OSCCDataset
from oscc_study.paths import AUDIT_DIR, LOCAL_ROOT, METRICS_DIR, MODELS_DIR, PROJECT_DIR
from oscc_study.training import build_model

FIGURES_DIR = PROJECT_DIR / "outputs" / "figures"

EXPERIMENTS: List[Tuple[str, str, str, int]] = (
    [("ResNet50", "100x", "finetune", s) for s in [42, 123, 456]]
    + [("ResNet50", "400x", "finetune", s) for s in [42, 123, 456]]
    + [("EfficientNetB0", "100x", "finetune", s) for s in [42, 123, 456]]
    + [("EfficientNetB0", "400x", "finetune", s) for s in [42, 123, 456]]
    + [
        ("ResNet50", "100x", "frozen", 42),
        ("EfficientNetB0", "100x", "frozen", 42),
    ]
)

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


def evaluate_single_run(
    model_name: str,
    magnification: str,
    mode: str,
    seed: int,
    device: torch.device,
) -> Tuple[Dict[str, object], np.ndarray, np.ndarray]:
    """Load the best checkpoint for one run and compute test-set metrics."""
    exp_id = f"{model_name}_{magnification}_{mode}_seed{seed}"
    ckpt_path = MODELS_DIR / f"{exp_id}_best.pth"
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing checkpoint: {ckpt_path}")

    # Load held-out test split only
    df_split = pd.read_csv(AUDIT_DIR / f"splits_{magnification}.csv", encoding="utf-8")
    df_test = df_split[df_split["split"] == "test"].copy()
    test_loader = DataLoader(
        OSCCDataset(df_test, LOCAL_ROOT, EVAL_TRANSFORM),
        batch_size=16,
        shuffle=False,
    )

    # Restore model architecture and best validation weights
    model = build_model(
        model_name=model_name,
        num_classes=2,
        freeze_backbone=(mode == "frozen"),
    ).to(device)
    checkpoint = torch.load(ckpt_path, map_location=device)
    state_dict = (
        checkpoint["model_state_dict"]
        if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint
        else checkpoint
    )
    model.load_state_dict(state_dict)
    model.eval()

    # Collect predictions and positive-class (OSCC) probabilities
    y_true, y_pred, y_prob = [], [], []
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

    # Compute binary metrics with OSCC (1) as the positive class
    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred_arr, labels=[0, 1]).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0

    record: Dict[str, object] = {
        "Experiment": exp_id,
        "Model": model_name,
        "Magnification": magnification,
        "Mode": mode,
        "Seed": seed,
        "Accuracy": accuracy_score(y_true_arr, y_pred_arr),
        "Precision": precision_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0),
        "Recall": recall_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0),
        "Specificity": specificity,
        "OSCC_F1": f1_score(y_true_arr, y_pred_arr, pos_label=1, zero_division=0),
        "Normal_F1": f1_score(y_true_arr, y_pred_arr, pos_label=0, zero_division=0),
        "Macro_F1": f1_score(y_true_arr, y_pred_arr, average="macro", zero_division=0),
        "ROC_AUC": roc_auc_score(y_true_arr, y_prob_arr),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }
    cm_matrix = np.array([[tn, fp], [fn, tp]])
    return record, y_true_arr, y_prob_arr, cm_matrix


def run_test_evaluation() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict, Dict]:
    """Evaluate all checkpoints, save summary CSVs, and return tables and plot data."""
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    records: List[Dict[str, object]] = []
    roc_data: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray, float]] = {}
    cm_data: Dict[Tuple[str, str], np.ndarray] = {}

    for model_name, mag, mode, seed in EXPERIMENTS:
        rec, y_true, y_prob, cm = evaluate_single_run(model_name, mag, mode, seed, device)
        records.append(rec)

        # Store seed=42 primary runs for confusion matrix and ROC plots
        if seed == 42 and mode == "finetune":
            roc_data[(model_name, mag)] = (y_true, y_prob, float(rec["ROC_AUC"]))
            cm_data[(model_name, mag)] = cm

    df_runs = pd.DataFrame(records)
    df_runs.to_csv(METRICS_DIR / "test_results_all_runs.csv", index=False, encoding="utf-8")

    # Aggregate Mean ± SD across random seeds for each condition
    summary_rows: List[Dict[str, object]] = []
    for (model_name, mag, mode), grp in df_runs.groupby(["Model", "Magnification", "Mode"], sort=False):
        row: Dict[str, object] = {
            "Model": model_name,
            "Magnification": mag,
            "Mode": mode,
            "Runs": len(grp),
        }
        for col in METRIC_COLS:
            mean_val = grp[col].mean()
            sd_val = grp[col].std(ddof=1) if len(grp) > 1 else 0.0
            row[col] = f"{mean_val:.4f} ± {sd_val:.4f}" if len(grp) > 1 else f"{mean_val:.4f}"
        summary_rows.append(row)

    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(METRICS_DIR / "results_all_conditions.csv", index=False, encoding="utf-8")

    # Compute magnification difference (400x - 100x) for RQ2
    ft_runs = df_runs[df_runs["Mode"] == "finetune"]
    rq2_rows: List[Dict[str, object]] = []
    for model_name in ["ResNet50", "EfficientNetB0"]:
        m100 = ft_runs[(ft_runs["Model"] == model_name) & (ft_runs["Magnification"] == "100x")][METRIC_COLS].mean()
        m400 = ft_runs[(ft_runs["Model"] == model_name) & (ft_runs["Magnification"] == "400x")][METRIC_COLS].mean()
        delta = (m400 - m100).to_dict()
        delta["Model"] = model_name
        rq2_rows.append(delta)

    df_rq2 = pd.DataFrame(rq2_rows)[["Model"] + METRIC_COLS]
    df_rq2.to_csv(METRICS_DIR / "rq2_magnification_delta.csv", index=False, encoding="utf-8")

    return df_runs, df_summary, df_rq2, cm_data, roc_data


def plot_confusion_matrices(cm_data: Dict[Tuple[str, str], np.ndarray]) -> Path:
    """Plot and save 2x2 test confusion matrices for the four primary conditions."""
    fig, axes = plt.subplots(2, 2, figsize=(10, 8), dpi=300)
    conditions = [
        ("ResNet50", "100x"),
        ("ResNet50", "400x"),
        ("EfficientNetB0", "100x"),
        ("EfficientNetB0", "400x"),
    ]
    for ax, (model_name, mag) in zip(axes.flat, conditions):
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
        ax.set_title(f"{model_name} - {mag} (Test, seed=42)", fontsize=11, fontweight="bold")
        ax.set_xlabel("Predicted Label")
        ax.set_ylabel("True Label")

    plt.tight_layout()
    out_path = FIGURES_DIR / "confusion_matrices_test.png"
    plt.savefig(out_path, dpi=300)
    plt.show()
    return out_path


def plot_roc_curves(roc_data: Dict[Tuple[str, str], Tuple[np.ndarray, np.ndarray, float]]) -> Path:
    """Plot and save combined test ROC curves for the four primary conditions."""
    plt.figure(figsize=(7, 6), dpi=300)
    conditions = [
        ("ResNet50", "100x"),
        ("ResNet50", "400x"),
        ("EfficientNetB0", "100x"),
        ("EfficientNetB0", "400x"),
    ]
    for model_name, mag in conditions:
        y_true, y_prob, auc_val = roc_data[(model_name, mag)]
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        plt.plot(fpr, tpr, lw=2, label=f"{model_name} {mag} (AUC = {auc_val:.4f})")

    plt.plot([0, 1], [0, 1], "k--", lw=1, label="Random Chance (AUC = 0.50)")
    plt.xlabel("False Positive Rate (1 - Specificity)")
    plt.ylabel("True Positive Rate (Recall / Sensitivity)")
    plt.title("ROC Curves on Held-Out Test Set (seed=42)", fontweight="bold")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()

    out_path = FIGURES_DIR / "roc_curves_test.png"
    plt.savefig(out_path, dpi=300)
    plt.show()
    return out_path


def plot_training_curves(seed: int = 42) -> Path:
    """Plot and save train/validation loss and macro-F1 curves across epochs."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), dpi=300)
    conditions = [
        ("ResNet50", "100x"),
        ("ResNet50", "400x"),
        ("EfficientNetB0", "100x"),
        ("EfficientNetB0", "400x"),
    ]
    for ax, (model_name, mag) in zip(axes.flat, conditions):
        hist_path = METRICS_DIR / f"{model_name}_{mag}_finetune_seed{seed}_history.csv"
        df_hist = pd.read_csv(hist_path)

        ax.plot(df_hist["epoch"], df_hist["train_loss"], label="Train Loss", linestyle="--")
        ax.plot(df_hist["epoch"], df_hist["val_loss"], label="Val Loss", linewidth=2)
        ax.plot(df_hist["epoch"], df_hist["val_macro_f1"], label="Val Macro-F1", linewidth=2)
        ax.set_title(f"{model_name} - {mag} (seed={seed})", fontsize=11, fontweight="bold")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss / Macro-F1")
        ax.legend(loc="best", fontsize=8)
        ax.grid(alpha=0.3)

    plt.tight_layout()
    out_path = FIGURES_DIR / f"training_curves_seed{seed}.png"
    plt.savefig(out_path, dpi=300)
    plt.show()
    return out_path