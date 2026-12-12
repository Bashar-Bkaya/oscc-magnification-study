"""Model factory, deterministic seeding, and OSCC training experiment runner."""

import copy
from datetime import datetime, timezone
from hashlib import md5
import json
import os
from pathlib import Path
import random
import sys
import time
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
import torch
from torch import nn
import torchvision
from torchvision import models

from oscc_study.data_pipeline import get_train_val_loaders_and_weights
from oscc_study.paths import AUDIT_DIR, EXPERIMENTS, METRICS_DIR, MODELS_DIR

# Default consolidated JSON file storing per-run reproducibility metadata.
METADATA_FILENAME = "training_metadata.json"


# Configure deterministic random seeds across Python, NumPy, PyTorch, and CUDA.
def set_seed(seed: int = 42) -> None:
    """Set deterministic RNG seeds and cuDNN flags for reproducible training."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)


# Build a pretrained ResNet50 or EfficientNetB0 classifier with a 2-class head.
def build_model(
    model_name: str,
    num_classes: int = 2,
    freeze_backbone: bool = False,
) -> nn.Module:
    """Instantiate a pretrained CNN backbone and replace its classification head."""
    if model_name == "ResNet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V2
        model = models.resnet50(weights=weights)
        if freeze_backbone:
            for parameter in model.parameters():
                parameter.requires_grad = False
        model.fc = nn.Linear(model.fc.in_features, num_classes)
    elif model_name == "EfficientNetB0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1
        model = models.efficientnet_b0(weights=weights)
        if freeze_backbone:
            for parameter in model.parameters():
                parameter.requires_grad = False
        model.classifier[1] = nn.Linear(
            model.classifier[1].in_features,
            num_classes,
        )
    else:
        raise ValueError(f"Unsupported model: {model_name}")
    return model


# Update the consolidated training_metadata.json file with one completed run entry.
def _save_run_metadata(
    metadata_path: Path,
    experiment_name: str,
    entry: Dict[str, object],
) -> None:
    """Merge a completed run's metadata entry into training_metadata.json."""
    existing: Dict[str, object] = {}
    if metadata_path.exists():
        existing = json.loads(metadata_path.read_text(encoding="utf-8"))
    existing[experiment_name] = entry
    metadata_path.write_text(
        json.dumps(existing, indent=2, sort_keys=True),
        encoding="utf-8",
    )


# Train one model configuration and save its best checkpoint, history, and metadata.
def train_experiment(
    model_name: str,
    magnification: str,
    seed: int = 42,
    freeze_backbone: bool = False,
    epochs: int = 30,
    lr: float = 1e-4,
    weight_decay: float = 1e-4,
    patience: int = 7,
    batch_size: int = 16,
) -> None:
    """Run one reproducible training experiment selected by validation macro-F1."""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    # Resolve output paths for the checkpoint, history CSV, and metadata JSON.
    mode_tag = "frozen" if freeze_backbone else "finetune"
    experiment_name = f"{model_name}_{magnification}_{mode_tag}_seed{seed}"
    best_model_path = MODELS_DIR / f"{experiment_name}_best.pth"
    history_csv_path = METRICS_DIR / f"{experiment_name}_history.csv"
    metadata_json_path = METRICS_DIR / METADATA_FILENAME
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    # Skip runs whose checkpoint and training history were already saved.
    if best_model_path.exists() and history_csv_path.exists():
        print(f"[Skip] {experiment_name} already exists.")
        return

    print(f"\n{'=' * 65}")
    print(f"Training: {experiment_name} | Device: {device} | AMP: {use_amp}")
    print(f"{'=' * 65}")

    # Load strictly train and validation splits (held-out test is never loaded here).
    train_loader, val_loader, class_weights, split_counts = (
        get_train_val_loaders_and_weights(
            mag=magnification,
            batch_size=batch_size,
            seed=seed,
        )
    )

    # Build model, weighted cross-entropy loss, optimizer, and optional CUDA scaler.
    model = build_model(
        model_name,
        num_classes=2,
        freeze_backbone=freeze_backbone,
    ).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
    trainable_parameters = [
        parameter for parameter in model.parameters() if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(
        trainable_parameters,
        lr=lr,
        weight_decay=weight_decay,
    )
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    # Initialize early stopping trackers and per-epoch history buffer.
    best_val_f1 = -1.0
    best_epoch = 0
    stopped_epoch = 0
    early_stopped = False
    epochs_no_improve = 0
    history: List[Dict[str, object]] = []
    start_time = time.time()

    # Execute epoch loop with validation macro-F1 checkpointing and early stopping.
    for epoch in range(1, epochs + 1):
        stopped_epoch = epoch
        model.train()

        # Keep BatchNorm running statistics frozen during frozen-backbone ablation.
        if freeze_backbone:
            for module in model.modules():
                if isinstance(module, nn.BatchNorm2d):
                    module.eval()

        train_loss = 0.0
        train_predictions: List[int] = []
        train_targets: List[int] = []

        # Iterate over augmented training mini-batches and update model weights.
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad()

            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, labels)

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            train_loss += loss.item() * images.size(0)
            train_predictions.extend(torch.argmax(outputs, dim=1).cpu().numpy())
            train_targets.extend(labels.cpu().numpy())

        train_loss /= len(train_loader.dataset)
        train_accuracy = float(accuracy_score(train_targets, train_predictions))
        train_f1 = float(
            f1_score(train_targets, train_predictions, average="macro")
        )

        # Evaluate current epoch weights on the deterministic validation split.
        model.eval()
        val_loss = 0.0
        val_predictions: List[int] = []
        val_targets: List[int] = []
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                with torch.amp.autocast(
                    device_type=device.type,
                    enabled=use_amp,
                ):
                    outputs = model(images)
                    loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)
                val_predictions.extend(
                    torch.argmax(outputs, dim=1).cpu().numpy()
                )
                val_targets.extend(labels.cpu().numpy())

        val_loss /= len(val_loader.dataset)
        val_accuracy = float(accuracy_score(val_targets, val_predictions))
        val_f1 = float(f1_score(val_targets, val_predictions, average="macro"))

        # Record epoch metrics for training-curve analysis.
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(train_loss, 4),
                "train_acc": round(train_accuracy, 4),
                "train_macro_f1": round(train_f1, 4),
                "val_loss": round(val_loss, 4),
                "val_acc": round(val_accuracy, 4),
                "val_macro_f1": round(val_f1, 4),
            }
        )

        # Save weights using pure Python primitives for weights_only=True safety.
        if val_f1 > best_val_f1:
            best_val_f1 = float(val_f1)
            best_epoch = int(epoch)
            epochs_no_improve = 0
            torch.save(
                {
                    "exp_name": experiment_name,
                    "model_name": model_name,
                    "magnification": magnification,
                    "freeze_backbone": bool(freeze_backbone),
                    "seed": int(seed),
                    "best_epoch": best_epoch,
                    "best_val_f1": best_val_f1,
                    "model_state_dict": copy.deepcopy(model.state_dict()),
                },
                best_model_path,
            )
            status = "Best checkpoint saved"
        else:
            epochs_no_improve += 1
            status = f"patience {epochs_no_improve}/{patience}"

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {train_loss:.4f}, F1: {train_f1:.4f} | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_accuracy:.4f}, "
            f"F1: {val_f1:.4f} | {status}"
        )

        # Stop early when validation macro-F1 fails to improve for `patience` epochs.
        if epochs_no_improve >= patience:
            early_stopped = True
            print(
                f"Early stopping at epoch {epoch} "
                f"(Best epoch: {best_epoch}, Val F1: {best_val_f1:.4f})"
            )
            break

    # Save training history CSV and append structured reproducibility metadata.
    elapsed = round(time.time() - start_time, 2)
    history_dataframe = pd.DataFrame(history)
    history_dataframe["train_time_sec"] = elapsed
    history_dataframe.to_csv(history_csv_path, index=False, encoding="utf-8")

    split_path = AUDIT_DIR / f"splits_{magnification}.csv"
    metadata_entry: Dict[str, object] = {
        "exp_name": experiment_name,
        "model_name": model_name,
        "magnification": magnification,
        "mode": mode_tag,
        "seed": int(seed),
        "hyperparameters": {
            "epochs": int(epochs),
            "batch_size": int(batch_size),
            "lr": float(lr),
            "weight_decay": float(weight_decay),
            "patience": int(patience),
            "optimizer": "AdamW",
            "loss": "CrossEntropyLoss",
            "amp_enabled": bool(use_amp),
        },
        "dataset": {
            "split_file": f"outputs/dataset_audit/splits_{magnification}.csv",
            "split_file_md5": md5(split_path.read_bytes()).hexdigest(),
            "n_train": int(split_counts["train"]),
            "n_val": int(split_counts["val"]),
            "n_test_held_out": int(split_counts["test"]),
            "class_weights": [round(float(w), 6) for w in class_weights.tolist()],
        },
        "results": {
            "best_epoch": int(best_epoch),
            "stopped_epoch": int(stopped_epoch),
            "early_stopped": bool(early_stopped),
            "best_val_macro_f1": round(float(best_val_f1), 6),
            "train_time_sec": float(elapsed),
        },
        "environment": {
            "python_version": sys.version.split()[0],
            "torch_version": torch.__version__,
            "torchvision_version": torchvision.__version__,
            "cuda_available": bool(torch.cuda.is_available()),
            "cuda_version": torch.version.cuda,
            "device_name": (
                torch.cuda.get_device_name(0)
                if torch.cuda.is_available()
                else "cpu"
            ),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        },
    }
    _save_run_metadata(metadata_json_path, experiment_name, metadata_entry)
    print(f"Finished {experiment_name} in {elapsed:.1f}s.")


# Orchestrate primary seed=42 runs, frozen-backbone ablations, and extra seeds.
def run_experiments(run_extra_seeds: bool = True) -> None:
    """Execute all configured experiments from the shared EXPERIMENTS schedule."""
    primary_experiments = [
        exp for exp in EXPERIMENTS if exp[2] == "finetune" and exp[3] == 42
    ]
    frozen_ablation_experiments = [
        exp for exp in EXPERIMENTS if exp[2] == "frozen"
    ]
    extra_seed_experiments = [
        exp for exp in EXPERIMENTS if exp[2] == "finetune" and exp[3] != 42
    ]

    # Phase 1: Four primary full fine-tuning conditions at seed=42.
    print("Phase 1: Running four primary full fine-tuning experiments (seed=42).")
    for model_name, magnification, _, seed in primary_experiments:
        train_experiment(
            model_name,
            magnification,
            seed=seed,
            freeze_backbone=False,
        )

    # Phase 2: Two frozen-backbone ablation runs at 100x (seed=42).
    print(
        "\nPhase 2: Running frozen-backbone ablation experiments at 100x "
        "(seed=42)."
    )
    for model_name, magnification, _, seed in frozen_ablation_experiments:
        train_experiment(
            model_name,
            magnification,
            seed=seed,
            freeze_backbone=True,
        )

    # Phase 3: Eight multi-seed replications (seeds 123 and 456).
    if run_extra_seeds:
        print("\nPhase 3: Running additional experiments (seeds 123 and 456).")
        for model_name, magnification, _, seed in extra_seed_experiments:
            train_experiment(
                model_name,
                magnification,
                seed=seed,
                freeze_backbone=False,
            )

    print(
        "All experiments completed. Best checkpoints, training histories, "
        "and training_metadata.json were saved."
    )
