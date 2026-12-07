"""Model construction and reproducible OSCC training experiment utilities."""

import copy
import random
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torchvision import models

from oscc_study.data_pipeline import get_loaders_and_weights
from oscc_study.paths import METRICS_DIR, MODELS_DIR


def set_seed(seed: int = 42) -> None:
    """Set Python, NumPy, and PyTorch random seeds.

    Args:
        seed: Seed value used by the random number generators.

    Returns:
        None.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build_model(
    model_name: str,
    num_classes: int = 2,
    freeze_backbone: bool = False,
) -> nn.Module:
    """Build a pretrained classifier with a task-specific output layer.

    Args:
        model_name: Supported architecture name.
        num_classes: Number of output classes.
        freeze_backbone: Whether to freeze pretrained feature parameters.

    Returns:
        Configured ResNet50 or EfficientNetB0 model.

    Raises:
        ValueError: If ``model_name`` is not supported.
    """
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
    """Train one model configuration and save its best checkpoint and history.

    Args:
        model_name: Architecture name passed to :func:`build_model`.
        magnification: Magnification split used for training and validation.
        seed: Random seed for reproducibility.
        freeze_backbone: Whether to train only the classification head.
        epochs: Maximum number of training epochs.
        lr: AdamW learning rate.
        weight_decay: AdamW weight decay.
        patience: Early-stopping patience based on validation macro F1.
        batch_size: Number of images per batch.

    Returns:
        None.
    """
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    mode_tag = "frozen" if freeze_backbone else "finetune"
    experiment_name = (
        f"{model_name}_{magnification}_{mode_tag}_seed{seed}"
    )
    best_model_path = MODELS_DIR / f"{experiment_name}_best.pth"
    history_csv_path = METRICS_DIR / f"{experiment_name}_history.csv"
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    METRICS_DIR.mkdir(parents=True, exist_ok=True)

    if best_model_path.exists() and history_csv_path.exists():
        print(f"[Skip] {experiment_name} already exists in Drive.")
        return

    print(f"\n{'=' * 65}")
    print(
        f"Training: {experiment_name} | Device: {device} | AMP: {use_amp}"
    )
    print(f"{'=' * 65}")

    train_loader, val_loader, _, class_weights = get_loaders_and_weights(
        mag=magnification,
        batch_size=batch_size,
        seed=seed,
    )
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
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_f1 = -1.0
    best_epoch = 0
    epochs_no_improve = 0
    history: List[Dict[str, object]] = []
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_predictions: List[int] = []
        train_targets: List[int] = []

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            optimizer.zero_grad()

            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(images)
                loss = criterion(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

            train_loss += loss.item() * images.size(0)
            train_predictions.extend(torch.argmax(outputs, dim=1).cpu().numpy())
            train_targets.extend(labels.cpu().numpy())

        train_loss /= len(train_loader.dataset)
        train_accuracy = accuracy_score(train_targets, train_predictions)
        train_f1 = f1_score(
            train_targets,
            train_predictions,
            average="macro",
        )

        model.eval()
        val_loss = 0.0
        val_predictions: List[int] = []
        val_targets: List[int] = []
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    outputs = model(images)
                    loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)
                val_predictions.extend(
                    torch.argmax(outputs, dim=1).cpu().numpy()
                )
                val_targets.extend(labels.cpu().numpy())

        val_loss /= len(val_loader.dataset)
        val_accuracy = accuracy_score(val_targets, val_predictions)
        val_f1 = f1_score(val_targets, val_predictions, average="macro")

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

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(
                {
                    "exp_name": experiment_name,
                    "model_name": model_name,
                    "magnification": magnification,
                    "freeze_backbone": freeze_backbone,
                    "seed": seed,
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

        if epochs_no_improve >= patience:
            print(
                f"Early stopping at epoch {epoch} "
                f"(Best epoch: {best_epoch}, Val F1: {best_val_f1:.4f})"
            )
            break

    elapsed = time.time() - start_time
    history_dataframe = pd.DataFrame(history)
    history_dataframe["train_time_sec"] = round(elapsed, 2)
    history_dataframe.to_csv(history_csv_path, index=False, encoding="utf-8")
    print(f"Finished {experiment_name} in {elapsed:.1f}s.")


def run_experiments(run_extra_seeds: bool = True) -> None:
    """Run the primary, frozen-backbone, and optional additional-seed studies.

    Args:
        run_extra_seeds: Whether to run experiments for seeds 123 and 456.

    Returns:
        None.
    """
    primary_experiments: List[Tuple[str, str, int, bool]] = [
        ("ResNet50", "100x", 42, False),
        ("ResNet50", "400x", 42, False),
        ("EfficientNetB0", "100x", 42, False),
        ("EfficientNetB0", "400x", 42, False),
    ]
    frozen_ablation_experiments: List[Tuple[str, str, int, bool]] = [
        ("ResNet50", "100x", 42, True),
        ("EfficientNetB0", "100x", 42, True),
    ]
    extra_seed_experiments = [
        (model_name, magnification, seed, False)
        for seed in [123, 456]
        for model_name in ["ResNet50", "EfficientNetB0"]
        for magnification in ["100x", "400x"]
    ]

    print("Phase 1: Running four primary full fine-tuning experiments (seed=42).")
    for model_name, magnification, seed, freeze_backbone in primary_experiments:
        train_experiment(
            model_name,
            magnification,
            seed=seed,
            freeze_backbone=freeze_backbone,
        )

    print(
        "\nPhase 2: Running frozen-backbone ablation experiments at 100x "
        "(seed=42)."
    )
    for model_name, magnification, seed, freeze_backbone in (
        frozen_ablation_experiments
    ):
        train_experiment(
            model_name,
            magnification,
            seed=seed,
            freeze_backbone=freeze_backbone,
        )

    if run_extra_seeds:
        print("\nPhase 3: Running additional experiments (seeds 123 and 456).")
        for model_name, magnification, seed, freeze_backbone in (
            extra_seed_experiments
        ):
            train_experiment(
                model_name,
                magnification,
                seed=seed,
                freeze_backbone=freeze_backbone,
            )

    print(
        "All experiments completed. Best models and training histories "
        "were saved to Drive."
    )
