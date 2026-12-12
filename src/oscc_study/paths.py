"""Colab project paths and shared experiment configuration."""

from pathlib import Path
import sys
from typing import List, Tuple

# Core Google Drive project root and fast local Colab storage path.
PROJECT_DIR = Path(
    "/content/drive/Othercomputers/My laptop/"
    "SAMÜ/Courses/Derin Öğrenme/OSCC-Magnification-Study"
)
LOCAL_ROOT = Path("/content/local_data")

# Raw data, quarantine, and experiment output directories.
RAW_DATA_DIR = PROJECT_DIR / "data" / "raw"
QUARANTINE_DIR = PROJECT_DIR / "data" / "quarantine_duplicates"
AUDIT_DIR = PROJECT_DIR / "outputs" / "dataset_audit"
MODELS_DIR = PROJECT_DIR / "outputs" / "models"
METRICS_DIR = PROJECT_DIR / "outputs" / "metrics"
FIGURES_DIR = PROJECT_DIR / "outputs" / "figures"

# Shared experimental design constants used by training and evaluation.
MODELS: Tuple[str, ...] = ("ResNet50", "EfficientNetB0")
MAGNIFICATIONS: Tuple[str, ...] = ("100x", "400x")
FINETUNE_SEEDS: Tuple[int, ...] = (42, 123, 456)
PRIMARY_CONDITIONS: List[Tuple[str, str]] = [
    (model_name, magnification)
    for model_name in MODELS
    for magnification in MAGNIFICATIONS
]
EXPERIMENTS: List[Tuple[str, str, str, int]] = (
    [
        (model_name, magnification, "finetune", seed)
        for model_name in MODELS
        for magnification in MAGNIFICATIONS
        for seed in FINETUNE_SEEDS
    ]
    + [
        ("ResNet50", "100x", "frozen", 42),
        ("EfficientNetB0", "100x", "frozen", 42),
    ]
)


# Print Python, PyTorch, CUDA, and project directory diagnostics.
def print_runtime_info() -> None:
    """Display Colab runtime versions, GPU status, and project path."""
    import torch
    import torchvision

    print(f"Python: {sys.version.split()[0]}")
    print(
        f"PyTorch: {torch.__version__} | "
        f"Torchvision: {torchvision.__version__}"
    )
    cuda_available = torch.cuda.is_available()
    print(f"GPU Available: {cuda_available}")
    if cuda_available:
        print(f"GPU Device: {torch.cuda.get_device_name(0)}")
    print(f"Project Dir: {PROJECT_DIR} (exists={PROJECT_DIR.exists()})")
