"""Cross-platform project paths and shared experiment configuration."""

import os
import sys
from pathlib import Path
from typing import List, Tuple

# Detect whether the code is running inside Google Colab.
IN_COLAB: bool = "google.colab" in sys.modules or Path("/content").is_dir()

# Default Google Drive project directory used on Google Colab.
COLAB_PROJECT_DIR = Path(
    "/content/drive/Othercomputers/My laptop/"
    "SAMÜ/Courses/Derin Öğrenme/OSCC-Magnification-Study"
)


# Resolve the repository root for both local Windows/VS Code and Google Colab.
def resolve_project_dir() -> Path:
    """Resolve the active project root directory across local and Colab runs."""
    env_dir = os.environ.get("OSCC_PROJECT_DIR")
    if env_dir:
        return Path(env_dir).expanduser().resolve()

    repo_root = Path(__file__).resolve().parents[2]
    if (repo_root / "src" / "oscc_study").is_dir():
        return repo_root

    return COLAB_PROJECT_DIR


# Core project and data storage directories.
PROJECT_DIR: Path = resolve_project_dir()
LOCAL_ROOT: Path = Path("/content/local_data") if IN_COLAB else PROJECT_DIR
RAW_DATA_DIR: Path = PROJECT_DIR / "data" / "raw"
QUARANTINE_DIR: Path = PROJECT_DIR / "data" / "quarantine_duplicates"

# Output directories for audit tables, checkpoints, metrics, and report figures.
AUDIT_DIR: Path = PROJECT_DIR / "outputs" / "dataset_audit"
MODELS_DIR: Path = PROJECT_DIR / "outputs" / "models"
METRICS_DIR: Path = PROJECT_DIR / "outputs" / "metrics"
FIGURES_DIR: Path = PROJECT_DIR / "outputs" / "figures"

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


# Print runtime environment details and resolved project directories.
def print_runtime_info() -> None:
    """Display Python, PyTorch, CUDA, and resolved path diagnostics."""
    import torch
    import torchvision

    print(f"Python: {sys.version.split()[0]} | Colab: {IN_COLAB}")
    print(
        f"PyTorch: {torch.__version__} | "
        f"Torchvision: {torchvision.__version__}"
    )
    cuda_available = torch.cuda.is_available()
    print(f"GPU Available: {cuda_available}")
    if cuda_available:
        print(f"GPU Device: {torch.cuda.get_device_name(0)}")
    print(f"Project Dir: {PROJECT_DIR} (exists={PROJECT_DIR.exists()})")
    print(f"Local Data Root: {LOCAL_ROOT}")
