"""Image dataset, deterministic DataLoader builders, and input sanity checks."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import md5
import os
from pathlib import Path
import random
import shutil
from typing import Callable, Dict, Optional, Tuple, Union

import numpy as np
import pandas as pd
from PIL import Image
from sklearn.utils.class_weight import compute_class_weight
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from oscc_study.dataset_audit import validate_split_dataframe
from oscc_study.paths import AUDIT_DIR, LOCAL_ROOT, MAGNIFICATIONS, PROJECT_DIR

# Binary class mapping (OSCC is the positive class) and ImageNet normalization.
LABEL_MAP = {"Normal": 0, "OSCC": 1}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

ImageTransform = Callable[[Image.Image], torch.Tensor]
ImageSample = Union[Image.Image, torch.Tensor]

# Training augmentation pipeline applied strictly to training images.
TRAIN_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(0.5),
        transforms.RandomVerticalFlip(0.5),
        transforms.RandomRotation(15),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
)

# Deterministic preprocessing pipeline used for validation and held-out test sets.
EVAL_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
)


# PyTorch Dataset that loads histopathological images and integer labels.
class OSCCDataset(Dataset):
    """Load image paths and binary labels from a validated split DataFrame."""

    # Store resolved image file paths, encoded labels, and optional transform.
    def __init__(
        self,
        df: pd.DataFrame,
        root_dir: Path,
        transform: Optional[ImageTransform] = None,
    ) -> None:
        """Initialize dataset entries from a split DataFrame."""
        self.paths = [root_dir / path for path in df["rel_path"]]
        self.labels = [LABEL_MAP[label] for label in df["label"]]
        self.transform = transform

    # Return the total number of image samples in this dataset split.
    def __len__(self) -> int:
        """Return dataset length."""
        return len(self.paths)

    # Read one RGB image from disk, apply transform, and return sample tensor and label.
    def __getitem__(self, idx: int) -> Tuple[ImageSample, torch.Tensor]:
        """Load one transformed image sample and its binary class tensor."""
        image = Image.open(self.paths[idx]).convert("RGB")
        sample = self.transform(image) if self.transform is not None else image
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return sample, label


# Seed each DataLoader worker subprocess deterministically from PyTorch's base seed.
def _seed_worker(worker_id: int) -> None:
    """Seed NumPy and Python RNGs inside DataLoader worker subprocesses."""
    del worker_id
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


# Construct a cross-platform DataLoader with deterministic worker seeding.
def _build_loader(
    dataframe: pd.DataFrame,
    root_dir: Path,
    transform: ImageTransform,
    batch_size: int,
    shuffle: bool,
    seed: Optional[int] = None,
) -> DataLoader:
    """Create a DataLoader configured safely for both Linux/Colab and Windows."""
    use_pin_memory = torch.cuda.is_available()
    num_workers = 2 if os.name != "nt" else 0
    generator = (
        torch.Generator().manual_seed(seed)
        if shuffle and seed is not None
        else None
    )
    return DataLoader(
        OSCCDataset(dataframe, root_dir, transform),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=use_pin_memory,
        worker_init_fn=_seed_worker if num_workers > 0 else None,
        generator=generator,
    )


# Load and validate one magnification split CSV before any copying, training, or testing.
def load_split_dataframe(
    mag: str,
    audit_dir: Path = AUDIT_DIR,
    project_dir: Path = PROJECT_DIR,
) -> pd.DataFrame:
    """Load one magnification split file and reject unsafe or leaky rows."""
    if mag not in MAGNIFICATIONS:
        raise ValueError(f"Unsupported magnification: {mag}")

    split_path = audit_dir / f"splits_{mag}.csv"
    dataframe = pd.read_csv(split_path, encoding="utf-8")
    dataframe = validate_split_dataframe(dataframe, project_dir, split_path)
    if not dataframe["magnification"].eq(mag).all():
        raise ValueError(
            f"Split file {split_path} contains rows for another magnification."
        )
    return dataframe


# Synchronize validated split images into fast local Colab storage with MD5 checks.
def copy_clean_images(
    project_dir: Path = PROJECT_DIR,
    local_root: Path = LOCAL_ROOT,
) -> None:
    """Copy clean split images to local storage when running on Google Colab."""
    audit_dir = project_dir / "outputs" / "dataset_audit"
    split_dataframes = [
        load_split_dataframe(
            magnification,
            audit_dir=audit_dir,
            project_dir=project_dir,
        )
        for magnification in sorted(MAGNIFICATIONS)
    ]
    splits_all = pd.concat(split_dataframes, ignore_index=True)

    # Confirm zero overlap across magnification split tables before copying.
    if splits_all["rel_path"].duplicated().any():
        raise ValueError("Split CSVs overlap on image paths.")
    if splits_all["md5"].duplicated().any():
        raise ValueError("Split CSVs overlap on image hashes.")

    # Skip copying when running locally and reading directly from the project folder.
    if local_root.resolve() == project_dir.resolve():
        print(
            f"Using local project directory directly ({len(splits_all)} clean "
            f"images verified at {local_root})."
        )
        return

    # Copy one image only if missing or its MD5 digest differs from the split record.
    def sync_file(record: Tuple[str, str]) -> bool:
        """Copy one image to local storage if missing or checksum-mismatched."""
        rel_path, expected_md5 = record
        source = project_dir / rel_path
        destination = local_root / rel_path
        if (
            destination.exists()
            and md5(destination.read_bytes()).hexdigest() == expected_md5
        ):
            return False
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
        return True

    # Synchronize all split images concurrently across worker threads.
    records = list(zip(splits_all["rel_path"], splits_all["md5"]))
    with ThreadPoolExecutor(max_workers=8) as executor:
        copied_flags = list(executor.map(sync_file, records))

    copied_count = sum(copied_flags)
    verified_count = len(copied_flags) - copied_count
    print(
        f"Synced {len(splits_all)} clean images to {local_root} "
        f"(copied: {copied_count}, already verified: {verified_count})."
    )


# Build training and validation DataLoaders plus train-only balanced class weights.
def get_train_val_loaders_and_weights(
    mag: str,
    batch_size: int = 16,
    seed: int = 42,
    audit_dir: Path = AUDIT_DIR,
    project_dir: Path = PROJECT_DIR,
    root_dir: Path = LOCAL_ROOT,
) -> Tuple[DataLoader, DataLoader, torch.Tensor, Dict[str, int]]:
    """Build train/val loaders and compute balanced class weights from train only."""
    dataframe = load_split_dataframe(
        mag,
        audit_dir=audit_dir,
        project_dir=project_dir,
    )
    train_dataframe = dataframe[dataframe["split"] == "train"]
    val_dataframe = dataframe[dataframe["split"] == "val"]
    test_count = int((dataframe["split"] == "test").sum())

    # Compute inverse-frequency class weights strictly from the training split.
    weights = compute_class_weight(
        "balanced",
        classes=np.array([0, 1]),
        y=train_dataframe["label"].map(LABEL_MAP).values,
    )
    class_weights = torch.tensor(weights, dtype=torch.float32)

    # Create augmented training loader and deterministic validation loader.
    train_loader = _build_loader(
        train_dataframe,
        root_dir=root_dir,
        transform=TRAIN_TRANSFORM,
        batch_size=batch_size,
        shuffle=True,
        seed=seed,
    )
    val_loader = _build_loader(
        val_dataframe,
        root_dir=root_dir,
        transform=EVAL_TRANSFORM,
        batch_size=batch_size,
        shuffle=False,
    )
    split_counts = {
        "train": len(train_dataframe),
        "val": len(val_dataframe),
        "test": test_count,
    }
    return train_loader, val_loader, class_weights, split_counts


# Build the deterministic held-out test DataLoader for final evaluation only.
def get_test_loader(
    mag: str,
    batch_size: int = 16,
    audit_dir: Path = AUDIT_DIR,
    project_dir: Path = PROJECT_DIR,
    root_dir: Path = LOCAL_ROOT,
) -> Tuple[DataLoader, pd.DataFrame]:
    """Load strictly the held-out test split with deterministic preprocessing."""
    dataframe = load_split_dataframe(
        mag,
        audit_dir=audit_dir,
        project_dir=project_dir,
    )
    test_dataframe = dataframe[dataframe["split"] == "test"].copy()
    test_loader = _build_loader(
        test_dataframe,
        root_dir=root_dir,
        transform=EVAL_TRANSFORM,
        batch_size=batch_size,
        shuffle=False,
    )
    return test_loader, test_dataframe


# Verify one 100x training mini-batch end-to-end through a pretrained ResNet50.
def run_loader_sanity_check() -> None:
    """Run one 100x training batch forward pass to validate shapes and loss."""
    from oscc_study.training import build_model

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, _, class_weights, _ = get_train_val_loaders_and_weights("100x")
    images, labels = next(iter(train_loader))

    # Build ResNet50 via the shared factory and evaluate an initial forward pass.
    model = build_model("ResNet50", num_classes=2, freeze_backbone=False).to(
        device
    )
    model.eval()
    with torch.no_grad():
        outputs = model(images.to(device))
        loss = nn.CrossEntropyLoss(weight=class_weights.to(device))(
            outputs,
            labels.to(device),
        )

    print(
        f"Batch shape: {images.shape} | Output shape: {outputs.shape} | "
        f"Class weights: {[round(w, 4) for w in class_weights.tolist()]} | "
        f"Initial loss: {loss.item():.4f}"
    )
