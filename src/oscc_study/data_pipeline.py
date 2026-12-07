"""Image dataset, data loader, and input sanity-check utilities."""

from concurrent.futures import ThreadPoolExecutor
import shutil
from pathlib import Path
from typing import Callable, Optional, Tuple, Union

import numpy as np
import pandas as pd
from PIL import Image
import torch
from sklearn.utils.class_weight import compute_class_weight
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

from oscc_study.paths import AUDIT_DIR, LOCAL_ROOT, PROJECT_DIR

LABEL_MAP = {"Normal": 0, "OSCC": 1}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

ImageTransform = Callable[[Image.Image], torch.Tensor]
ImageSample = Union[Image.Image, torch.Tensor]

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
EVAL_TRANSFORM = transforms.Compose(
    [
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ]
)


class OSCCDataset(Dataset):
    """Load image paths and labels from a split DataFrame."""

    def __init__(
        self,
        df: pd.DataFrame,
        root_dir: Path,
        transform: Optional[ImageTransform] = None,
    ) -> None:
        """Store image paths, encoded labels, and an optional transform.

        Args:
            df: Split DataFrame containing ``rel_path`` and ``label`` columns.
            root_dir: Root directory used to resolve relative image paths.
            transform: Optional image transform applied during item retrieval.

        Returns:
            None.
        """
        self.paths = [root_dir / path for path in df["rel_path"]]
        self.labels = [LABEL_MAP[label] for label in df["label"]]
        self.transform = transform

    def __len__(self) -> int:
        """Return the number of images in the dataset.

        Returns:
            Number of image paths.
        """
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[ImageSample, torch.Tensor]:
        """Load and transform one image and return its encoded label.

        Args:
            idx: Dataset index.

        Returns:
            Image sample and its integer class label.
        """
        image = Image.open(self.paths[idx]).convert("RGB")
        sample = self.transform(image) if self.transform is not None else image
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        return sample, label


def copy_clean_images(
    project_dir: Path = PROJECT_DIR,
    local_root: Path = LOCAL_ROOT,
) -> None:
    """Copy images referenced by the fixed splits to local Colab storage.

    Args:
        project_dir: Project directory containing split CSV files and images.
        local_root: Destination root for local copies.

    Returns:
        None.
    """
    audit_dir = project_dir / "outputs" / "dataset_audit"
    split_dataframes = [
        pd.read_csv(
            audit_dir / f"splits_{magnification}.csv",
            encoding="utf-8",
        )
        for magnification in ["100x", "400x"]
    ]
    splits_all = pd.concat(split_dataframes)

    def copy_file(rel_path: str) -> None:
        """Copy one split image unless its local copy already exists.

        Args:
            rel_path: Image path relative to the project root.

        Returns:
            None.
        """
        source = project_dir / rel_path
        destination = local_root / rel_path
        if not destination.exists():
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)

    with ThreadPoolExecutor(max_workers=8) as executor:
        list(executor.map(copy_file, splits_all["rel_path"]))

    print(
        f"Copied {len(splits_all)} clean images to {local_root} successfully."
    )


def get_loaders_and_weights(
    mag: str,
    batch_size: int = 16,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader, torch.Tensor]:
    """Build train, validation, and test loaders with balanced class weights.

    Args:
        mag: Magnification label used to select a split CSV.
        batch_size: Number of images per batch.
        seed: Random seed for the shuffled training loader.

    Returns:
        Training, validation, and test loaders plus class weights.
    """
    dataframe = pd.read_csv(
        AUDIT_DIR / f"splits_{mag}.csv",
        encoding="utf-8",
    )
    train_dataframe = dataframe[dataframe["split"] == "train"]
    weights = compute_class_weight(
        "balanced",
        classes=np.array([0, 1]),
        y=train_dataframe["label"].map(LABEL_MAP).values,
    )
    class_weights = torch.tensor(weights, dtype=torch.float32)

    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        OSCCDataset(train_dataframe, LOCAL_ROOT, TRAIN_TRANSFORM),
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        generator=generator,
    )
    val_loader = DataLoader(
        OSCCDataset(
            dataframe[dataframe["split"] == "val"],
            LOCAL_ROOT,
            EVAL_TRANSFORM,
        ),
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )
    test_loader = DataLoader(
        OSCCDataset(
            dataframe[dataframe["split"] == "test"],
            LOCAL_ROOT,
            EVAL_TRANSFORM,
        ),
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
    )
    return train_loader, val_loader, test_loader, class_weights


def run_loader_sanity_check() -> None:
    """Run one 100x training batch through a pretrained ResNet50.

    Returns:
        None.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_loader, _, _, class_weights = get_loaders_and_weights("100x")
    images, labels = next(iter(train_loader))

    model = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    model.fc = nn.Linear(model.fc.in_features, 2)
    model = model.to(device)

    outputs = model(images.to(device))
    loss = nn.CrossEntropyLoss(weight=class_weights.to(device))(
        outputs,
        labels.to(device),
    )
    print(
        f"Batch shape: {images.shape} | Output shape: {outputs.shape} | "
        f"Class weights: {class_weights.tolist()} | "
        f"Initial loss: {loss.item():.4f}"
    )
