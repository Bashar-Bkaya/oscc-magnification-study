"""Dataset inventory, duplicate auditing, and stratified split utilities."""

import shutil
from concurrent.futures import ThreadPoolExecutor
from hashlib import md5
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}


def locate_project_directory(laptop_root: Path) -> Optional[Path]:
    """Find the project directory below a mounted laptop folder.

    Args:
        laptop_root: Root folder to search.

    Returns:
        The first matching project directory, or ``None`` if it is absent.
    """
    return next(
        (
            path
            for path in laptop_root.rglob("OSCC-Magnification-Study")
            if path.is_dir()
        ),
        None,
    )


def _raw_image_files(project_dir: Path) -> List[Path]:
    """Return image files under data/raw, excluding quarantine targets."""
    raw_data_dir = project_dir / "data" / "raw"
    quarantine_dir = (
        project_dir / "data" / "quarantine_duplicates"
    ).resolve()
    image_files: List[Path] = []
    for file_path in raw_data_dir.rglob("*"):
        if not file_path.is_file() or file_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        try:
            file_path.resolve().relative_to(quarantine_dir)
        except ValueError:
            image_files.append(file_path)
    return image_files


def print_image_inventory(project_dir: Optional[Path]) -> None:
    """Print raw-image counts grouped by magnification and class.

    Args:
        project_dir: Project directory containing ``data/raw``.

    Returns:
        None.
    """
    if project_dir is None:
        print("Project folder not found under My laptop.")
        return

    print("Resolved project_dir:", project_dir)
    raw_data_dir = project_dir / "data" / "raw"
    records: List[Dict[str, str]] = []
    for file_path in _raw_image_files(project_dir):
        relative_path = str(file_path.relative_to(raw_data_dir)).lower()
        magnification = (
            "100x"
            if "first set" in relative_path
            else "400x" if "second set" in relative_path else "Unknown"
        )
        label = (
            "Normal"
            if "normal" in relative_path
            else "OSCC" if "oscc" in relative_path else "Unknown"
        )
        records.append({"magnification": magnification, "label": label})

    dataframe = pd.DataFrame(records)
    print(f"Total images: {len(dataframe)}")
    if not dataframe.empty:
        print(
            pd.crosstab(
                dataframe["magnification"],
                dataframe["label"],
                margins=True,
            )
        )


def audit_dataset(project_dir: Path) -> pd.DataFrame:
    """Hash raw project images and save the initial dataset audit CSV.

    Args:
        project_dir: Project directory containing ``data/raw`` and outputs.

    Returns:
        DataFrame with image metadata and exact-duplicate flags.
    """

    def audit_file(f: Path) -> Dict[str, str]:
        """Build an audit record for one image file.

        Args:
            f: Image file to hash.

        Returns:
            Relative path, magnification, class label, and MD5 hash.
        """
        relative_path = str(f.relative_to(project_dir))
        path_lower = relative_path.lower()
        magnification = "100x" if "first set" in path_lower else "400x"
        label = "Normal" if "normal" in path_lower else "OSCC"
        return {
            "rel_path": relative_path,
            "magnification": magnification,
            "label": label,
            "md5": md5(f.read_bytes()).hexdigest(),
        }

    image_files = _raw_image_files(project_dir)
    with ThreadPoolExecutor(max_workers=16) as executor:
        records = list(executor.map(audit_file, image_files))

    dataframe = pd.DataFrame(records)
    dataframe["is_duplicate"] = dataframe.duplicated(
        subset=["md5"],
        keep="first",
    )
    print("Total exact duplicates:", dataframe["is_duplicate"].sum())

    audit_dir = project_dir / "outputs" / "dataset_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(
        audit_dir / "dataset_audit.csv",
        index=False,
        encoding="utf-8",
    )
    print("Saved dataset_audit.csv successfully.")
    return dataframe


def inspect_duplicate_conflicts(
    audit_path: Path,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Print duplicate records and identify label or magnification conflicts.

    Args:
        audit_path: Path to the dataset audit CSV.

    Returns:
        Tuple containing all duplicate records and conflicting records.
    """
    dataframe = pd.read_csv(audit_path, encoding="utf-8")
    duplicates = dataframe[
        dataframe.duplicated(subset=["md5"], keep=False)
    ].sort_values(["md5", "rel_path"])
    print(
        duplicates[
            ["magnification", "label", "rel_path", "md5"]
        ].to_string(index=False)
    )

    conflicts = duplicates.groupby("md5").filter(
        lambda group: group["label"].nunique() > 1
        or group["magnification"].nunique() > 1
    )
    print("\nCross-class / cross-magnification conflicts:", len(conflicts))
    return duplicates, conflicts


def apply_audit_decisions(project_dir: Path) -> pd.DataFrame:
    """Mark duplicate decisions, quarantine excluded copies, and print counts.

    Args:
        project_dir: Project directory containing audit and image files.

    Returns:
        Dataset audit DataFrame with the ``audit_decision`` column.
    """
    audit_path = project_dir / "outputs" / "dataset_audit" / "dataset_audit.csv"
    dataframe = pd.read_csv(audit_path, encoding="utf-8")
    normalized_paths = dataframe["rel_path"].astype(str).str.replace(
        "\\",
        "/",
        regex=False,
    )
    raw_path_mask = normalized_paths.str.startswith("data/raw/")
    quarantine_path_mask = normalized_paths.str.startswith(
        "data/quarantine_duplicates/"
    )
    dataframe = dataframe[raw_path_mask & ~quarantine_path_mask].copy()
    conflict_hashes = set(
        dataframe.groupby("md5")
        .filter(
            lambda group: group["label"].nunique() > 1
            or group["magnification"].nunique() > 1
        )["md5"]
    )
    dataframe["audit_decision"] = dataframe.apply(
        lambda row: (
            "remove_label_conflict"
            if row["md5"] in conflict_hashes
            else "remove_same_class_dup" if row["is_duplicate"] else "keep"
        ),
        axis=1,
    )
    dataframe.to_csv(audit_path, index=False, encoding="utf-8")

    quarantine_dir = project_dir / "data" / "quarantine_duplicates"
    excluded_rows = dataframe[dataframe["audit_decision"] != "keep"]
    for _, row in excluded_rows.iterrows():
        destination = (
            quarantine_dir
            / row["audit_decision"]
            / Path(row["rel_path"]).name
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.exists():
            source = project_dir / row["rel_path"]
            shutil.copy2(source, destination)

    clean_dataframe = dataframe[dataframe["audit_decision"] == "keep"]
    print("Decisions:\n", dataframe["audit_decision"].value_counts(), "\n")
    print(
        "Clean dataset counts:\n",
        pd.crosstab(
            clean_dataframe["magnification"],
            clean_dataframe["label"],
            margins=True,
        ),
    )
    return dataframe


def create_stratified_splits(
    project_dir: Path,
    overwrite: bool = False,
) -> Dict[str, pd.DataFrame]:
    """Create and summarize fixed stratified train, validation, and test splits.

    Args:
        project_dir: Project directory containing the audit CSV.
        overwrite: Whether to regenerate existing split CSV files.

    Returns:
        Split DataFrames keyed by magnification.
    """
    audit_dir = project_dir / "outputs" / "dataset_audit"
    split_paths = {
        magnification: audit_dir / f"splits_{magnification}.csv"
        for magnification in ["100x", "400x"]
    }
    existing_split_paths = {
        magnification: path
        for magnification, path in split_paths.items()
        if path.exists()
    }
    if existing_split_paths and not overwrite:
        print(
            "⚠️ Existing split CSVs found. Loading saved splits without "
            "modification (pass overwrite=True to force regeneration)."
        )
        return {
            magnification: pd.read_csv(path, encoding="utf-8")
            for magnification, path in existing_split_paths.items()
        }

    audit_dataframe = pd.read_csv(
        audit_dir / "dataset_audit.csv",
        encoding="utf-8",
    )
    normalized_paths = audit_dataframe["rel_path"].str.replace(
        "\\",
        "/",
        regex=False,
    )
    raw_image_mask = normalized_paths.str.startswith("data/raw/")
    quarantine_path_mask = normalized_paths.str.startswith(
        "data/quarantine_duplicates/"
    )
    clean_dataframe = audit_dataframe[
        (audit_dataframe["audit_decision"] == "keep")
        & raw_image_mask
        & ~quarantine_path_mask
    ].copy()
    split_dataframes: Dict[str, pd.DataFrame] = {}

    for magnification in ["100x", "400x"]:
        subset = clean_dataframe[
            clean_dataframe["magnification"] == magnification
        ].copy()
        train_dataframe, temporary_dataframe = train_test_split(
            subset,
            test_size=0.30,
            stratify=subset["label"],
            random_state=42,
        )
        validation_dataframe, test_dataframe = train_test_split(
            temporary_dataframe,
            test_size=0.50,
            stratify=temporary_dataframe["label"],
            random_state=42,
        )

        train_dataframe["split"] = "train"
        validation_dataframe["split"] = "val"
        test_dataframe["split"] = "test"
        split_dataframe = pd.concat(
            [train_dataframe, validation_dataframe, test_dataframe]
        ).sort_values(["split", "rel_path"])
        split_dataframe.to_csv(
            split_paths[magnification],
            index=False,
            encoding="utf-8",
        )
        split_dataframes[magnification] = split_dataframe
        print(f"=== {magnification} Split Summary ===")
        print(
            pd.crosstab(
                split_dataframe["split"],
                split_dataframe["label"],
                margins=True,
            ),
            "\n",
        )
    return split_dataframes
