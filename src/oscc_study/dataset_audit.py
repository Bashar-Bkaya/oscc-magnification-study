"""Dataset inventory, exact MD5 duplicate auditing, and stratified splitting."""

from concurrent.futures import ThreadPoolExecutor
from hashlib import md5
from pathlib import Path
import shutil
from typing import Dict, List, Optional, Tuple

import pandas as pd
from sklearn.model_selection import train_test_split

from oscc_study.paths import AUDIT_DIR, MAGNIFICATIONS, PROJECT_DIR

# Supported image extensions and fixed split seed.
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp"}
VALID_LABELS = {"Normal", "OSCC"}
SPLIT_RANDOM_STATE = 42


# Normalize relative path strings to forward-slash POSIX format.
def _normalize_rel_paths(series: pd.Series) -> pd.Series:
    """Convert path separators in a Series to forward slashes."""
    return series.astype(str).str.replace("\\", "/", regex=False)


# Keep only rows pointing strictly to data/raw and outside quarantine.
def _filter_raw_rows(dataframe: pd.DataFrame) -> pd.DataFrame:
    """Filter an audit DataFrame to strictly raw dataset paths."""
    normalized_paths = _normalize_rel_paths(dataframe["rel_path"])
    raw_mask = normalized_paths.str.startswith("data/raw/")
    quarantine_mask = normalized_paths.str.startswith(
        "data/quarantine_duplicates/"
    )
    filtered = dataframe[raw_mask & ~quarantine_mask].copy()
    filtered["rel_path"] = normalized_paths[raw_mask & ~quarantine_mask]
    return filtered


# Parse magnification and class label strictly from a raw image path.
def _infer_magnification_and_label(relative_path: str) -> Tuple[str, str]:
    """Infer magnification and class label or raise ValueError if ambiguous."""
    path_lower = relative_path.lower()

    # Determine microscopic magnification strictly from set folder name.
    has_100x = "first set" in path_lower
    has_400x = "second set" in path_lower
    if has_100x == has_400x:
        raise ValueError(
            f"Cannot uniquely infer magnification from path: {relative_path}"
        )
    magnification = "100x" if has_100x else "400x"

    # Determine histopathological class strictly from folder or filename.
    has_normal = "normal" in path_lower
    has_oscc = "oscc" in path_lower
    if has_normal == has_oscc:
        raise ValueError(
            f"Cannot uniquely infer class label from path: {relative_path}"
        )
    label = "Normal" if has_normal else "OSCC"
    return magnification, label


# Discover all non-hidden image files under data/raw in deterministic order.
def _raw_image_files(project_dir: Path) -> List[Path]:
    """Return sorted raw image files while excluding hidden and quarantine paths."""
    raw_data_dir = project_dir / "data" / "raw"
    if not raw_data_dir.is_dir():
        raise FileNotFoundError(f"Raw dataset directory not found: {raw_data_dir}")

    quarantine_dir = (
        project_dir / "data" / "quarantine_duplicates"
    ).resolve()
    image_files: List[Path] = []

    # Traverse data/raw only and skip hidden files, hidden folders, and non-images.
    for file_path in raw_data_dir.rglob("*"):
        if not file_path.is_file():
            continue
        rel_parts = file_path.relative_to(raw_data_dir).parts
        if any(part.startswith(".") for part in rel_parts):
            continue
        if file_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        # Explicitly reject any symlink or path resolving inside quarantine.
        try:
            file_path.resolve().relative_to(quarantine_dir)
        except ValueError:
            image_files.append(file_path)

    # Sort paths deterministically in case-insensitive POSIX order.
    image_files.sort(
        key=lambda file_path: (
            file_path.relative_to(project_dir).as_posix().casefold()
        )
    )
    return image_files


# Print a summary crosstab of raw images grouped by magnification and class.
def print_image_inventory(project_dir: Path = PROJECT_DIR) -> None:
    """Print raw-image counts grouped by magnification and class."""
    print("Resolved project_dir:", project_dir)
    records: List[Dict[str, str]] = []

    # Collect magnification and label metadata for every raw image.
    for file_path in _raw_image_files(project_dir):
        relative_path = file_path.relative_to(project_dir).as_posix()
        magnification, label = _infer_magnification_and_label(relative_path)
        records.append({"magnification": magnification, "label": label})

    dataframe = pd.DataFrame(records)
    print(f"Total raw images: {len(dataframe)}")
    if not dataframe.empty:
        print(
            pd.crosstab(
                dataframe["magnification"],
                dataframe["label"],
                margins=True,
            )
        )


# Hash all raw images with MD5 and save the initial dataset audit CSV.
def audit_dataset(project_dir: Path = PROJECT_DIR) -> pd.DataFrame:
    """Compute exact MD5 hashes for raw images and save dataset_audit.csv."""

    # Hash a single raw image and extract its metadata record.
    def audit_file(file_path: Path) -> Dict[str, str]:
        """Build one audit record with POSIX path, metadata, and MD5 digest."""
        relative_path = file_path.relative_to(project_dir).as_posix()
        magnification, label = _infer_magnification_and_label(relative_path)
        return {
            "rel_path": relative_path,
            "magnification": magnification,
            "label": label,
            "md5": md5(file_path.read_bytes()).hexdigest(),
        }

    # Hash images in parallel while preserving deterministic sorted order.
    image_files = _raw_image_files(project_dir)
    with ThreadPoolExecutor(max_workers=16) as executor:
        records = list(executor.map(audit_file, image_files))

    # Flag exact duplicate copies by keeping the first sorted occurrence.
    dataframe = pd.DataFrame(records)
    dataframe["is_duplicate"] = dataframe.duplicated(
        subset=["md5"],
        keep="first",
    )
    print("Total raw images audited:", len(dataframe))
    print("Total exact duplicate copies:", int(dataframe["is_duplicate"].sum()))

    # Persist the initial audit table to outputs/dataset_audit.
    audit_dir = project_dir / "outputs" / "dataset_audit"
    audit_dir.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(
        audit_dir / "dataset_audit.csv",
        index=False,
        encoding="utf-8",
    )
    print("Saved dataset_audit.csv successfully.")
    return dataframe


# Print all exact duplicate groups and report label or magnification conflicts.
def inspect_duplicate_conflicts(
    audit_path: Optional[Path] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Inspect duplicate MD5 groups and identify cross-class conflicts."""
    target_path = audit_path or (AUDIT_DIR / "dataset_audit.csv")
    dataframe = pd.read_csv(target_path, encoding="utf-8")

    # Select all rows belonging to any duplicated MD5 hash.
    duplicates = dataframe[
        dataframe.duplicated(subset=["md5"], keep=False)
    ].sort_values(["md5", "rel_path"])
    print(
        duplicates[
            ["magnification", "label", "rel_path", "md5"]
        ].to_string(index=False)
    )

    # Identify hashes that disagree on label or magnification.
    conflicts = duplicates.groupby("md5").filter(
        lambda group: group["label"].nunique() > 1
        or group["magnification"].nunique() > 1
    )
    print("\nCross-class / cross-magnification conflicting images:", len(conflicts))
    return duplicates, conflicts


# Apply deduplication rules, synchronize quarantine copies, and print clean counts.
def apply_audit_decisions(project_dir: Path = PROJECT_DIR) -> pd.DataFrame:
    """Assign audit decisions, sync quarantine copies cleanly, and print totals."""
    audit_path = project_dir / "outputs" / "dataset_audit" / "dataset_audit.csv"
    dataframe = _filter_raw_rows(pd.read_csv(audit_path, encoding="utf-8"))

    # Recompute duplicate flags deterministically on strictly raw rows.
    dataframe = dataframe.sort_values(
        by="rel_path",
        key=lambda col: col.str.casefold(),
    ).reset_index(drop=True)
    dataframe["is_duplicate"] = dataframe.duplicated(
        subset=["md5"],
        keep="first",
    )

    # Mark cross-class/cross-magnification conflicts and same-class extra copies.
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

    # Reconcile quarantine subfolders without modifying any files in data/raw.
    quarantine_dir = project_dir / "data" / "quarantine_duplicates"
    for decision in ("remove_label_conflict", "remove_same_class_dup"):
        decision_dir = quarantine_dir / decision
        decision_dir.mkdir(parents=True, exist_ok=True)
        subset = dataframe[dataframe["audit_decision"] == decision]

        # Map expected quarantine filenames to their raw source paths and hashes.
        expected_files: Dict[str, Tuple[Path, str]] = {}
        for _, row in subset.iterrows():
            filename = Path(row["rel_path"]).name
            if filename in expected_files:
                raise ValueError(
                    f"Duplicate basename in quarantine folder {decision}: {filename}"
                )
            expected_files[filename] = (
                project_dir / row["rel_path"],
                str(row["md5"]),
            )

        # Remove stale image files left over from earlier runs.
        for existing in decision_dir.iterdir():
            if (
                existing.is_file()
                and existing.suffix.lower() in IMAGE_EXTENSIONS
                and existing.name not in expected_files
            ):
                existing.unlink()

        # Copy missing or mismatched excluded images into quarantine.
        for filename, (source, expected_md5) in expected_files.items():
            destination = decision_dir / filename
            if (
                destination.exists()
                and md5(destination.read_bytes()).hexdigest() == expected_md5
            ):
                continue
            shutil.copy2(source, destination)

    # Print audit decision summary and resulting clean dataset counts.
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


# Validate that a split DataFrame is leak-free and points strictly to data/raw.
def validate_split_dataframe(
    dataframe: pd.DataFrame,
    project_dir: Path,
    source: Path,
) -> pd.DataFrame:
    """Validate split schema, uniqueness, and raw-only path constraints."""
    required_columns = {
        "rel_path",
        "magnification",
        "label",
        "md5",
        "audit_decision",
        "split",
    }

    # Verify required columns and non-null values.
    missing_columns = required_columns.difference(dataframe.columns)
    if missing_columns:
        raise ValueError(
            f"Split file {source} is missing columns: {sorted(missing_columns)}"
        )
    if dataframe.empty or dataframe[list(required_columns)].isna().any().any():
        raise ValueError(f"Split file {source} is empty or contains null values.")

    # Verify audit decisions, labels, magnifications, and split names.
    if not dataframe["audit_decision"].eq("keep").all():
        raise ValueError(f"Split file {source} contains non-kept audit rows.")
    if not dataframe["label"].isin(VALID_LABELS).all():
        raise ValueError(f"Split file {source} contains unknown labels.")
    if not dataframe["magnification"].isin(set(MAGNIFICATIONS)).all():
        raise ValueError(f"Split file {source} contains unknown magnifications.")
    if set(dataframe["split"]) != {"train", "val", "test"}:
        raise ValueError(f"Split file {source} must contain train, val, and test.")

    # Enforce zero duplicate image paths and zero duplicate MD5 hashes.
    if dataframe["rel_path"].duplicated().any():
        raise ValueError(f"Split file {source} contains duplicate paths.")
    if dataframe["md5"].duplicated().any():
        raise ValueError(f"Split file {source} contains duplicate image hashes.")

    # Verify every path resolves strictly under data/raw and outside quarantine.
    project_root = project_dir.resolve()
    raw_root = (project_root / "data" / "raw").resolve()
    quarantine_root = (
        project_root / "data" / "quarantine_duplicates"
    ).resolve()
    validated = dataframe.copy()
    normalized_paths = _normalize_rel_paths(validated["rel_path"])
    validated["rel_path"] = normalized_paths

    for relative_path in normalized_paths:
        if (
            not relative_path.startswith("data/raw/")
            or relative_path.startswith("data/quarantine_duplicates/")
            or ".." in Path(relative_path).parts
        ):
            raise ValueError(
                f"Split file {source} contains a non-raw path: {relative_path}"
            )
        resolved_path = (project_root / relative_path).resolve()
        try:
            resolved_path.relative_to(quarantine_root)
        except ValueError:
            pass
        else:
            raise ValueError(
                f"Split file {source} contains a quarantined path: {relative_path}"
            )
        try:
            resolved_path.relative_to(raw_root)
        except ValueError as error:
            raise ValueError(
                f"Split file {source} contains a path outside data/raw: "
                f"{relative_path}"
            ) from error

    return validated


# Assert zero path or MD5 overlap across magnification split tables.
def _validate_cross_magnification_disjointness(
    split_dataframes: Dict[str, pd.DataFrame],
) -> None:
    """Ensure 100x and 400x splits share zero image paths and zero MD5 hashes."""
    combined = pd.concat(split_dataframes.values(), ignore_index=True)
    if combined["rel_path"].duplicated().any():
        raise ValueError("Split CSVs overlap on image paths across magnifications.")
    if combined["md5"].duplicated().any():
        raise ValueError("Split CSVs overlap on MD5 hashes across magnifications.")


# Create or load fixed stratified 70/15/15 train/val/test splits per magnification.
def create_stratified_splits(
    project_dir: Path = PROJECT_DIR,
    overwrite: bool = False,
    random_state: int = SPLIT_RANDOM_STATE,
) -> Dict[str, pd.DataFrame]:
    """Generate and validate fixed stratified 70/15/15 splits per magnification."""
    audit_dir = project_dir / "outputs" / "dataset_audit"
    split_paths = {
        magnification: audit_dir / f"splits_{magnification}.csv"
        for magnification in MAGNIFICATIONS
    }
    existing_split_paths = {
        magnification: path
        for magnification, path in split_paths.items()
        if path.exists()
    }

    # Protect existing splits unless overwrite=True, and reject partial split state.
    if existing_split_paths and not overwrite:
        if len(existing_split_paths) != len(split_paths):
            missing = sorted(set(split_paths).difference(existing_split_paths))
            raise FileNotFoundError(
                f"Incomplete split files found; missing {missing}. "
                "Inspect outputs/dataset_audit or pass overwrite=True."
            )
        print(
            "Existing split CSVs found. Loading saved splits without "
            "modification (pass overwrite=True to force regeneration)."
        )
        existing_splits: Dict[str, pd.DataFrame] = {}
        for magnification, path in existing_split_paths.items():
            split_dataframe = validate_split_dataframe(
                pd.read_csv(path, encoding="utf-8"),
                project_dir,
                path,
            )
            if not split_dataframe["magnification"].eq(magnification).all():
                raise ValueError(
                    f"Split file {path} contains rows for another magnification."
                )
            existing_splits[magnification] = split_dataframe
        _validate_cross_magnification_disjointness(existing_splits)
        return existing_splits

    # Load audit CSV and filter strictly to kept raw images.
    audit_dataframe = _filter_raw_rows(
        pd.read_csv(audit_dir / "dataset_audit.csv", encoding="utf-8")
    )
    clean_dataframe = audit_dataframe[
        audit_dataframe["audit_decision"] == "keep"
    ].copy()
    if clean_dataframe["rel_path"].duplicated().any():
        raise ValueError("Clean audit rows contain duplicate image paths.")
    if clean_dataframe["md5"].duplicated().any():
        raise ValueError("Clean audit rows contain duplicate image hashes.")

    # Generate stratified 70/15/15 splits separately for 100x and 400x.
    split_dataframes: Dict[str, pd.DataFrame] = {}
    for magnification in MAGNIFICATIONS:
        subset = clean_dataframe[
            clean_dataframe["magnification"] == magnification
        ].copy()
        train_dataframe, temporary_dataframe = train_test_split(
            subset,
            test_size=0.30,
            stratify=subset["label"],
            random_state=random_state,
        )
        validation_dataframe, test_dataframe = train_test_split(
            temporary_dataframe,
            test_size=0.50,
            stratify=temporary_dataframe["label"],
            random_state=random_state,
        )

        # Label each partition and validate zero leakage before writing to disk.
        train_dataframe["split"] = "train"
        validation_dataframe["split"] = "val"
        test_dataframe["split"] = "test"
        split_dataframe = pd.concat(
            [train_dataframe, validation_dataframe, test_dataframe]
        ).sort_values(["split", "rel_path"])
        split_dataframe = validate_split_dataframe(
            split_dataframe,
            project_dir,
            split_paths[magnification],
        )
        split_dataframes[magnification] = split_dataframe

    # Validate cross-magnification disjointness before persisting CSV files.
    _validate_cross_magnification_disjointness(split_dataframes)
    for magnification, split_dataframe in split_dataframes.items():
        split_dataframe.to_csv(
            split_paths[magnification],
            index=False,
            encoding="utf-8",
        )
        print(f"=== {magnification} Split Summary ===")
        print(
            pd.crosstab(
                split_dataframe["split"],
                split_dataframe["label"],
                margins=True,
            ),
            "\n",
        )

    total_clean = sum(len(df) for df in split_dataframes.values())
    print(
        f"Zero-leakage validation passed for {total_clean} clean images "
        "(0 MD5 overlap, 0 path overlap, 100% under data/raw)."
    )
    return split_dataframes
