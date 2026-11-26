"""Dataset loaders, lesion-grouped splits, class-imbalance helpers, and safe augmentations."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Optional

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision import transforms
from torchvision.transforms import functional as TF

from src.ipcv.config import CLASS_NAMES, CLASS_TO_IDX, IMAGENET_MEAN, IMAGENET_STD
from src.ipcv.preprocessing import run_classical_preprocessing


@dataclass(frozen=True)
class DatasetSplits:
    """Container for non-overlapping patient/lesion-grouped splits."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    group_column: str


def _resolve_image_path(image_id: str, search_dirs: list[Path]) -> Optional[Path]:
    extensions = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    for directory in search_dirs:
        if not directory.exists():
            continue
        for ext in extensions:
            candidate = directory / f"{image_id}{ext}"
            if candidate.exists():
                return candidate
        direct = directory / image_id
        if direct.exists():
            return direct
    return None


def _resolve_mask_path(image_id: str, mask_dirs: list[Path]) -> Optional[Path]:
    patterns = (
        f"{image_id}_segmentation.png",
        f"{image_id}_mask.png",
        f"{image_id}.png",
        f"{image_id}.jpg",
    )
    for directory in mask_dirs:
        if not directory.exists():
            continue
        for pattern in patterns:
            candidate = directory / pattern
            if candidate.exists():
                return candidate
    return None


def load_ham10000_metadata(
    root_dir: str | Path,
    require_masks: bool = False,
) -> pd.DataFrame:
    """Load HAM10000 metadata CSV and resolve image/mask file paths.

    Expected layout under `root_dir`:
      - `HAM10000_metadata.csv` (or `metadata.csv`)
      - Images in `HAM10000_images_part_1`, `HAM10000_images_part_2`, `images`, or root
      - Optional masks in `masks`, `HAM10000_segmentations_lesion_tschandl`, or `segmentations`
    """
    root = Path(root_dir)
    csv_candidates = [root / "HAM10000_metadata.csv", root / "metadata.csv"]
    csv_path = next((p for p in csv_candidates if p.exists()), None)
    if csv_path is None:
        raise FileNotFoundError(
            f"Could not find HAM10000_metadata.csv or metadata.csv under {root}"
        )

    df = pd.read_csv(csv_path)
    if "image_id" not in df.columns or "dx" not in df.columns:
        raise ValueError("Metadata CSV must contain at least 'image_id' and 'dx' columns.")

    if "lesion_id" not in df.columns:
        df["lesion_id"] = df["patient_id"] if "patient_id" in df.columns else df["image_id"]

    image_dirs = [
        root / "HAM10000_images_part_1",
        root / "HAM10000_images_part_2",
        root / "images",
        root,
    ]
    mask_dirs = [
        root / "masks",
        root / "HAM10000_segmentations_lesion_tschandl",
        root / "segmentations",
    ]

    df = df.copy()
    df["dx"] = df["dx"].astype(str).str.lower().str.strip()
    df = df[df["dx"].isin(CLASS_TO_IDX)].reset_index(drop=True)
    df["image_path"] = df["image_id"].astype(str).apply(lambda i: _resolve_image_path(i, image_dirs))
    df["mask_path"] = df["image_id"].astype(str).apply(lambda i: _resolve_mask_path(i, mask_dirs))

    df = df[df["image_path"].notna()].reset_index(drop=True)
    if require_masks:
        df = df[df["mask_path"].notna()].reset_index(drop=True)

    df["image_path"] = df["image_path"].astype(str)
    df["mask_path"] = df["mask_path"].apply(lambda p: str(p) if p is not None else "")
    df["label_idx"] = df["dx"].map(CLASS_TO_IDX)
    return df


def load_isic2018_metadata(
    root_dir: str | Path,
    task: Literal["segmentation", "classification", "both"] = "both",
) -> pd.DataFrame:
    """Load ISIC 2018 Task 1 (segmentation) and/or Task 3 (classification) dataset."""
    root = Path(root_dir)
    records: list[dict[str, str]] = []

    task3_csv = root / "ISIC2018_Task3_Training_GroundTruth.csv"
    task3_img_dir = root / "ISIC2018_Task3_Training_Input"
    task1_img_dir = root / "ISIC2018_Task1-2_Training_Input"
    task1_mask_dir = root / "ISIC2018_Task1_Training_GroundTruth"

    if task in ("classification", "both") and task3_csv.exists():
        gt = pd.read_csv(task3_csv)
        id_col = "image" if "image" in gt.columns else "image_id"
        upper_classes = [c.upper() for c in CLASS_NAMES]
        for _, row in gt.iterrows():
            image_id = str(row[id_col])
            dx = "nv"
            for cls_upper in upper_classes:
                if cls_upper in row and float(row[cls_upper]) >= 0.5:
                    dx = cls_upper.lower()
                    break
            img_path = _resolve_image_path(image_id, [task3_img_dir, task1_img_dir, root / "images"])
            mask_path = _resolve_mask_path(image_id, [task1_mask_dir, root / "masks"])
            if img_path is None:
                continue
            if task == "both" and mask_path is None:
                continue
            lesion_id = str(row["lesion_id"]) if "lesion_id" in gt.columns else image_id
            records.append(
                {
                    "image_id": image_id,
                    "lesion_id": lesion_id,
                    "dx": dx,
                    "image_path": str(img_path),
                    "mask_path": str(mask_path) if mask_path is not None else "",
                }
            )
    elif task == "segmentation" and task1_img_dir.exists() and task1_mask_dir.exists():
        for img_path in sorted(task1_img_dir.glob("*")):
            if img_path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            image_id = img_path.stem
            mask_path = _resolve_mask_path(image_id, [task1_mask_dir, root / "masks"])
            if mask_path is None:
                continue
            records.append(
                {
                    "image_id": image_id,
                    "lesion_id": image_id,
                    "dx": "nv",
                    "image_path": str(img_path),
                    "mask_path": str(mask_path),
                }
            )

    if not records:
        raise FileNotFoundError(
            f"No valid ISIC 2018 records found under {root} for task='{task}'."
        )

    df = pd.DataFrame.from_records(records)
    df["label_idx"] = df["dx"].map(CLASS_TO_IDX)
    return df


def verify_no_group_leakage(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    group_col: str = "lesion_id",
) -> None:
    """Assert that zero patient/lesion IDs overlap across train, val, and test."""
    train_groups = set(train_df[group_col].astype(str))
    val_groups = set(val_df[group_col].astype(str))
    test_groups = set(test_df[group_col].astype(str))

    overlap_tv = train_groups & val_groups
    overlap_tt = train_groups & test_groups
    overlap_vt = val_groups & test_groups
    if overlap_tv or overlap_tt or overlap_vt:
        raise AssertionError(
            f"Group leakage detected on '{group_col}': "
            f"train∩val={len(overlap_tv)}, train∩test={len(overlap_tt)}, val∩test={len(overlap_vt)}"
        )


def create_grouped_splits(
    df: pd.DataFrame,
    group_col: str = "lesion_id",
    label_col: str = "dx",
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> DatasetSplits:
    """Create reproducible lesion/patient-grouped train/val/test splits.

    Uses StratifiedGroupKFold when enough groups and classes exist, with a deterministic
    group-level fallback for tiny synthetic datasets. Never splits by raw image rows.
    """
    if group_col not in df.columns:
        raise ValueError(f"Expected group column '{group_col}' in DataFrame.")
    if not (0.0 < val_ratio < 0.5 and 0.0 < test_ratio < 0.5 and (val_ratio + test_ratio) < 0.8):
        raise ValueError("val_ratio and test_ratio must be in (0, 0.5) and sum < 0.8.")

    groups = df[group_col].astype(str).to_numpy()
    labels = df[label_col].astype(str).to_numpy()
    unique_groups = np.unique(groups)

    if len(unique_groups) < 3:
        raise ValueError(f"Need at least 3 distinct groups in '{group_col}' to split.")

    # Use StratifiedGroupKFold if enough groups exist for multi-fold stratification
    n_splits_outer = max(3, min(10, round(1.0 / test_ratio), len(unique_groups)))
    try:
        sgkf_test = StratifiedGroupKFold(n_splits=n_splits_outer, shuffle=True, random_state=seed)
        train_val_idx, test_idx = next(sgkf_test.split(df, labels, groups))

        train_val_df = df.iloc[train_val_idx].reset_index(drop=True)
        test_df = df.iloc[test_idx].reset_index(drop=True)

        remaining_groups = len(train_val_df[group_col].unique())
        rel_val_ratio = val_ratio / (1.0 - test_ratio)
        n_splits_inner = max(2, min(10, round(1.0 / rel_val_ratio), remaining_groups))
        sgkf_val = StratifiedGroupKFold(n_splits=n_splits_inner, shuffle=True, random_state=seed + 1)
        tr_idx, val_idx = next(
            sgkf_val.split(
                train_val_df,
                train_val_df[label_col].astype(str).to_numpy(),
                train_val_df[group_col].astype(str).to_numpy(),
            )
        )
        train_df = train_val_df.iloc[tr_idx].reset_index(drop=True)
        val_df = train_val_df.iloc[val_idx].reset_index(drop=True)
    except Exception:
        # Deterministic group-shuffled fallback for very small datasets
        rng = np.random.default_rng(seed)
        shuffled_groups = unique_groups.copy()
        rng.shuffle(shuffled_groups)
        n_test = max(1, int(round(len(shuffled_groups) * test_ratio)))
        n_val = max(1, int(round(len(shuffled_groups) * val_ratio)))
        test_g = set(shuffled_groups[:n_test])
        val_g = set(shuffled_groups[n_test : n_test + n_val])
        train_g = set(shuffled_groups[n_test + n_val :])

        train_df = df[df[group_col].astype(str).isin(train_g)].reset_index(drop=True)
        val_df = df[df[group_col].astype(str).isin(val_g)].reset_index(drop=True)
        test_df = df[df[group_col].astype(str).isin(test_g)].reset_index(drop=True)

    verify_no_group_leakage(train_df, val_df, test_df, group_col=group_col)
    return DatasetSplits(train=train_df, val=val_df, test=test_df, group_column=group_col)


def compute_class_weights(
    labels: np.ndarray | list[int],
    num_classes: int = len(CLASS_NAMES),
    smoothing: float = 0.0,
) -> torch.Tensor:
    """Compute balanced inverse-frequency class weights for imbalanced skin lesion datasets."""
    label_arr = np.asarray(labels, dtype=np.int64)
    counts = np.bincount(label_arr, minlength=num_classes).astype(np.float64)
    total = float(counts.sum())
    weights = np.zeros(num_classes, dtype=np.float32)
    present = counts > 0
    if present.any():
        # Optional smoothing (0 = pure inverse frequency, 0.5 = sqrt dampened)
        eff = np.where(present, np.power(counts, 1.0 - smoothing), 1.0)
        raw = total / (num_classes * eff)
        raw = np.where(present, raw, 0.0)
        mean_present = raw[present].mean()
        if mean_present > 0:
            raw = raw / mean_present
        weights = raw.astype(np.float32)
    return torch.tensor(weights, dtype=torch.float32)


def create_weighted_sampler(labels: np.ndarray | list[int]) -> WeightedRandomSampler:
    """Build a PyTorch WeightedRandomSampler inversely proportional to class frequency."""
    label_arr = np.asarray(labels, dtype=np.int64)
    class_weights = compute_class_weights(label_arr)
    sample_weights = class_weights[torch.as_tensor(label_arr, dtype=torch.long)].double()
    return WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(label_arr),
        replacement=True,
    )


def crop_padded_lesion(
    image_rgb: np.ndarray,
    mask: Optional[np.ndarray] = None,
    padding_ratio: float = 0.18,
) -> np.ndarray:
    """Crop tightly around a segmented lesion with symmetric padding, or return full image."""
    if mask is None:
        return image_rgb
    binary = mask > 0
    if not np.any(binary):
        return image_rgb

    ys, xs = np.where(binary)
    y_min, y_max = int(ys.min()), int(ys.max())
    x_min, x_max = int(xs.min()), int(xs.max())
    box_h = max(1, y_max - y_min + 1)
    box_w = max(1, x_max - x_min + 1)

    pad_y = int(round(box_h * padding_ratio))
    pad_x = int(round(box_w * padding_ratio))

    h, w = image_rgb.shape[:2]
    y0 = max(0, y_min - pad_y)
    y1 = min(h, y_max + pad_y + 1)
    x0 = max(0, x_min - pad_x)
    x1 = min(w, x_max + pad_x + 1)
    return image_rgb[y0:y1, x0:x1]


class SafeDermoscopyPairAugment:
    """Geometry-preserving augmentations for dermoscopic images and optional masks.

    Applies flips, small rotations (+/-15 deg), and mild photometric jitter.
    Avoids elastic/perspective/shear warping that could corrupt lesion asymmetry (A)
    or border irregularity (B).
    """

    def __init__(
        self,
        max_rotation_deg: float = 15.0,
        brightness: float = 0.10,
        contrast: float = 0.10,
        saturation: float = 0.08,
    ) -> None:
        self.max_rotation_deg = max_rotation_deg
        self.color_jitter = transforms.ColorJitter(
            brightness=brightness,
            contrast=contrast,
            saturation=saturation,
            hue=0.02,
        )

    def __call__(
        self,
        image: Image.Image,
        mask: Optional[Image.Image] = None,
    ) -> tuple[Image.Image, Optional[Image.Image]]:
        if random.random() < 0.5:
            image = TF.hflip(image)
            if mask is not None:
                mask = TF.hflip(mask)
        if random.random() < 0.5:
            image = TF.vflip(image)
            if mask is not None:
                mask = TF.vflip(mask)

        if self.max_rotation_deg > 0:
            angle = random.uniform(-self.max_rotation_deg, self.max_rotation_deg)
            image = TF.rotate(image, angle, interpolation=TF.InterpolationMode.BILINEAR)
            if mask is not None:
                mask = TF.rotate(mask, angle, interpolation=TF.InterpolationMode.NEAREST)

        image = self.color_jitter(image)
        return image, mask


class SkinLesionSegmentationDataset(Dataset[tuple[torch.Tensor, torch.Tensor, str]]):
    """PyTorch Dataset yielding normalized 256x256 images and binary masks."""

    def __init__(
        self,
        df: pd.DataFrame,
        image_size: tuple[int, int] = (256, 256),
        augment: bool = False,
        apply_classical_preprocessing: bool = True,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.image_size = image_size
        self.augment = SafeDermoscopyPairAugment() if augment else None
        self.apply_classical_preprocessing = apply_classical_preprocessing
        self.normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        row = self.df.iloc[idx]
        img_bgr = cv2.imread(str(row["image_path"]), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise FileNotFoundError(f"Failed to read image: {row['image_path']}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        if self.apply_classical_preprocessing:
            prep = run_classical_preprocessing(img_rgb, target_size=self.image_size)
            img_rgb = prep.clahe_rgb
        else:
            img_rgb = cv2.resize(img_rgb, self.image_size, interpolation=cv2.INTER_AREA)

        mask_path = str(row.get("mask_path", ""))
        if not mask_path:
            raise ValueError(f"Segmentation dataset requires mask_path for {row['image_id']}")
        mask_gray = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        if mask_gray is None:
            raise FileNotFoundError(f"Failed to read mask: {mask_path}")
        mask_gray = cv2.resize(mask_gray, self.image_size, interpolation=cv2.INTER_NEAREST)
        mask_bin = ((mask_gray > 127).astype(np.uint8) * 255)

        pil_img = Image.fromarray(img_rgb)
        pil_mask = Image.fromarray(mask_bin)

        if self.augment is not None:
            pil_img, pil_mask = self.augment(pil_img, pil_mask)

        img_tensor = self.normalize(TF.to_tensor(pil_img))
        mask_tensor = (TF.to_tensor(pil_mask) > 0.5).float()
        return img_tensor, mask_tensor, str(row["image_id"])


class SkinLesionClassificationDataset(Dataset[tuple[torch.Tensor, torch.Tensor, str]]):
    """PyTorch Dataset yielding 224x224 padded lesion crops and class indices."""

    def __init__(
        self,
        df: pd.DataFrame,
        image_size: tuple[int, int] = (224, 224),
        padding_ratio: float = 0.18,
        augment: bool = False,
        apply_classical_preprocessing: bool = True,
    ) -> None:
        self.df = df.reset_index(drop=True)
        self.image_size = image_size
        self.padding_ratio = padding_ratio
        self.augment = SafeDermoscopyPairAugment() if augment else None
        self.apply_classical_preprocessing = apply_classical_preprocessing
        self.normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, str]:
        row = self.df.iloc[idx]
        img_bgr = cv2.imread(str(row["image_path"]), cv2.IMREAD_COLOR)
        if img_bgr is None:
            raise FileNotFoundError(f"Failed to read image: {row['image_path']}")
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

        if self.apply_classical_preprocessing:
            prep = run_classical_preprocessing(img_rgb, target_size=(256, 256))
            img_rgb = prep.clahe_rgb

        mask_path = str(row.get("mask_path", ""))
        if mask_path and Path(mask_path).exists():
            mask_gray = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if mask_gray is not None:
                mask_resized = cv2.resize(
                    mask_gray,
                    (img_rgb.shape[1], img_rgb.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
                img_rgb = crop_padded_lesion(
                    img_rgb,
                    mask=(mask_resized > 127).astype(np.uint8),
                    padding_ratio=self.padding_ratio,
                )

        img_resized = cv2.resize(img_rgb, self.image_size, interpolation=cv2.INTER_AREA)
        pil_img = Image.fromarray(img_resized)

        if self.augment is not None:
            pil_img, _ = self.augment(pil_img, None)

        img_tensor = self.normalize(TF.to_tensor(pil_img))
        label_idx = int(row["label_idx"]) if "label_idx" in row else CLASS_TO_IDX[str(row["dx"])]
        return img_tensor, torch.tensor(label_idx, dtype=torch.long), str(row["image_id"])
