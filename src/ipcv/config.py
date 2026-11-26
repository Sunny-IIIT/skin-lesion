"""Shared configuration, constants, and clinical class metadata."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

ACADEMIC_DISCLAIMER = (
    "Research prototype only — outputs are generated for educational and algorithmic "
    "evaluation and must not be used for medical diagnosis or clinical decision-making."
)

# Standard ISIC 2018 Task 3 / HAM10000 7-class diagnostic taxonomy
CLASS_NAMES: tuple[str, ...] = (
    "akiec",
    "bcc",
    "bkl",
    "df",
    "mel",
    "nv",
    "vasc",
)

FULL_CLASS_LABELS: dict[str, str] = {
    "akiec": "Actinic Keratoses & Intraepithelial Carcinoma",
    "bcc": "Basal Cell Carcinoma",
    "bkl": "Benign Keratosis-like Lesions",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic Nevi",
    "vasc": "Vascular Lesions",
}

CLASS_TO_IDX: dict[str, int] = {name: idx for idx, name in enumerate(CLASS_NAMES)}
IDX_TO_CLASS: dict[int, str] = {idx: name for idx, name in enumerate(CLASS_NAMES)}

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class IPCVConfig:
    """Central configuration for IPCV preprocessing, segmentation, and classification."""

    project_root: Path = field(default_factory=lambda: Path(__file__).resolve().parents[2])
    seg_image_size: tuple[int, int] = (256, 256)
    cls_image_size: tuple[int, int] = (224, 224)
    crop_padding_ratio: float = 0.18
    hair_kernel_size: int = 17
    hair_threshold: int = 18
    inpaint_radius: int = 3
    inpaint_method: str = "telea"
    clahe_clip_limit: float = 2.0
    clahe_tile_grid: tuple[int, int] = (8, 8)
    unet_encoder: str = "resnet34"
    cls_backbone: str = "efficientnet_b0"
    random_seed: int = 42

    @property
    def data_dir(self) -> Path:
        return self.project_root / "data"

    @property
    def checkpoints_dir(self) -> Path:
        return self.project_root / "checkpoints"

    @property
    def unet_checkpoint_path(self) -> Path:
        return self.checkpoints_dir / "unet_segmentation.pt"

    @property
    def classifier_checkpoint_path(self) -> Path:
        return self.checkpoints_dir / "efficientnet_classifier.pt"

    @property
    def classical_classifier_path(self) -> Path:
        return self.checkpoints_dir / "classical_rf_classifier.pkl"
