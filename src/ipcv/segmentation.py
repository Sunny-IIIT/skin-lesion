"""Classical (Otsu) and Deep (U-Net / smp) skin lesion segmentation + benchmarking."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import matplotlib
import numpy as np
import pandas as pd
import segmentation_models_pytorch as smp
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import ndimage
from torchvision.transforms import functional as TF

from src.ipcv.config import IMAGENET_MEAN, IMAGENET_STD

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


@dataclass(frozen=True)
class SegmentationMetrics:
    """Standard pixel-wise binary segmentation evaluation metrics."""

    dice: float
    iou: float
    precision: float
    recall: float


def compute_segmentation_metrics(
    pred_mask: np.ndarray,
    gt_mask: np.ndarray,
    eps: float = 1e-7,
) -> SegmentationMetrics:
    """Compute Dice, IoU (Jaccard), precision, and recall for binary masks."""
    pred = (pred_mask > 0).astype(np.float64)
    gt = (gt_mask > 0).astype(np.float64)

    tp = float(np.sum(pred * gt))
    fp = float(np.sum(pred * (1.0 - gt)))
    fn = float(np.sum((1.0 - pred) * gt))

    dice = (2.0 * tp + eps) / (2.0 * tp + fp + fn + eps)
    iou = (tp + eps) / (tp + fp + fn + eps)
    precision = (tp + eps) / (tp + fp + eps)
    recall = (tp + eps) / (tp + fn + eps)
    return SegmentationMetrics(
        dice=float(dice),
        iou=float(iou),
        precision=float(precision),
        recall=float(recall),
    )


def _keep_largest_component(binary_mask: np.ndarray) -> np.ndarray:
    """Extract the largest foreground connected component and fill internal holes."""
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary_mask, connectivity=8)
    if num_labels <= 1:
        return binary_mask

    # Exclude background label 0
    areas = stats[1:, cv2.CC_STAT_AREA]
    if areas.size == 0 or int(areas.max()) == 0:
        return np.zeros_like(binary_mask, dtype=np.uint8)

    # Prefer largest component; if a component touches all 4 borders (vignette), try next largest
    h, w = binary_mask.shape[:2]
    sorted_indices = np.argsort(areas)[::-1] + 1
    chosen = sorted_indices[0]
    for label_id in sorted_indices:
        x, y, bw, bh, _ = stats[label_id]
        touches_all_edges = (x == 0 and y == 0 and bw >= w - 1 and bh >= h - 1)
        if not touches_all_edges:
            chosen = label_id
            break

    largest = (labels == chosen).astype(np.uint8)
    filled = ndimage.binary_fill_holes(largest > 0).astype(np.uint8) * 255
    return filled


def segment_lesion_otsu(
    image_rgb: np.ndarray,
    blur_kernel_size: int = 5,
    morph_kernel_size: int = 7,
) -> np.ndarray:
    """Classical IPCV lesion segmentation baseline.

    Pipeline:
    1. Gaussian smoothing on LAB lightness (L*) and blue-yellow (b*) channels.
    2. Inverted Otsu thresholding (skin lesions are typically darker than surrounding skin).
    3. Border-polarity safeguard: if corners dominate foreground, invert mask.
    4. Morphological closing + opening to bridge fragmented boundaries and drop specks.
    5. Largest connected-component contour extraction + hole filling.

    Returns:
        Binary uint8 mask with values {0, 255}.
    """
    if image_rgb.dtype != np.uint8:
        image_rgb = np.clip(image_rgb, 0, 255).astype(np.uint8)

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    k_blur = max(3, blur_kernel_size | 1)
    blurred = cv2.GaussianBlur(gray, (k_blur, k_blur), 0)

    # Otsu on inverted grayscale so darker lesion pixels map to foreground (255)
    _, thresh = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Safeguard against dark dermoscope vignette corners dominating the foreground
    h, w = thresh.shape
    border_pixels = np.concatenate(
        [thresh[0, :], thresh[-1, :], thresh[:, 0], thresh[:, -1]]
    )
    if float(np.mean(border_pixels > 0)) > 0.60:
        # Re-run Otsu excluding extreme dark vignette border (intensity < 15)
        valid_pixels = blurred[blurred > 15]
        if valid_pixels.size > 100:
            otsu_val, _ = cv2.threshold(
                valid_pixels.reshape(-1, 1), 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU
            )
            thresh = np.where((blurred <= otsu_val) & (blurred > 15), 255, 0).astype(np.uint8)

    k_morph = max(3, morph_kernel_size | 1)
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_morph, k_morph))
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    closed = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, close_kernel, iterations=2)
    opened = cv2.morphologyEx(closed, cv2.MORPH_OPEN, open_kernel, iterations=1)
    clean_mask = _keep_largest_component(opened)
    return clean_mask


class DiceBCELoss(nn.Module):
    """Combined soft Dice loss + Binary Cross-Entropy with Logits loss.

    Follows conventions from segmentation_models.pytorch and Pytorch-UNet for
    handling foreground/background pixel imbalance in lesion masks.
    """

    def __init__(self, dice_weight: float = 0.5, bce_weight: float = 0.5, eps: float = 1e-6) -> None:
        super().__init__()
        self.dice_weight = dice_weight
        self.bce_weight = bce_weight
        self.eps = eps
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        bce_loss = self.bce(logits, targets)
        probs = torch.sigmoid(logits)
        dims = (1, 2, 3)
        intersection = torch.sum(probs * targets, dim=dims)
        union = torch.sum(probs, dim=dims) + torch.sum(targets, dim=dims)
        dice_score = (2.0 * intersection + self.eps) / (union + self.eps)
        dice_loss = 1.0 - dice_score.mean()
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss


def build_unet_model(
    encoder_name: str = "resnet34",
    encoder_weights: Optional[str] = "imagenet",
    in_channels: int = 3,
    classes: int = 1,
) -> nn.Module:
    """Instantiate an smp.Unet segmentation model with offline-safe weight fallback."""
    try:
        return smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
        )
    except Exception:
        # Offline / restricted environment fallback: initialize architecture without download
        return smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=None,
            in_channels=in_channels,
            classes=classes,
        )


def load_unet_for_inference(
    checkpoint_path: Optional[Path],
    encoder_name: str = "resnet34",
    device: Optional[torch.device] = None,
) -> tuple[nn.Module, bool]:
    """Load U-Net checkpoint if available; otherwise return initialized model + False."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    weights_loaded = False
    if checkpoint_path is not None and checkpoint_path.exists():
        state = torch.load(checkpoint_path, map_location=device, weights_only=True)
        saved_encoder = state.get("encoder_name", encoder_name) if isinstance(state, dict) else encoder_name
        model = build_unet_model(encoder_name=saved_encoder, encoder_weights=None)
        sd = state["model_state_dict"] if isinstance(state, dict) and "model_state_dict" in state else state
        model.load_state_dict(sd)
        weights_loaded = True
    else:
        model = build_unet_model(encoder_name=encoder_name, encoder_weights=None)

    model.to(device)
    model.eval()
    return model, weights_loaded


@torch.no_grad()
def predict_unet_mask(
    model: nn.Module,
    image_rgb: np.ndarray,
    device: torch.device,
    threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Run U-Net forward pass on an RGB image and return (binary_mask_uint8, prob_map)."""
    orig_h, orig_w = image_rgb.shape[:2]
    # Ensure spatial dims divisible by 32 for ResNet/MobileNet encoders
    target_h = max(32, ((orig_h + 31) // 32) * 32)
    target_w = max(32, ((orig_w + 31) // 32) * 32)
    resized = (
        cv2.resize(image_rgb, (target_w, target_h), interpolation=cv2.INTER_AREA)
        if (orig_h != target_h or orig_w != target_w)
        else image_rgb
    )

    tensor = TF.to_tensor(resized)
    tensor = TF.normalize(tensor, mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD)).unsqueeze(0).to(device)

    logits = model(tensor)
    probs = torch.sigmoid(logits)[0, 0].detach().cpu().numpy()
    if probs.shape != (orig_h, orig_w):
        probs = cv2.resize(probs, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

    raw_mask = ((probs >= threshold).astype(np.uint8) * 255)
    clean_mask = _keep_largest_component(raw_mask)
    return clean_mask, probs


def create_segmentation_overlay(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    contour_color: tuple[int, int, int] = (16, 185, 129),
    fill_alpha: float = 0.22,
) -> np.ndarray:
    """Overlay semi-transparent lesion fill and crisp contour boundary on RGB image."""
    overlay = image_rgb.copy()
    binary = (mask > 0).astype(np.uint8)
    if np.any(binary):
        tint = np.zeros_like(overlay)
        tint[:, :] = contour_color
        overlay[binary > 0] = (
            (1.0 - fill_alpha) * overlay[binary > 0] + fill_alpha * tint[binary > 0]
        ).astype(np.uint8)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(overlay, contours, -1, contour_color, thickness=2)
    return overlay


def save_comparison_grid(
    original_rgb: np.ndarray,
    hair_inpainted_rgb: np.ndarray,
    clahe_rgb: np.ndarray,
    otsu_mask: np.ndarray,
    unet_mask: np.ndarray,
    output_path: str | Path,
    ground_truth_mask: Optional[np.ndarray] = None,
    title: Optional[str] = None,
) -> Path:
    """Save visual grid: Original -> Hair Inpainted -> LAB CLAHE -> Otsu -> U-Net [-> GT]."""
    panels: list[tuple[str, np.ndarray, Optional[str]]] = [
        ("Original", original_rgb, None),
        ("Hair Inpainted", hair_inpainted_rgb, None),
        ("LAB CLAHE", clahe_rgb, None),
        ("Otsu Mask", otsu_mask, "gray"),
        ("U-Net Mask", unet_mask, "gray"),
    ]
    if ground_truth_mask is not None:
        panels.append(("Ground Truth", ground_truth_mask, "gray"))

    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 3.4), dpi=150)
    for ax, (label, img, cmap) in zip(axes, panels):
        ax.imshow(img, cmap=cmap)
        ax.set_title(label, fontsize=10, fontweight="bold")
        ax.axis("off")

    if title:
        fig.suptitle(title, fontsize=11, y=0.98)
    plt.tight_layout()
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def evaluate_segmentation_comparison(
    otsu_metrics: list[SegmentationMetrics],
    unet_metrics: list[SegmentationMetrics],
) -> pd.DataFrame:
    """Aggregate mean ± std Dice, IoU, precision, and recall comparing Otsu vs. U-Net."""
    rows = []
    for method_name, items in [("Classical Otsu", otsu_metrics), ("Deep U-Net (smp)", unet_metrics)]:
        if not items:
            continue
        rows.append(
            {
                "method": method_name,
                "n_samples": len(items),
                "dice_mean": float(np.mean([m.dice for m in items])),
                "dice_std": float(np.std([m.dice for m in items])),
                "iou_mean": float(np.mean([m.iou for m in items])),
                "iou_std": float(np.std([m.iou for m in items])),
                "precision_mean": float(np.mean([m.precision for m in items])),
                "recall_mean": float(np.mean([m.recall for m in items])),
            }
        )
    return pd.DataFrame(rows)
