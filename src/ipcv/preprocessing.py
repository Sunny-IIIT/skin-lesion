"""Classical IPCV preprocessing: hair removal (DullRazor-style) and LAB CLAHE."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np


@dataclass(frozen=True)
class PreprocessingArtifacts:
    """Intermediate images and diagnostics produced by classical preprocessing."""

    resized_rgb: np.ndarray
    grayscale: np.ndarray
    blackhat: np.ndarray
    hair_mask: np.ndarray
    hair_inpainted_rgb: np.ndarray
    clahe_rgb: np.ndarray
    hair_pixel_ratio: float


def resize_rgb_image(
    image_rgb: np.ndarray,
    target_size: tuple[int, int] = (256, 256),
) -> np.ndarray:
    """Resize an RGB uint8 image to (width, height) using bilinear/area interpolation."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB image, got shape {image_rgb.shape}")
    height, width = image_rgb.shape[:2]
    target_w, target_h = target_size
    interp = cv2.INTER_AREA if (width > target_w or height > target_h) else cv2.INTER_LINEAR
    return cv2.resize(image_rgb, (target_w, target_h), interpolation=interp)


def remove_hair_dullrazor(
    image_rgb: np.ndarray,
    kernel_size: int = 17,
    blackhat_threshold: int = 18,
    inpaint_radius: int = 3,
    inpaint_method: Literal["telea", "ns"] = "telea",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Remove dark hair strands and ruler/marker artifacts using Black-Hat + inpainting.

    Steps (following classical DullRazor + OpenCV conventions):
    1. Convert RGB to grayscale.
    2. Apply morphological Black-Hat with an elliptical structuring element to isolate
       thin dark hair structures on lighter skin/lesion backgrounds.
    3. Threshold and slightly dilate the hair mask so hair edges are covered cleanly.
    4. Reconstruct occluded pixels using Telea (`cv2.INPAINT_TELEA`) or
       Navier-Stokes (`cv2.INPAINT_NS`).

    Returns:
        (inpainted_rgb, hair_mask_uint8, grayscale, blackhat)
    """
    if image_rgb.dtype != np.uint8:
        image_rgb = np.clip(image_rgb, 0, 255).astype(np.uint8)

    grayscale = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)

    # Combine directional line kernels and an elliptical kernel for robust hair isolation
    ksize = max(3, kernel_size | 1)
    ellipse_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    blackhat = cv2.morphologyEx(grayscale, cv2.MORPH_BLACKHAT, ellipse_kernel)

    # Suppress subtle skin texture while preserving sharp hair filaments
    _, hair_mask = cv2.threshold(blackhat, blackhat_threshold, 255, cv2.THRESH_BINARY)

    # Clean tiny isolated noise dots and gently dilate hair strands before inpainting
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    hair_mask = cv2.morphologyEx(hair_mask, cv2.MORPH_OPEN, open_kernel, iterations=1)
    hair_mask = cv2.dilate(hair_mask, open_kernel, iterations=1)

    flags = cv2.INPAINT_NS if inpaint_method.lower() == "ns" else cv2.INPAINT_TELEA

    # Guard against degenerate masks covering almost the entire image
    mask_ratio = float(np.count_nonzero(hair_mask)) / float(hair_mask.size)
    if mask_ratio == 0.0 or mask_ratio > 0.35:
        return image_rgb.copy(), hair_mask, grayscale, blackhat

    # OpenCV inpaint expects BGR or grayscale; channel order is symmetric for inpainting
    inpainted_bgr = cv2.inpaint(
        cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR),
        hair_mask,
        float(inpaint_radius),
        flags,
    )
    inpainted_rgb = cv2.cvtColor(inpainted_bgr, cv2.COLOR_BGR2RGB)
    return inpainted_rgb, hair_mask, grayscale, blackhat


def normalize_illumination_clahe(
    image_rgb: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> np.ndarray:
    """Normalize uneven dermoscopic illumination in CIE LAB color space.

    Converts RGB -> LAB, applies CLAHE strictly to the L (lightness) channel,
    and converts back to RGB so lesion chromaticity (a*, b* channels) is preserved.
    """
    if image_rgb.dtype != np.uint8:
        image_rgb = np.clip(image_rgb, 0, 255).astype(np.uint8)

    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_channel)

    merged_lab = cv2.merge((l_enhanced, a_channel, b_channel))
    return cv2.cvtColor(merged_lab, cv2.COLOR_LAB2RGB)


def run_classical_preprocessing(
    image_rgb: np.ndarray,
    target_size: tuple[int, int] = (256, 256),
    hair_kernel_size: int = 17,
    hair_threshold: int = 18,
    inpaint_radius: int = 3,
    inpaint_method: Literal["telea", "ns"] = "telea",
    clahe_clip_limit: float = 2.0,
    clahe_tile_grid: tuple[int, int] = (8, 8),
) -> PreprocessingArtifacts:
    """Run standardized resize -> Black-Hat hair inpainting -> LAB CLAHE."""
    resized = resize_rgb_image(image_rgb, target_size=target_size)
    inpainted, hair_mask, grayscale, blackhat = remove_hair_dullrazor(
        resized,
        kernel_size=hair_kernel_size,
        blackhat_threshold=hair_threshold,
        inpaint_radius=inpaint_radius,
        inpaint_method=inpaint_method,
    )
    clahe_rgb = normalize_illumination_clahe(
        inpainted,
        clip_limit=clahe_clip_limit,
        tile_grid_size=clahe_tile_grid,
    )
    hair_ratio = float(np.count_nonzero(hair_mask)) / float(hair_mask.size)
    return PreprocessingArtifacts(
        resized_rgb=resized,
        grayscale=grayscale,
        blackhat=blackhat,
        hair_mask=hair_mask,
        hair_inpainted_rgb=inpainted,
        clahe_rgb=clahe_rgb,
        hair_pixel_ratio=hair_ratio,
    )
