"""Unified end-to-end IPCV inference pipeline entrypoint."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
import time
from typing import Literal, Optional

import cv2
import numpy as np
from PIL import Image
import torch

from src.ipcv.classifier import (
    load_classifier_for_inference,
    predict_class_probabilities,
)
from src.ipcv.config import ACADEMIC_DISCLAIMER, IPCVConfig
from src.ipcv.dataset import crop_padded_lesion
from src.ipcv.features import ABCDTextureFeatures, extract_abcd_glcm_features
from src.ipcv.gradcam import generate_gradcam_overlay
from src.ipcv.preprocessing import run_classical_preprocessing
from src.ipcv.segmentation import (
    SegmentationMetrics,
    compute_segmentation_metrics,
    create_segmentation_overlay,
    load_unet_for_inference,
    predict_unet_mask,
    segment_lesion_otsu,
)


@dataclass
class IPCVModelBundle:
    """Holds loaded segmentation and classification models for low-latency inference."""

    device: torch.device
    unet_model: torch.nn.Module
    unet_weights_loaded: bool
    classifier_model: torch.nn.Module
    classifier_weights_loaded: bool
    config: IPCVConfig


@dataclass
class PipelineResult:
    """Structured output returned by `run_full_ipcv_pipeline`."""

    segmentation_mode: Literal["unet", "otsu"]
    device: str
    inference_ms: float
    unet_weights_loaded: bool
    classifier_weights_loaded: bool
    disclaimer: str

    # Stage images as base64-encoded PNG data URIs and raw RGB numpy arrays
    stage_images_base64: dict[str, str]
    stage_images_rgb: dict[str, np.ndarray]

    # Segmentation metrics and summary stats
    lesion_area_px: int
    lesion_area_ratio: float
    hair_artifact_ratio: float
    bounding_box: dict[str, int]
    segmentation_metrics_vs_gt: Optional[SegmentationMetrics]

    # Classical ABCD & GLCM features
    features: ABCDTextureFeatures

    # Classification predictions
    top_prediction: dict[str, object]
    class_probabilities: list[dict[str, object]]


_DEFAULT_BUNDLE: Optional[IPCVModelBundle] = None


def load_model_bundle(
    config: Optional[IPCVConfig] = None,
    device: Optional[torch.device] = None,
) -> IPCVModelBundle:
    """Load U-Net and EfficientNet-B0 models once for reuse across pipeline calls."""
    cfg = config or IPCVConfig()
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    unet_model, unet_loaded = load_unet_for_inference(
        cfg.unet_checkpoint_path,
        encoder_name=cfg.unet_encoder,
        device=dev,
    )
    cls_model, cls_loaded = load_classifier_for_inference(
        cfg.classifier_checkpoint_path,
        device=dev,
    )
    return IPCVModelBundle(
        device=dev,
        unet_model=unet_model,
        unet_weights_loaded=unet_loaded,
        classifier_model=cls_model,
        classifier_weights_loaded=cls_loaded,
        config=cfg,
    )


def _get_default_bundle(config: Optional[IPCVConfig] = None) -> IPCVModelBundle:
    global _DEFAULT_BUNDLE
    if _DEFAULT_BUNDLE is None:
        _DEFAULT_BUNDLE = load_model_bundle(config=config)
    return _DEFAULT_BUNDLE


def decode_image_bytes(image_bytes: bytes) -> np.ndarray:
    """Decode raw uploaded image bytes into an HxWx3 uint8 RGB numpy array."""
    if not image_bytes:
        raise ValueError("Empty image payload.")
    with Image.open(BytesIO(image_bytes)) as img:
        rgb = img.convert("RGB")
        return np.asarray(rgb, dtype=np.uint8)


def encode_rgb_to_png_base64(image_rgb: np.ndarray) -> str:
    """Encode an RGB or grayscale numpy image to a PNG base64 string (without data prefix)."""
    if image_rgb.ndim == 2:
        pil_img = Image.fromarray(image_rgb, mode="L")
    else:
        pil_img = Image.fromarray(image_rgb, mode="RGB")
    buffer = BytesIO()
    pil_img.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _compute_bounding_box(mask: np.ndarray) -> dict[str, int]:
    ys, xs = np.where(mask > 0)
    if ys.size == 0:
        h, w = mask.shape[:2]
        return {"x": 0, "y": 0, "width": w, "height": h}
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())
    return {"x": x0, "y": y0, "width": x1 - x0 + 1, "height": y1 - y0 + 1}


def run_full_ipcv_pipeline(
    image_bytes: bytes,
    segmentation_mode: Literal["unet", "otsu"] = "unet",
    bundle: Optional[IPCVModelBundle] = None,
    ground_truth_mask_bytes: Optional[bytes] = None,
    config: Optional[IPCVConfig] = None,
) -> PipelineResult:
    """Run the complete Skin Lesion IPCV pipeline from raw image bytes.

    Stages:
      1. Decode & resize to standardized 256x256
      2. Classical DullRazor Black-Hat hair detection + Telea inpainting
      3. CIE LAB L-channel CLAHE illumination normalization
      4. Segmentation (`unet` via smp.Unet or `otsu` classical morphology baseline)
      5. ABCD + GLCM feature extraction inside the segmented lesion
      6. Padded lesion crop (224x224) classification via EfficientNet-B0
      7. Grad-CAM explainability overlay for the predicted class
    """
    t0 = time.perf_counter()
    if segmentation_mode not in ("unet", "otsu"):
        raise ValueError(f"Unsupported segmentation_mode '{segmentation_mode}'. Use 'unet' or 'otsu'.")

    active_bundle = bundle or _get_default_bundle(config=config)
    cfg = active_bundle.config

    raw_rgb = decode_image_bytes(image_bytes)
    prep = run_classical_preprocessing(
        raw_rgb,
        target_size=cfg.seg_image_size,
        hair_kernel_size=cfg.hair_kernel_size,
        hair_threshold=cfg.hair_threshold,
        inpaint_radius=cfg.inpaint_radius,
        inpaint_method="telea",
        clahe_clip_limit=cfg.clahe_clip_limit,
        clahe_tile_grid=cfg.clahe_tile_grid,
    )

    otsu_mask = segment_lesion_otsu(prep.clahe_rgb)
    if segmentation_mode == "unet":
        unet_mask, _ = predict_unet_mask(
            active_bundle.unet_model,
            prep.clahe_rgb,
            device=active_bundle.device,
        )
        # Before a trained U-Net checkpoint is saved, fall back to Otsu after running
        # the forward pass so the UI receives a coherent lesion boundary and ABCD readout.
        if not active_bundle.unet_weights_loaded:
            active_mask = otsu_mask
        else:
            active_mask = unet_mask
    else:
        active_mask = otsu_mask

    segmentation_overlay = create_segmentation_overlay(prep.clahe_rgb, active_mask)

    gt_metrics: Optional[SegmentationMetrics] = None
    if ground_truth_mask_bytes is not None:
        gt_rgb = decode_image_bytes(ground_truth_mask_bytes)
        gt_gray = cv2.cvtColor(gt_rgb, cv2.COLOR_RGB2GRAY)
        gt_resized = cv2.resize(gt_gray, cfg.seg_image_size, interpolation=cv2.INTER_NEAREST)
        gt_metrics = compute_segmentation_metrics(active_mask, (gt_resized > 127).astype(np.uint8) * 255)

    features = extract_abcd_glcm_features(prep.hair_inpainted_rgb, active_mask)

    lesion_crop = crop_padded_lesion(
        prep.clahe_rgb,
        mask=active_mask,
        padding_ratio=cfg.crop_padding_ratio,
    )
    ranked_probs, top_idx, _ = predict_class_probabilities(
        active_bundle.classifier_model,
        lesion_crop,
        device=active_bundle.device,
        image_size=cfg.cls_image_size,
    )
    gradcam_overlay, gradcam_heatmap, _ = generate_gradcam_overlay(
        active_bundle.classifier_model,
        lesion_crop,
        device=active_bundle.device,
        target_class_idx=top_idx,
        image_size=cfg.cls_image_size,
    )

    # Resize Grad-CAM overlay back to 256x256 for consistent stage-grid inspection
    gradcam_256 = cv2.resize(gradcam_overlay, cfg.seg_image_size, interpolation=cv2.INTER_LINEAR)
    mask_rgb = cv2.cvtColor(active_mask, cv2.COLOR_GRAY2RGB)

    stage_rgb = {
        "original": prep.resized_rgb,
        "hair_removed": prep.hair_inpainted_rgb,
        "clahe": prep.clahe_rgb,
        "segmentation_mask": mask_rgb,
        "segmentation_overlay": segmentation_overlay,
        "gradcam": gradcam_256,
        "gradcam_heatmap": cv2.resize(gradcam_heatmap, cfg.seg_image_size, interpolation=cv2.INTER_LINEAR),
    }
    stage_b64 = {k: encode_rgb_to_png_base64(v) for k, v in stage_rgb.items()}

    lesion_area_px = int(np.count_nonzero(active_mask))
    lesion_area_ratio = float(lesion_area_px) / float(active_mask.size)
    bbox = _compute_bounding_box(active_mask)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    return PipelineResult(
        segmentation_mode=segmentation_mode,
        device=str(active_bundle.device),
        inference_ms=round(elapsed_ms, 2),
        unet_weights_loaded=active_bundle.unet_weights_loaded,
        classifier_weights_loaded=active_bundle.classifier_weights_loaded,
        disclaimer=ACADEMIC_DISCLAIMER,
        stage_images_base64=stage_b64,
        stage_images_rgb=stage_rgb,
        lesion_area_px=lesion_area_px,
        lesion_area_ratio=round(lesion_area_ratio, 4),
        hair_artifact_ratio=round(prep.hair_pixel_ratio, 4),
        bounding_box=bbox,
        segmentation_metrics_vs_gt=gt_metrics,
        features=features,
        top_prediction=ranked_probs[0],
        class_probabilities=ranked_probs,
    )
