"""Grad-CAM explainability overlays for CNN skin lesion classifiers."""

from __future__ import annotations

from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.ipcv.classifier import preprocess_crop_for_classifier


class GradCAM:
    """Gradient-weighted Class Activation Mapping for PyTorch CNN backbones."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self._activations: Optional[torch.Tensor] = None
        self._gradients: Optional[torch.Tensor] = None
        self._handles: list[torch.utils.hooks.RemovableHandle] = []
        self._register_hooks()

    def _register_hooks(self) -> None:
        def forward_hook(_module: nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
            self._activations = output.detach()

        def backward_hook(
            _module: nn.Module,
            _grad_input: tuple[Optional[torch.Tensor], ...],
            grad_output: tuple[Optional[torch.Tensor], ...],
        ) -> None:
            if grad_output[0] is not None:
                self._gradients = grad_output[0].detach()

        self._handles.append(self.target_layer.register_forward_hook(forward_hook))
        self._handles.append(self.target_layer.register_full_backward_hook(backward_hook))

    def remove_hooks(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class_idx: Optional[int] = None,
    ) -> tuple[np.ndarray, int]:
        """Compute normalized [0, 1] Grad-CAM heatmap and target class index."""
        self.model.zero_grad(set_to_none=True)
        logits = self.model(input_tensor)
        if target_class_idx is None:
            target_class_idx = int(torch.argmax(logits, dim=-1).item())

        score = logits[:, target_class_idx].sum()
        score.backward()

        if self._activations is None or self._gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations or gradients.")

        # Global-average pool gradients over spatial dimensions (H, W)
        weights = torch.mean(self._gradients, dim=(2, 3), keepdim=True)
        raw_cam = torch.sum(weights * self._activations, dim=1, keepdim=True)
        cam = F.relu(raw_cam)

        # Fallback if untrained/random head yields strictly negative weighted maps
        if float(cam.max().item() - cam.min().item()) <= 1e-8:
            cam = torch.abs(raw_cam)
        if float(cam.max().item() - cam.min().item()) <= 1e-8:
            cam = torch.mean(torch.abs(self._activations), dim=1, keepdim=True)

        cam_resized = F.interpolate(
            cam,
            size=input_tensor.shape[2:],
            mode="bilinear",
            align_corners=False,
        )[0, 0]

        cam_np = cam_resized.detach().cpu().numpy()
        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np, dtype=np.float32)

        return cam_np.astype(np.float32), target_class_idx


def resolve_efficientnet_target_layer(model: nn.Module) -> nn.Module:
    """Return the final convolutional stage of EfficientNet-B0 (or last Conv2d fallback)."""
    features = getattr(model, "features", None)
    if isinstance(features, nn.Sequential) and len(features) > 0:
        return features[-1]

    last_conv: Optional[nn.Module] = None
    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            last_conv = module
    if last_conv is None:
        raise ValueError("Could not locate a Conv2d target layer for Grad-CAM.")
    return last_conv


def generate_gradcam_overlay(
    model: nn.Module,
    crop_rgb: np.ndarray,
    device: torch.device,
    target_class_idx: Optional[int] = None,
    image_size: tuple[int, int] = (224, 224),
    alpha: float = 0.42,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Generate Grad-CAM heatmap RGB and blended overlay on the padded lesion crop.

    Returns:
        (blended_overlay_rgb, raw_heatmap_rgb, resolved_class_idx)
    """
    input_tensor, resized_crop = preprocess_crop_for_classifier(crop_rgb, image_size=image_size)
    input_tensor = input_tensor.to(device).requires_grad_(True)

    target_layer = resolve_efficientnet_target_layer(model)
    gradcam = GradCAM(model, target_layer)
    try:
        heatmap_norm, resolved_idx = gradcam.generate(input_tensor, target_class_idx=target_class_idx)
    finally:
        gradcam.remove_hooks()

    heatmap_u8 = np.uint8(np.clip(heatmap_norm * 255.0, 0, 255))
    heatmap_bgr = cv2.applyColorMap(heatmap_u8, cv2.COLORMAP_JET)
    heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

    blended = cv2.addWeighted(resized_crop, 1.0 - alpha, heatmap_rgb, alpha, 0.0)
    return blended, heatmap_rgb, resolved_idx
