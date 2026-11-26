"""Classical ABCD dermoscopic descriptors and GLCM texture features."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math

import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops
from skimage.measure import label, regionprops
from skimage.transform import rotate


@dataclass(frozen=True)
class ABCDTextureFeatures:
    """Structured ABCD + GLCM feature vector for a segmented skin lesion."""

    # A: Asymmetry
    asymmetry_major_axis: float
    asymmetry_minor_axis: float
    asymmetry_index: float

    # B: Border irregularity
    area_px: float
    perimeter_px: float
    circularity: float
    compactness_index: float
    solidity: float
    border_irregularity: float

    # C: Color variation inside lesion across RGB, HSV, LAB
    rgb_mean: tuple[float, float, float]
    rgb_std: tuple[float, float, float]
    hsv_mean: tuple[float, float, float]
    hsv_std: tuple[float, float, float]
    lab_mean: tuple[float, float, float]
    lab_std: tuple[float, float, float]
    color_variegation_index: float

    # D: Diameter & GLCM texture
    equivalent_diameter_px: float
    normalized_diameter_ratio: float
    glcm_contrast: float
    glcm_homogeneity: float
    glcm_energy: float
    glcm_correlation: float

    def to_feature_vector(self) -> np.ndarray:
        """Flatten all scalar and channel descriptors into a fixed-order float32 vector."""
        values: list[float] = [
            self.asymmetry_major_axis,
            self.asymmetry_minor_axis,
            self.asymmetry_index,
            self.area_px,
            self.perimeter_px,
            self.circularity,
            self.compactness_index,
            self.solidity,
            self.border_irregularity,
            *self.rgb_mean,
            *self.rgb_std,
            *self.hsv_mean,
            *self.hsv_std,
            *self.lab_mean,
            *self.lab_std,
            self.color_variegation_index,
            self.equivalent_diameter_px,
            self.normalized_diameter_ratio,
            self.glcm_contrast,
            self.glcm_homogeneity,
            self.glcm_energy,
            self.glcm_correlation,
        ]
        return np.asarray(values, dtype=np.float32)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


FEATURE_NAMES: tuple[str, ...] = (
    "asymmetry_major_axis",
    "asymmetry_minor_axis",
    "asymmetry_index",
    "area_px",
    "perimeter_px",
    "circularity",
    "compactness_index",
    "solidity",
    "border_irregularity",
    "r_mean",
    "g_mean",
    "b_mean",
    "r_std",
    "g_std",
    "b_std",
    "h_mean",
    "s_mean",
    "v_mean",
    "h_std",
    "s_std",
    "v_std",
    "l_mean",
    "a_mean",
    "b_lab_mean",
    "l_std",
    "a_lab_std",
    "b_lab_std",
    "color_variegation_index",
    "equivalent_diameter_px",
    "normalized_diameter_ratio",
    "glcm_contrast",
    "glcm_homogeneity",
    "glcm_energy",
    "glcm_correlation",
)


def _compute_axis_asymmetry(binary_mask: np.ndarray, orientation_rad: float) -> tuple[float, float, float]:
    """Align lesion to principal axes and compute flip overlap error along major/minor axes."""
    ys, xs = np.where(binary_mask > 0)
    if ys.size < 4:
        return 0.0, 0.0, 0.0

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = (binary_mask[y0:y1, x0:x1] > 0).astype(np.float32)

    # Pad into square canvas so rotation never clips lesion corners
    side = int(math.ceil(math.hypot(crop.shape[0], crop.shape[1]))) + 8
    canvas = np.zeros((side, side), dtype=np.float32)
    cy, cx = side // 2, side // 2
    ch, cw = crop.shape
    canvas[cy - ch // 2 : cy - ch // 2 + ch, cx - cw // 2 : cx - cw // 2 + cw] = crop

    angle_deg = -math.degrees(orientation_rad)
    aligned = rotate(canvas, angle=angle_deg, order=0, preserve_range=True) > 0.5
    area = float(np.sum(aligned))
    if area <= 0.0:
        return 0.0, 0.0, 0.0

    # Re-center bounding box of aligned mask before flipping across axes
    ays, axs = np.where(aligned)
    aligned_tight = aligned[int(ays.min()) : int(ays.max()) + 1, int(axs.min()) : int(axs.max()) + 1]
    area_tight = float(np.sum(aligned_tight))

    flip_major = np.fliplr(aligned_tight)
    flip_minor = np.flipud(aligned_tight)

    asym_major = float(np.sum(np.logical_xor(aligned_tight, flip_major))) / area_tight
    asym_minor = float(np.sum(np.logical_xor(aligned_tight, flip_minor))) / area_tight
    asym_mean = 0.5 * (asym_major + asym_minor)
    return asym_major, asym_minor, asym_mean


def extract_abcd_glcm_features(
    image_rgb: np.ndarray,
    lesion_mask: np.ndarray,
) -> ABCDTextureFeatures:
    """Extract ABCD dermoscopic descriptors and GLCM texture features inside the lesion."""
    if image_rgb.dtype != np.uint8:
        image_rgb = np.clip(image_rgb, 0, 255).astype(np.uint8)

    binary = (lesion_mask > 0).astype(np.uint8)
    h, w = binary.shape[:2]

    # Fallback to central circular ROI if segmentation mask is completely empty
    if int(np.count_nonzero(binary)) < 16:
        cy, cx = h // 2, w // 2
        radius = max(8, min(h, w) // 4)
        cv2.circle(binary, (cx, cy), radius, 1, -1)

    labeled = label(binary)
    props = regionprops(labeled)
    prop = max(props, key=lambda p: p.area)
    clean_binary = (labeled == prop.label).astype(np.uint8)

    # A: Asymmetry
    asym_major, asym_minor, asym_index = _compute_axis_asymmetry(
        clean_binary, float(prop.orientation)
    )

    # B: Border Irregularity
    area_px = float(prop.area)
    perimeter_px = float(max(prop.perimeter, 1e-5))
    circularity = float(min(1.0, (4.0 * math.pi * area_px) / (perimeter_px ** 2)))
    compactness_index = float((perimeter_px ** 2) / (4.0 * math.pi * max(area_px, 1e-5)))
    solidity = float(prop.solidity)
    border_irregularity = float(max(0.0, 1.0 - circularity))

    # C: Color variation across RGB, HSV, LAB inside lesion mask
    mask_bool = clean_binary > 0
    hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)

    def _channel_stats(arr: np.ndarray) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        pixels = arr[mask_bool].astype(np.float64)
        means = tuple(round(float(x), 4) for x in np.mean(pixels, axis=0))
        stds = tuple(round(float(x), 4) for x in np.std(pixels, axis=0))
        return means, stds  # type: ignore[return-value]

    rgb_mean, rgb_std = _channel_stats(image_rgb)
    hsv_mean, hsv_std = _channel_stats(hsv)
    lab_mean, lab_std = _channel_stats(lab)

    # Normalized multi-space color spread (higher indicates multi-color lesion variegation)
    color_variegation_index = float(
        (np.mean(rgb_std) / 128.0 + np.mean(lab_std) / 64.0) * 0.5
    )

    # D: Diameter & GLCM texture
    equivalent_diameter_px = float(prop.equivalent_diameter_area)
    img_diagonal = math.hypot(h, w)
    normalized_diameter_ratio = float(equivalent_diameter_px / max(img_diagonal, 1.0))

    gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
    ys, xs = np.where(mask_bool)
    gray_crop = gray[int(ys.min()) : int(ys.max()) + 1, int(xs.min()) : int(xs.max()) + 1]
    # Quantize to 32 gray levels for stable, fast GLCM computation
    quantized = (gray_crop // 8).astype(np.uint8)
    glcm = graycomatrix(
        quantized,
        distances=[1, 2],
        angles=[0.0, math.pi / 4.0, math.pi / 2.0, 3.0 * math.pi / 4.0],
        levels=32,
        symmetric=True,
        normed=True,
    )
    glcm_contrast = float(np.mean(graycoprops(glcm, "contrast")))
    glcm_homogeneity = float(np.mean(graycoprops(glcm, "homogeneity")))
    glcm_energy = float(np.mean(graycoprops(glcm, "energy")))
    glcm_correlation = float(np.mean(graycoprops(glcm, "correlation")))

    return ABCDTextureFeatures(
        asymmetry_major_axis=round(asym_major, 4),
        asymmetry_minor_axis=round(asym_minor, 4),
        asymmetry_index=round(asym_index, 4),
        area_px=round(area_px, 2),
        perimeter_px=round(perimeter_px, 2),
        circularity=round(circularity, 4),
        compactness_index=round(compactness_index, 4),
        solidity=round(solidity, 4),
        border_irregularity=round(border_irregularity, 4),
        rgb_mean=rgb_mean,
        rgb_std=rgb_std,
        hsv_mean=hsv_mean,
        hsv_std=hsv_std,
        lab_mean=lab_mean,
        lab_std=lab_std,
        color_variegation_index=round(color_variegation_index, 4),
        equivalent_diameter_px=round(equivalent_diameter_px, 2),
        normalized_diameter_ratio=round(normalized_diameter_ratio, 4),
        glcm_contrast=round(glcm_contrast, 4),
        glcm_homogeneity=round(glcm_homogeneity, 4),
        glcm_energy=round(glcm_energy, 4),
        glcm_correlation=round(glcm_correlation, 4),
    )
