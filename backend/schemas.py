"""Strict Pydantic v2 schemas for the FastAPI IPCV skin lesion API."""

from __future__ import annotations

from typing import Literal, Optional
from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    device: str
    unet_weights_loaded: bool
    classifier_weights_loaded: bool
    supported_segmentation_modes: list[str]
    disclaimer: str


class BoundingBoxSchema(BaseModel):
    x: int = Field(..., ge=0)
    y: int = Field(..., ge=0)
    width: int = Field(..., ge=1)
    height: int = Field(..., ge=1)


class SegmentationSummarySchema(BaseModel):
    mode: Literal["unet", "otsu"]
    lesion_area_px: int = Field(..., ge=0)
    lesion_area_ratio: float = Field(..., ge=0.0, le=1.0)
    hair_artifact_ratio: float = Field(..., ge=0.0, le=1.0)
    bounding_box: BoundingBoxSchema
    dice: Optional[float] = None
    iou: Optional[float] = None
    precision: Optional[float] = None
    recall: Optional[float] = None


class ABCDFeaturesSchema(BaseModel):
    asymmetry_major_axis: float
    asymmetry_minor_axis: float
    asymmetry_index: float
    area_px: float
    perimeter_px: float
    circularity: float
    compactness_index: float
    solidity: float
    border_irregularity: float
    rgb_mean: list[float] = Field(..., min_length=3, max_length=3)
    rgb_std: list[float] = Field(..., min_length=3, max_length=3)
    hsv_mean: list[float] = Field(..., min_length=3, max_length=3)
    hsv_std: list[float] = Field(..., min_length=3, max_length=3)
    lab_mean: list[float] = Field(..., min_length=3, max_length=3)
    lab_std: list[float] = Field(..., min_length=3, max_length=3)
    color_variegation_index: float
    equivalent_diameter_px: float
    normalized_diameter_ratio: float
    glcm_contrast: float
    glcm_homogeneity: float
    glcm_energy: float
    glcm_correlation: float


class ClassProbabilitySchema(BaseModel):
    code: str
    label: str
    probability: float = Field(..., ge=0.0, le=1.0)


class StageImagesSchema(BaseModel):
    original: str
    hair_removed: str
    clahe: str
    segmentation_mask: str
    segmentation_overlay: str
    gradcam: str
    gradcam_heatmap: str


class AnalyzeResponse(BaseModel):
    disclaimer: str
    segmentation_mode: Literal["unet", "otsu"]
    device: str
    inference_ms: float = Field(..., ge=0.0)
    unet_weights_loaded: bool
    classifier_weights_loaded: bool
    image_dimensions: dict[str, int]
    top_prediction: ClassProbabilitySchema
    class_probabilities: list[ClassProbabilitySchema]
    segmentation: SegmentationSummarySchema
    features: ABCDFeaturesSchema
    stages: StageImagesSchema
