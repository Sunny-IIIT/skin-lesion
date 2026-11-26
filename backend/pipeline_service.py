"""Service layer handling model lifecycle, upload validation, and pipeline execution."""

from __future__ import annotations

from io import BytesIO
from typing import Literal, Optional

from fastapi import HTTPException, UploadFile, status
from PIL import Image, UnidentifiedImageError

from backend.schemas import (
    ABCDFeaturesSchema,
    AnalyzeResponse,
    BoundingBoxSchema,
    ClassProbabilitySchema,
    HealthResponse,
    SegmentationSummarySchema,
    StageImagesSchema,
)
from src.ipcv.config import ACADEMIC_DISCLAIMER, IPCVConfig
from src.ipcv.pipeline import IPCVModelBundle, load_model_bundle, run_full_ipcv_pipeline

MAX_UPLOAD_BYTES = 15 * 1024 * 1024  # 15 MB
MIN_IMAGE_DIM = 32
MAX_IMAGE_DIM = 4096
ALLOWED_FORMATS = {"JPEG", "PNG", "WEBP", "BMP", "TIFF"}
ALLOWED_CONTENT_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/webp",
    "image/bmp",
    "image/tiff",
    "application/octet-stream",
}


class PipelineService:
    """Manages singleton model weights and safe synchronous/async image analysis."""

    def __init__(self, config: Optional[IPCVConfig] = None) -> None:
        self.config = config or IPCVConfig()
        self.bundle: Optional[IPCVModelBundle] = None

    def startup(self) -> None:
        """Load segmentation and classification models into memory."""
        if self.bundle is None:
            self.bundle = load_model_bundle(config=self.config)

    def ensure_loaded(self) -> IPCVModelBundle:
        if self.bundle is None:
            self.startup()
        assert self.bundle is not None
        return self.bundle

    def health(self) -> HealthResponse:
        bundle = self.ensure_loaded()
        return HealthResponse(
            status="ok",
            device=str(bundle.device),
            unet_weights_loaded=bundle.unet_weights_loaded,
            classifier_weights_loaded=bundle.classifier_weights_loaded,
            supported_segmentation_modes=["unet", "otsu"],
            disclaimer=ACADEMIC_DISCLAIMER,
        )

    @staticmethod
    async def validate_upload(file: UploadFile) -> tuple[bytes, int, int]:
        """Validate uploaded image MIME type, byte size, format, and spatial dimensions."""
        if file.content_type and file.content_type.lower() not in ALLOWED_CONTENT_TYPES:
            raise HTTPException(
                status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                detail=(
                    f"Unsupported media type '{file.content_type}'. "
                    "Please upload a JPEG, PNG, WEBP, or BMP dermoscopic image."
                ),
            )

        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded image file is empty.",
            )
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                detail=f"File exceeds maximum allowed size of {MAX_UPLOAD_BYTES // (1024 * 1024)} MB.",
            )

        try:
            with Image.open(BytesIO(raw_bytes)) as img:
                fmt = (img.format or "").upper()
                if fmt not in ALLOWED_FORMATS:
                    raise HTTPException(
                        status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
                        detail=f"Unsupported image format '{fmt or 'unknown'}'. Allowed: JPEG, PNG, WEBP, BMP.",
                    )
                width, height = img.size
                img.verify()
        except HTTPException:
            raise
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail=f"Invalid or corrupted image file: {exc}",
            ) from exc

        if width < MIN_IMAGE_DIM or height < MIN_IMAGE_DIM:
            raise HTTPException(
                status_code=422,
                detail=f"Image dimensions ({width}x{height}) are below minimum {MIN_IMAGE_DIM}x{MIN_IMAGE_DIM}.",
            )
        if width > MAX_IMAGE_DIM or height > MAX_IMAGE_DIM:
            raise HTTPException(
                status_code=422,
                detail=f"Image dimensions ({width}x{height}) exceed maximum {MAX_IMAGE_DIM}x{MAX_IMAGE_DIM}.",
            )
        return raw_bytes, width, height

    def analyze_bytes(
        self,
        image_bytes: bytes,
        width: int,
        height: int,
        segmentation_mode: Literal["unet", "otsu"] = "unet",
    ) -> AnalyzeResponse:
        bundle = self.ensure_loaded()
        try:
            result = run_full_ipcv_pipeline(
                image_bytes=image_bytes,
                segmentation_mode=segmentation_mode,
                bundle=bundle,
            )
        except ValueError as exc:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"IPCV inference failed: {exc}",
            ) from exc

        feat = result.features
        gt_m = result.segmentation_metrics_vs_gt

        return AnalyzeResponse(
            disclaimer=result.disclaimer,
            segmentation_mode=result.segmentation_mode,
            device=result.device,
            inference_ms=result.inference_ms,
            unet_weights_loaded=result.unet_weights_loaded,
            classifier_weights_loaded=result.classifier_weights_loaded,
            image_dimensions={"width": width, "height": height},
            top_prediction=ClassProbabilitySchema(
                code=str(result.top_prediction["code"]),
                label=str(result.top_prediction["label"]),
                probability=float(result.top_prediction["probability"]),
            ),
            class_probabilities=[
                ClassProbabilitySchema(
                    code=str(item["code"]),
                    label=str(item["label"]),
                    probability=float(item["probability"]),
                )
                for item in result.class_probabilities
            ],
            segmentation=SegmentationSummarySchema(
                mode=result.segmentation_mode,
                lesion_area_px=result.lesion_area_px,
                lesion_area_ratio=result.lesion_area_ratio,
                hair_artifact_ratio=result.hair_artifact_ratio,
                bounding_box=BoundingBoxSchema(**result.bounding_box),
                dice=gt_m.dice if gt_m else None,
                iou=gt_m.iou if gt_m else None,
                precision=gt_m.precision if gt_m else None,
                recall=gt_m.recall if gt_m else None,
            ),
            features=ABCDFeaturesSchema(
                asymmetry_major_axis=feat.asymmetry_major_axis,
                asymmetry_minor_axis=feat.asymmetry_minor_axis,
                asymmetry_index=feat.asymmetry_index,
                area_px=feat.area_px,
                perimeter_px=feat.perimeter_px,
                circularity=feat.circularity,
                compactness_index=feat.compactness_index,
                solidity=feat.solidity,
                border_irregularity=feat.border_irregularity,
                rgb_mean=list(feat.rgb_mean),
                rgb_std=list(feat.rgb_std),
                hsv_mean=list(feat.hsv_mean),
                hsv_std=list(feat.hsv_std),
                lab_mean=list(feat.lab_mean),
                lab_std=list(feat.lab_std),
                color_variegation_index=feat.color_variegation_index,
                equivalent_diameter_px=feat.equivalent_diameter_px,
                normalized_diameter_ratio=feat.normalized_diameter_ratio,
                glcm_contrast=feat.glcm_contrast,
                glcm_homogeneity=feat.glcm_homogeneity,
                glcm_energy=feat.glcm_energy,
                glcm_correlation=feat.glcm_correlation,
            ),
            stages=StageImagesSchema(
                original=f"data:image/png;base64,{result.stage_images_base64['original']}",
                hair_removed=f"data:image/png;base64,{result.stage_images_base64['hair_removed']}",
                clahe=f"data:image/png;base64,{result.stage_images_base64['clahe']}",
                segmentation_mask=f"data:image/png;base64,{result.stage_images_base64['segmentation_mask']}",
                segmentation_overlay=f"data:image/png;base64,{result.stage_images_base64['segmentation_overlay']}",
                gradcam=f"data:image/png;base64,{result.stage_images_base64['gradcam']}",
                gradcam_heatmap=f"data:image/png;base64,{result.stage_images_base64['gradcam_heatmap']}",
            ),
        )
