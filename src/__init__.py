"""IPCV Skin Lesion Detection, Segmentation, and Classification package."""

from src.ipcv.config import (
    ACADEMIC_DISCLAIMER,
    CLASS_NAMES,
    FULL_CLASS_LABELS,
    IPCVConfig,
)
from src.ipcv.pipeline import PipelineResult, run_full_ipcv_pipeline

__all__ = [
    "ACADEMIC_DISCLAIMER",
    "CLASS_NAMES",
    "FULL_CLASS_LABELS",
    "IPCVConfig",
    "PipelineResult",
    "run_full_ipcv_pipeline",
]
