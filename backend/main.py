"""FastAPI entrypoint exposing /health and /api/analyze for the IPCV Skin Lesion Workbench."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from backend.pipeline_service import PipelineService
from backend.schemas import AnalyzeResponse, HealthResponse
from src.ipcv.config import ACADEMIC_DISCLAIMER

service = PipelineService()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    service.startup()
    yield


app = FastAPI(
    title="Skin Lesion IPCV Research API",
    description=(
        "Image Processing & Computer Vision (IPCV) academic API for dermoscopic "
        "hair removal, LAB CLAHE normalization, Otsu/U-Net segmentation, ABCD+GLCM "
        f"descriptors, EfficientNet-B0 classification, and Grad-CAM.\n\n{ACADEMIC_DISCLAIMER}"
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", response_model=HealthResponse, tags=["system"])
async def get_health() -> HealthResponse:
    """Return service readiness, compute device, checkpoint status, and research disclaimer."""
    return service.health()


@app.post("/api/analyze", response_model=AnalyzeResponse, tags=["inference"])
async def analyze_lesion_image(
    file: UploadFile = File(..., description="Dermoscopic skin lesion image (JPEG/PNG/WEBP/BMP)"),
    segmentation_mode: Literal["unet", "otsu"] = Form(
        default="unet",
        description="Segmentation backend: 'unet' (deep smp.Unet) or 'otsu' (classical morphology)",
    ),
) -> AnalyzeResponse:
    """Run the full IPCV preprocessing, segmentation, ABCD+GLCM, classification, and Grad-CAM pipeline."""
    raw_bytes, width, height = await service.validate_upload(file)
    return service.analyze_bytes(
        image_bytes=raw_bytes,
        width=width,
        height=height,
        segmentation_mode=segmentation_mode,
    )


_FRONTEND_EXPORT_DIR = Path(__file__).resolve().parents[1] / "frontend" / "out"
if _FRONTEND_EXPORT_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(_FRONTEND_EXPORT_DIR), html=True), name="frontend")
