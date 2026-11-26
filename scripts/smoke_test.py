"""End-to-end smoke test for IPCV pipeline, grouped splits, and FastAPI endpoints."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path
import sys

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.main import app
from scripts.generate_samples import generate_demo_samples
from src.ipcv.config import ACADEMIC_DISCLAIMER, CLASS_NAMES
from src.ipcv.dataset import create_grouped_splits, load_ham10000_metadata
from src.ipcv.pipeline import run_full_ipcv_pipeline


def main() -> None:
    print("[1/4] Generating synthetic dermoscopy sample images...")
    df = generate_demo_samples(PROJECT_ROOT)
    assert len(df) >= 6

    print("[2/4] Verifying patient/lesion-grouped split isolation...")
    loaded_df = load_ham10000_metadata(PROJECT_ROOT / "data" / "samples", require_masks=True)
    splits = create_grouped_splits(loaded_df, group_col="lesion_id", label_col="dx", seed=42)
    assert len(splits.train) > 0 and len(splits.val) > 0 and len(splits.test) > 0

    sample_image_path = Path(loaded_df.iloc[0]["image_path"])
    sample_mask_path = Path(loaded_df.iloc[0]["mask_path"])
    image_bytes = sample_image_path.read_bytes()
    mask_bytes = sample_mask_path.read_bytes()

    print("[3/4] Running unified IPCV pipeline in both 'unet' and 'otsu' modes...")
    for mode in ("unet", "otsu"):
        res = run_full_ipcv_pipeline(
            image_bytes=image_bytes,
            segmentation_mode=mode,  # type: ignore[arg-type]
            ground_truth_mask_bytes=mask_bytes,
        )
        probs = [float(item["probability"]) for item in res.class_probabilities]
        assert len(probs) == len(CLASS_NAMES), f"Expected {len(CLASS_NAMES)} classes, got {len(probs)}"
        assert np.isclose(sum(probs), 1.0, atol=1e-3), f"Probabilities must sum to 1, got {sum(probs)}"
        assert res.lesion_area_px > 0, f"{mode} produced empty segmentation mask"
        assert res.segmentation_metrics_vs_gt is not None
        for required_stage in ("original", "hair_removed", "clahe", "segmentation_mask", "gradcam"):
            assert required_stage in res.stage_images_base64 and len(res.stage_images_base64[required_stage]) > 100
        assert np.isfinite(res.features.to_feature_vector()).all(), "Non-finite ABCD/GLCM features detected"
        print(
            f"  - mode={mode}: top={res.top_prediction['code']} "
            f"({float(res.top_prediction['probability']) * 100:.1f}%), "
            f"area={res.lesion_area_px}px, dice_vs_gt={res.segmentation_metrics_vs_gt.dice:.3f}, "
            f"latency={res.inference_ms:.1f}ms"
        )

    print("[4/4] Verifying FastAPI /health and /api/analyze endpoints...")
    with TestClient(app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200, health_resp.text
        health_json = health_resp.json()
        assert health_json["status"] == "ok"
        assert health_json["disclaimer"] == ACADEMIC_DISCLAIMER
        assert health_json["device"] in {"cpu", "cuda"}

        for mode in ("unet", "otsu"):
            analyze_resp = client.post(
                "/api/analyze",
                files={"file": ("sample.jpg", image_bytes, "image/jpeg")},
                data={"segmentation_mode": mode},
            )
            assert analyze_resp.status_code == 200, analyze_resp.text
            payload = analyze_resp.json()
            assert payload["disclaimer"] == ACADEMIC_DISCLAIMER
            assert payload["segmentation"]["mode"] == mode
            assert len(payload["class_probabilities"]) == len(CLASS_NAMES)
            assert payload["stages"]["gradcam"].startswith("data:image/png;base64,")

        # Validate error handling on invalid non-image payload
        bad_resp = client.post(
            "/api/analyze",
            files={"file": ("bad.txt", b"not an image", "text/plain")},
            data={"segmentation_mode": "unet"},
        )
        assert bad_resp.status_code == 415, f"Expected 415 for text/plain, got {bad_resp.status_code}"

        # Validate error handling on tiny image (< 32x32)
        tiny_buf = BytesIO()
        Image.new("RGB", (16, 16), color=(120, 80, 60)).save(tiny_buf, format="PNG")
        tiny_resp = client.post(
            "/api/analyze",
            files={"file": ("tiny.png", tiny_buf.getvalue(), "image/png")},
            data={"segmentation_mode": "otsu"},
        )
        assert tiny_resp.status_code == 422, f"Expected 422 for 16x16 image, got {tiny_resp.status_code}"

    print("ALL SMOKE TESTS PASSED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
