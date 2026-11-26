"""Generate realistic synthetic dermoscopic sample images and masks for demos & smoke tests."""

from __future__ import annotations

from pathlib import Path
import sys

import cv2
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _make_synthetic_dermoscopic_sample(
    seed: int,
    dx: str,
    asymmetry: float,
    color_spread: float,
    hair_count: int,
    size: int = 384,
) -> tuple[np.ndarray, np.ndarray]:
    """Synthesize a dermoscopy-like lesion with uneven illumination, texture, and dark hair."""
    rng = np.random.default_rng(seed)

    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    cy, cx = size / 2.0 + rng.uniform(-14, 14), size / 2.0 + rng.uniform(-14, 14)

    # Healthy skin base tone with smooth illumination gradient (vignette)
    dist_center = np.hypot((xx - size / 2.0) / (size / 2.0), (yy - size / 2.0) / (size / 2.0))
    vignette = np.clip(1.0 - 0.28 * (dist_center ** 2), 0.55, 1.0)
    skin_base = np.array([218.0, 178.0, 156.0], dtype=np.float32)
    skin_noise = rng.normal(0.0, 4.5, size=(size, size, 3)).astype(np.float32)
    img = np.clip(skin_base * vignette[..., None] + skin_noise, 0, 255)

    # Irregular lesion boundary using angular harmonics
    angles = np.arctan2(yy - cy, xx - cx)
    radii = np.hypot(xx - cx, yy - cy)
    base_r = size * rng.uniform(0.20, 0.27)
    r_theta = (
        base_r
        * (
            1.0
            + asymmetry * 0.22 * np.cos(2 * angles + rng.uniform(0, 3))
            + asymmetry * 0.16 * np.sin(3 * angles + rng.uniform(0, 3))
            + 0.08 * np.cos(5 * angles + rng.uniform(0, 3))
        )
    )
    lesion_mask = (radii <= r_theta).astype(np.uint8) * 255
    lesion_soft = cv2.GaussianBlur(lesion_mask.astype(np.float32) / 255.0, (9, 9), 2.5)

    # Multi-tone lesion pigmentation
    if dx == "mel":
        core_color = np.array([62.0, 38.0, 32.0], dtype=np.float32)
        rim_color = np.array([124.0, 74.0, 56.0], dtype=np.float32)
    elif dx == "vasc":
        core_color = np.array([138.0, 38.0, 54.0], dtype=np.float32)
        rim_color = np.array([175.0, 72.0, 82.0], dtype=np.float32)
    else:
        core_color = np.array([108.0, 68.0, 48.0], dtype=np.float32)
        rim_color = np.array([148.0, 102.0, 76.0], dtype=np.float32)

    radial_norm = np.clip(radii / np.maximum(r_theta, 1e-3), 0.0, 1.0)
    pigment_blend = (
        (1.0 - radial_norm[..., None]) * core_color
        + radial_norm[..., None] * rim_color
    )
    # Pigmentation heterogeneity streaks
    streak = np.sin(xx * 0.08 + yy * 0.05) * np.cos(yy * 0.09) * (color_spread * 28.0)
    pigment_blend = np.clip(pigment_blend + streak[..., None], 10, 235)

    img = (1.0 - lesion_soft[..., None]) * img + lesion_soft[..., None] * pigment_blend

    # Draw thin dark hair strands across lesion and surrounding skin
    img_u8 = np.clip(img, 0, 255).astype(np.uint8)
    for _ in range(hair_count):
        x0, y0 = int(rng.integers(0, size)), int(rng.integers(0, size))
        x1, y1 = int(rng.integers(0, size)), int(rng.integers(0, size))
        xm = int(np.clip((x0 + x1) // 2 + rng.integers(-40, 40), 0, size - 1))
        ym = int(np.clip((y0 + y1) // 2 + rng.integers(-40, 40), 0, size - 1))
        pts = np.array([[x0, y0], [xm, ym], [x1, y1]], dtype=np.int32)
        cv2.polylines(
            img_u8,
            [pts],
            isClosed=False,
            color=(int(rng.integers(18, 42)), int(rng.integers(14, 34)), int(rng.integers(12, 30))),
            thickness=int(rng.integers(1, 3)),
            lineType=cv2.LINE_AA,
        )

    return img_u8, lesion_mask


def generate_demo_samples(output_root: Path | None = None) -> pd.DataFrame:
    """Create sample dermoscopy images + masks in `data/samples/` and `frontend/public/samples/`."""
    root = output_root or PROJECT_ROOT
    data_samples = root / "data" / "samples"
    images_dir = data_samples / "images"
    masks_dir = data_samples / "masks"
    frontend_samples = root / "frontend" / "public" / "samples"

    images_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)
    frontend_samples.mkdir(parents=True, exist_ok=True)

    specs = [
        ("SAMPLE_NV_001", "LESION_S01", "nv", 101, 0.25, 0.25, 8),
        ("SAMPLE_MEL_002", "LESION_S02", "mel", 202, 0.95, 0.85, 14),
        ("SAMPLE_BKL_003", "LESION_S03", "bkl", 303, 0.55, 0.50, 10),
        ("SAMPLE_VASC_004", "LESION_S04", "vasc", 404, 0.40, 0.40, 5),
        ("SAMPLE_BCC_005", "LESION_S05", "bcc", 505, 0.70, 0.65, 12),
        ("SAMPLE_NV_006", "LESION_S06", "nv", 606, 0.20, 0.20, 6),
    ]

    rows: list[dict[str, str]] = []
    for image_id, lesion_id, dx, seed, asym, spread, hairs in specs:
        img_rgb, mask = _make_synthetic_dermoscopic_sample(
            seed=seed,
            dx=dx,
            asymmetry=asym,
            color_spread=spread,
            hair_count=hairs,
        )
        img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
        img_path = images_dir / f"{image_id}.jpg"
        mask_path = masks_dir / f"{image_id}_segmentation.png"

        cv2.imwrite(str(img_path), img_bgr)
        cv2.imwrite(str(mask_path), mask)

        # Copy the first 4 presets into frontend/public/samples/ for immediate UI selection
        if image_id in {"SAMPLE_NV_001", "SAMPLE_MEL_002", "SAMPLE_BKL_003", "SAMPLE_VASC_004"}:
            cv2.imwrite(str(frontend_samples / f"{image_id}.jpg"), img_bgr)

        rows.append(
            {
                "image_id": image_id,
                "lesion_id": lesion_id,
                "dx": dx,
                "dx_type": "synthetic_demo",
                "age": "45",
                "sex": "unknown",
                "localization": "back",
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(data_samples / "metadata.csv", index=False)
    return df


if __name__ == "__main__":
    df_out = generate_demo_samples()
    print(f"Generated {len(df_out)} synthetic dermoscopy samples under data/samples/ and frontend/public/samples/.")
