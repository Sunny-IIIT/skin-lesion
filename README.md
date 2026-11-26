# Skin Lesion Detection, Segmentation & Classification — IPCV Course Project

[![Open in GitHub Codespaces](https://github.com/codespaces/badge.svg)](https://codespaces.new/Sunny-IIIT/skin-lesion)

A clean, modular, full-stack Image Processing and Computer Vision (IPCV) academic research project combining **classical morphological image processing**, **deep learning segmentation (`smp.Unet`)**, **ABCD + GLCM feature engineering**, **EfficientNet-B0 classification with Grad-CAM explainability**, a **FastAPI** backend, and a **Next.js + TypeScript + Tailwind CSS** clinical-research workbench.

> **Disclaimer:** *ACADEMIC RESEARCH PROTOTYPE ONLY — NOT FOR MEDICAL DIAGNOSIS.* All predictions, heatmaps, and morphometric measurements are strictly for IPCV coursework, algorithmic benchmarking, and educational demonstration.

---

## Live Demo Options (Directly from GitHub)

> **Why not GitHub Pages (`github.io`)?** GitHub Pages only hosts static HTML/JS/CSS and cannot execute Python, FastAPI, OpenCV, or PyTorch models (`U-Net` + `EfficientNet-B0`). Use one of the zero-setup cloud options below to launch the full app:

1. **GitHub Codespaces (Runs directly from GitHub — no external account needed):**
   Click the **[Open in GitHub Codespaces](https://codespaces.new/Sunny-IIIT/skin-lesion)** badge above. `.devcontainer/devcontainer.json` automatically installs dependencies, builds the frontend, starts the unified server on port `8000`, and opens the live preview tab.
2. **Hugging Face Spaces (Free Permanent Public URL via included `Dockerfile`):**
   - Create a new Space on [huggingface.co/new-space](https://huggingface.co/new-space) with **SDK = Docker** (CPU basic free tier, 16 GB RAM).
   - Connect or push this GitHub repo (`Sunny-IIIT/skin-lesion`) — Hugging Face automatically builds `Dockerfile` on port `7860` and gives you a permanent public URL (`https://huggingface.co/spaces/<your-user>/<space-name>`) you can link right here!
3. **Render (One-click Blueprint via included `render.yaml`):**
   - Connect `Sunny-IIIT/skin-lesion` at [dashboard.render.com](https://dashboard.render.com) as a **Blueprint** or **Web Service (Docker)** to get a public `https://*.onrender.com` demo URL.

---

## Repository Architecture

```text
├── backend/
│   ├── main.py                  # FastAPI app, CORS (localhost:3000), /health, /api/analyze
│   ├── pipeline_service.py      # Model lifecycle, upload validation, error handling
│   └── schemas.py               # Strict Pydantic v2 request/response models
├── data/                        # External datasets (ISIC 2018 / HAM10000) & synthetic samples
│   └── samples/                 # Generated out-of-the-box demo lesions + masks
├── frontend/                    # Next.js App Router + TypeScript + Tailwind CSS workbench
│   ├── public/samples/          # Sample preset thumbnails served to the UI
│   └── src/
│       ├── app/                 # Layout, global styles, main workbench page
│       ├── components/          # Dropzone, ClassificationSummary, StageInspector, ABCD Panel
│       ├── lib/api.ts           # Typed backend client & IPCV stage explanations
│       └── types/ipcv.ts        # Strict TypeScript contracts (no `any`)
├── scripts/
│   ├── generate_samples.py      # Generates realistic synthetic dermoscopy samples + masks
│   ├── train_segmentation.py    # Trains smp.Unet (Dice+BCE) & benchmarks Otsu vs. U-Net
│   ├── train_classical_classifier.py  # Trains RF/SVM on ABCD + GLCM features
│   ├── train_deep_classifier.py # Fine-tunes EfficientNet-B0 + saves Grad-CAM samples
│   └── smoke_test.py            # End-to-end verification of pipeline & FastAPI endpoints
├── src/ipcv/
│   ├── config.py                # Paths, 7-class taxonomy, preprocessing hyperparameters
│   ├── dataset.py               # ISIC 2018 & HAM10000 loaders, lesion-grouped splits, safe augs
│   ├── preprocessing.py         # Black-Hat hair mask + Telea/NS inpainting + LAB CLAHE
│   ├── segmentation.py          # Otsu classical baseline + smp.Unet + Dice/IoU benchmark grids
│   ├── features.py              # ABCD (Asymmetry, Border, Color, Diameter) + GLCM descriptors
│   ├── classifier.py            # RF/SVM baseline + EfficientNet-B0 + FocalLoss + metrics
│   ├── gradcam.py               # Hook-based Grad-CAM & JET colormap overlay
│   └── pipeline.py              # Unified `run_full_ipcv_pipeline(image_bytes, segmentation_mode)`
└── requirements.txt
```

---

## Reference Repositories & Conventions

This project builds on conventions from the following open-source repositories:

- **Segmentation Models PyTorch** (`qubvel/segmentation_models.pytorch`): [https://github.com/qubvel/segmentation_models.pytorch](https://github.com/qubvel/segmentation_models.pytorch) — `smp.Unet` encoder-decoder backbone (`resnet34` / `mobilenet_v2`).
- **U-Net PyTorch** (`milesial/Pytorch-UNet`): [https://github.com/milesial/Pytorch-UNet](https://github.com/milesial/Pytorch-UNet) — Binary segmentation training loop & Dice+BCE loss conventions.
- **nnU-Net** (`MIC-DKFZ/nnUNet`): [https://github.com/MIC-DKFZ/nnUNet](https://github.com/MIC-DKFZ/nnUNet) — Medical segmentation evaluation discipline and grouped data splitting.
- **Adversarial Skin Lesion Segmentation** (`hasibzunair/adversarial-skin-lesion-segmentation`): [https://github.com/hasibzunair/adversarial-skin-lesion-segmentation](https://github.com/hasibzunair/adversarial-skin-lesion-segmentation) — Skin lesion segmentation workflow & qualitative mask comparison conventions.
- **OpenCV Python** (`opencv/opencv-python`): [https://github.com/opencv/opencv-python](https://github.com/opencv/opencv-python) — `cv2.MORPH_BLACKHAT`, `cv2.inpaint` (Telea / Navier-Stokes), CIE LAB `cv2.createCLAHE`, Gaussian + Otsu thresholding, morphological closing, and contour/connected-component extraction.
- **scikit-image** (`scikit-image/scikit-image`): [https://github.com/scikit-image/scikit-image](https://github.com/scikit-image/scikit-image) — `regionprops` morphometry, axis rotation alignment, and `graycomatrix` / `graycoprops` GLCM texture extraction.

---

## External Dataset Setup (ISIC 2018 & HAM10000)

Actual clinical datasets are sourced externally and placed under `data/`:

### Option A: HAM10000 (Kaggle / Harvard Dataverse)
Place files under `data/ham10000/`:
```text
data/ham10000/
├── HAM10000_metadata.csv
├── HAM10000_images_part_1/      # *.jpg
├── HAM10000_images_part_2/      # *.jpg
└── HAM10000_segmentations_lesion_tschandl/   # Optional *_segmentation.png masks
```

### Option B: ISIC 2018 (Task 1 Segmentation + Task 3 Classification)
Place files under `data/isic2018/`:
```text
data/isic2018/
├── ISIC2018_Task1-2_Training_Input/
├── ISIC2018_Task1_Training_GroundTruth/
├── ISIC2018_Task3_Training_Input/
└── ISIC2018_Task3_Training_GroundTruth.csv
```

> **Leakage Prevention:** `src/ipcv/dataset.py` enforces **patient/lesion-grouped splits** via `StratifiedGroupKFold` on `lesion_id` (`verify_no_group_leakage` asserts zero overlap across train/val/test).

---

## Quickstart & Run Commands

### 1. Python Environment & Smoke Test
```powershell
python -m venv .venv --system-site-packages
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Generate synthetic demo samples + run end-to-end verification
python scripts/generate_samples.py
python scripts/smoke_test.py
```

### 2. Optional Training & Benchmarking Scripts
```powershell
# Segmentation: train smp.Unet + compare against Classical Otsu (outputs/segmentation/)
python scripts/train_segmentation.py --dataset ham10000 --epochs 20 --encoder resnet34

# Classical Baseline: Random Forest / SVM on ABCD + GLCM features
python scripts/train_classical_classifier.py --dataset ham10000 --model rf

# Deep Classifier: fine-tune EfficientNet-B0 with Focal Loss + Grad-CAM samples
python scripts/train_deep_classifier.py --dataset ham10000 --loss focal --use-sampler --epochs 20
```
*(Run with `--dataset samples --no-pretrained --epochs 3` for fast local dry-run verification without external downloads.)*

### 3. Single-Server Mode (Recommended — UI + API on `http://localhost:8000`)
Build the static Next.js export once, then start FastAPI, which mounts `frontend/out` at `/`:
```powershell
cd frontend
npm install
npm run build
cd ..
uvicorn backend.main:app --host 0.0.0.0 --port 8000
```
Open `http://localhost:8000` in your browser.
- Health check: `GET http://localhost:8000/health`
- Analysis endpoint: `POST http://localhost:8000/api/analyze` (`file`, `segmentation_mode=unet|otsu`)

### 4. Two-Server Dev Mode (Optional Frontend Hot Reload)
```powershell
# Terminal 1
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2
cd frontend
npm run dev
```
Open `http://localhost:3000` in your browser.

---

## IPCV Viva Demo Checklist

Use this checklist during your course viva to walk through each image-processing concept, trade-off, and failure mode:

- [ ] **1. Hair & Artifact Removal (`src/ipcv/preprocessing.py`):**
  - Explain why **Black-Hat** (`closing(I) - I`) isolates thin dark hairs on lighter backgrounds, and contrast **Telea** (fast marching gradient-weighted) vs. **Navier-Stokes** (fluid vorticity transport) inpainting.
  - *Failure Case:* Very dense matted hair (>35% mask area) or thick dark ruler markings can blur fine pigment networks during inpainting.
- [ ] **2. Illumination Normalization (`LAB CLAHE`):**
  - Explain why CLAHE is applied **only on the `L*` lightness channel** in CIE LAB rather than per-channel RGB histogram equalization (which introduces severe hue shifts and corrupts the `C` color descriptor).
  - *Failure Case:* Extreme specular glare or dark dermoscope vignette corners can still saturate local tiles if `clipLimit` is too high.
- [ ] **3. Classical Otsu vs. Deep U-Net Segmentation (`src/ipcv/segmentation.py`):**
  - Compare **Otsu's bimodal variance threshold + morphological closing + largest connected component** (zero training data, fast, interpretable) vs. **smp.Unet (ResNet34 encoder + Dice+BCE loss)** (learns semantic boundaries across low-contrast lesions).
  - *Failure Cases of Otsu:* Amelanotic/faint lesions with weak grayscale contrast, dark peripheral vignettes, or multi-fragmented lesions where largest-component filtering drops satellite regions.
- [ ] **4. ABCD & GLCM Feature Extraction (`src/ipcv/features.py`):**
  - Walk through principal-axis alignment for **A (Asymmetry)**, $4\pi A / P^2$ circularity for **B (Border)**, multi-space RGB/HSV/LAB dispersion for **C (Color)**, equivalent diameter for **D**, and 4-angle averaged **GLCM** (`contrast`, `homogeneity`, `energy`, `correlation`).
  - Explain why augmentations avoid shear/elastic warps: geometric distortion would invalidate ground-truth asymmetry and border compactness.
- [ ] **5. Class Imbalance, Deep Classifier & Grad-CAM (`src/ipcv/classifier.py`, `src/ipcv/gradcam.py`):**
  - Explain why HAM10000/ISIC 2018 is heavily skewed toward `nv` (~67%) and why **lesion-grouped splits**, **Focal Loss / inverse-frequency class weights**, **macro F1**, and **balanced accuracy** matter more than raw accuracy.
  - Show the **Grad-CAM** heatmap in the UI and verify whether activations focus inside the segmented lesion rather than background skin or ruler artifacts (shortcut learning check).
