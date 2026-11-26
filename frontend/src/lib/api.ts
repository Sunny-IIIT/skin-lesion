import type {
  AnalyzeResponse,
  HealthResponse,
  PipelineStageInfo,
  SamplePreset,
  SegmentationMode,
} from "@/types/ipcv";

function getApiBaseUrl(): string {
  const configured = process.env.NEXT_PUBLIC_API_URL?.replace(/\/+$/, "");
  if (configured) {
    return configured;
  }
  if (typeof window !== "undefined" && window.location.port === "3000") {
    return "http://localhost:8000";
  }
  return "";
}

export const SAMPLE_PRESETS: readonly SamplePreset[] = [
  {
    id: "nv-001",
    title: "Melanocytic Nevus",
    subtitle: "Symmetric pigmented lesion",
    imageUrl: "/samples/SAMPLE_NV_001.jpg",
    filename: "SAMPLE_NV_001.jpg",
  },
  {
    id: "mel-002",
    title: "Melanoma-Like",
    subtitle: "Irregular border & hair occlusion",
    imageUrl: "/samples/SAMPLE_MEL_002.jpg",
    filename: "SAMPLE_MEL_002.jpg",
  },
  {
    id: "bkl-003",
    title: "Benign Keratosis",
    subtitle: "Moderate border & vignette",
    imageUrl: "/samples/SAMPLE_BKL_003.jpg",
    filename: "SAMPLE_BKL_003.jpg",
  },
  {
    id: "vasc-004",
    title: "Vascular Lesion",
    subtitle: "Erythematous contour",
    imageUrl: "/samples/SAMPLE_VASC_004.jpg",
    filename: "SAMPLE_VASC_004.jpg",
  },
];

export const PIPELINE_STAGES: readonly PipelineStageInfo[] = [
  {
    key: "original",
    title: "Standardized Input",
    shortLabel: "Input",
    algorithmTag: "256×256 RGB",
    explanation:
      "Resized dermoscopic frame in standardized 256×256 spatial coordinates.",
  },
  {
    key: "hair_removed",
    title: "Hair & Artifact Removal",
    shortLabel: "Hair Removal",
    algorithmTag: "Black-Hat + Telea",
    explanation:
      "17×17 elliptical Black-Hat mask isolates dark hair strands, reconstructed via Telea fast-marching inpainting.",
  },
  {
    key: "clahe",
    title: "Illumination Normalization",
    shortLabel: "LAB CLAHE",
    algorithmTag: "L*-Channel CLAHE",
    explanation:
      "Contrast-limited adaptive histogram equalization on CIE LAB lightness (L*) while preserving chrominance (a*, b*).",
  },
  {
    key: "segmentation_mask",
    title: "Binary Lesion Mask",
    shortLabel: "Mask",
    algorithmTag: "U-Net / Otsu",
    explanation:
      "Foreground lesion mask extracted via encoder-decoder U-Net or Otsu thresholding with morphological closing.",
  },
  {
    key: "segmentation_overlay",
    title: "Boundary Overlay",
    shortLabel: "Contour",
    algorithmTag: "ROI Boundary",
    explanation:
      "Segmented lesion contour projected onto the normalized image to verify boundary fit before 224×224 cropping.",
  },
  {
    key: "gradcam",
    title: "Grad-CAM Attribution",
    shortLabel: "Grad-CAM",
    algorithmTag: "EfficientNet-B0",
    explanation:
      "Gradient-weighted class activation map over the final convolutional stage showing regions driving the top prediction.",
  },
];

export async function fetchBackendHealth(): Promise<HealthResponse> {
  const response = await fetch(`${getApiBaseUrl()}/health`, {
    method: "GET",
    cache: "no-store",
  });
  if (!response.ok) {
    throw new Error(`Health check failed (${response.status})`);
  }
  return (await response.json()) as HealthResponse;
}

export async function analyzeLesionImage(
  file: File,
  segmentationMode: SegmentationMode,
): Promise<AnalyzeResponse> {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("segmentation_mode", segmentationMode);

  const response = await fetch(`${getApiBaseUrl()}/api/analyze`, {
    method: "POST",
    body: formData,
  });

  if (!response.ok) {
    let detail = `Analysis request failed (${response.status})`;
    try {
      const errJson = (await response.json()) as { detail?: string };
      if (errJson.detail) {
        detail = errJson.detail;
      }
    } catch {
      // Keep HTTP status fallback
    }
    throw new Error(detail);
  }

  return (await response.json()) as AnalyzeResponse;
}

export async function fetchPresetAsFile(preset: SamplePreset): Promise<File> {
  const response = await fetch(preset.imageUrl);
  if (!response.ok) {
    throw new Error(`Failed to load sample image: ${preset.filename}`);
  }
  const blob = await response.blob();
  return new File([blob], preset.filename, { type: blob.type || "image/jpeg" });
}
