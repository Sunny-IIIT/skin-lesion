export type SegmentationMode = "unet" | "otsu";

export interface HealthResponse {
  status: "ok" | "degraded";
  device: string;
  unet_weights_loaded: boolean;
  classifier_weights_loaded: boolean;
  supported_segmentation_modes: SegmentationMode[];
  disclaimer: string;
}

export interface BoundingBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface SegmentationSummary {
  mode: SegmentationMode;
  lesion_area_px: number;
  lesion_area_ratio: number;
  hair_artifact_ratio: number;
  bounding_box: BoundingBox;
  dice: number | null;
  iou: number | null;
  precision: number | null;
  recall: number | null;
}

export interface ABCDFeatures {
  asymmetry_major_axis: number;
  asymmetry_minor_axis: number;
  asymmetry_index: number;
  area_px: number;
  perimeter_px: number;
  circularity: number;
  compactness_index: number;
  solidity: number;
  border_irregularity: number;
  rgb_mean: [number, number, number];
  rgb_std: [number, number, number];
  hsv_mean: [number, number, number];
  hsv_std: [number, number, number];
  lab_mean: [number, number, number];
  lab_std: [number, number, number];
  color_variegation_index: number;
  equivalent_diameter_px: number;
  normalized_diameter_ratio: number;
  glcm_contrast: number;
  glcm_homogeneity: number;
  glcm_energy: number;
  glcm_correlation: number;
}

export interface ClassProbability {
  code: string;
  label: string;
  probability: number;
}

export interface StageImages {
  original: string;
  hair_removed: string;
  clahe: string;
  segmentation_mask: string;
  segmentation_overlay: string;
  gradcam: string;
  gradcam_heatmap: string;
}

export interface AnalyzeResponse {
  disclaimer: string;
  segmentation_mode: SegmentationMode;
  device: string;
  inference_ms: number;
  unet_weights_loaded: boolean;
  classifier_weights_loaded: boolean;
  image_dimensions: {
    width: number;
    height: number;
  };
  top_prediction: ClassProbability;
  class_probabilities: ClassProbability[];
  segmentation: SegmentationSummary;
  features: ABCDFeatures;
  stages: StageImages;
}

export interface SamplePreset {
  id: string;
  title: string;
  subtitle: string;
  imageUrl: string;
  filename: string;
}

export type PipelineStageKey =
  | "original"
  | "hair_removed"
  | "clahe"
  | "segmentation_mask"
  | "segmentation_overlay"
  | "gradcam";

export interface PipelineStageInfo {
  key: PipelineStageKey;
  title: string;
  shortLabel: string;
  algorithmTag: string;
  explanation: string;
}
