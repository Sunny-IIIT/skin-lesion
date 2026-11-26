"use client";

import { useRef, useState } from "react";
import type { ChangeEvent, DragEvent } from "react";
import { ArrowRight, ImagePlus, Loader2, Upload, X } from "lucide-react";
import type { SamplePreset, SegmentationMode } from "@/types/ipcv";
import { SAMPLE_PRESETS } from "@/lib/api";

interface UploadDropzoneProps {
  selectedFile: File | null;
  previewUrl: string | null;
  segmentationMode: SegmentationMode;
  isLoading: boolean;
  onFileSelected: (file: File) => void;
  onClearFile: () => void;
  onPresetSelected: (preset: SamplePreset) => void;
  onModeChange: (mode: SegmentationMode) => void;
  onAnalyze: () => void;
}

export function UploadDropzone({
  selectedFile,
  previewUrl,
  segmentationMode,
  isLoading,
  onFileSelected,
  onClearFile,
  onPresetSelected,
  onModeChange,
  onAnalyze,
}: UploadDropzoneProps) {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [isDragging, setIsDragging] = useState<boolean>(false);

  const handleFileChange = (event: ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (file) {
      onFileSelected(file);
    }
    event.target.value = "";
  };

  const handleDrop = (event: DragEvent<HTMLDivElement>) => {
    event.preventDefault();
    setIsDragging(false);
    const file = event.dataTransfer.files?.[0];
    if (file) {
      onFileSelected(file);
    }
  };

  return (
    <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-2xs">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">
            Lesion Image &amp; Segmentation Backend
          </h2>
          <p className="text-xs text-slate-500">
            Select a dermoscopic scan or upload JPEG, PNG, WEBP, or BMP (max 15 MB).
          </p>
        </div>

        <div
          className="inline-flex rounded-lg border border-slate-200 bg-slate-100 p-0.5"
          role="group"
          aria-label="Segmentation method"
        >
          <button
            type="button"
            onClick={() => onModeChange("unet")}
            disabled={isLoading}
            className={`rounded-md px-3 py-1.5 text-xs font-medium transition ${
              segmentationMode === "unet"
                ? "bg-white text-slate-900 shadow-2xs"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            U-Net
          </button>
          <button
            type="button"
            onClick={() => onModeChange("otsu")}
            disabled={isLoading}
            className={`rounded-md px-3 py-1.5 text-xs font-medium transition ${
              segmentationMode === "otsu"
                ? "bg-white text-slate-900 shadow-2xs"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            Otsu Thresholding
          </button>
        </div>
      </div>

      {/* Dropzone */}
      <div
        onDragOver={(e) => {
          e.preventDefault();
          setIsDragging(true);
        }}
        onDragLeave={() => setIsDragging(false)}
        onDrop={handleDrop}
        onClick={() => inputRef.current?.click()}
        className={`flex cursor-pointer flex-col items-center justify-center rounded-lg border border-dashed p-4 text-center transition ${
          isDragging
            ? "border-slate-900 bg-slate-100/70"
            : "border-slate-300 bg-slate-50/60 hover:border-slate-400 hover:bg-slate-50"
        }`}
      >
        <input
          ref={inputRef}
          type="file"
          accept="image/jpeg,image/png,image/webp,image/bmp"
          onChange={handleFileChange}
          className="hidden"
        />

        {previewUrl && selectedFile ? (
          <div className="flex w-full flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-3.5">
              <img
                src={previewUrl}
                alt="Selected dermoscopic preview"
                className="h-16 w-16 rounded-md border border-slate-200 object-cover"
              />
              <div className="text-left">
                <p className="text-sm font-medium text-slate-900">{selectedFile.name}</p>
                <p className="tabular-nums text-xs text-slate-500">
                  {(selectedFile.size / 1024).toFixed(1)} KB • Click or drop to replace
                </p>
              </div>
            </div>
            <div className="flex items-center gap-2">
              <span className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-white px-2.5 py-1.5 text-xs font-medium text-slate-700 hover:bg-slate-50">
                <Upload className="h-3.5 w-3.5" />
                Replace
              </span>
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  onClearFile();
                }}
                aria-label="Clear selected image"
                className="inline-flex items-center justify-center rounded-md border border-slate-200 bg-white p-1.5 text-slate-500 hover:bg-slate-50 hover:text-slate-800"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        ) : (
          <div className="py-3">
            <div className="mx-auto mb-2 flex h-9 w-9 items-center justify-center rounded-lg border border-slate-200 bg-white text-slate-600">
              <ImagePlus className="h-4 w-4" />
            </div>
            <p className="text-sm font-medium text-slate-800">
              Drop a dermoscopic image here, or browse local files
            </p>
            <p className="mt-0.5 text-xs text-slate-500">
              Normalized to 256×256 for segmentation and 224×224 cropped ROI for classification
            </p>
          </div>
        )}
      </div>

      {/* Presets + Run action */}
      <div className="mt-4 flex flex-col gap-3 border-t border-slate-100 pt-4 lg:flex-row lg:items-center lg:justify-between">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-xs font-medium text-slate-500">Demo scans:</span>
          {SAMPLE_PRESETS.map((preset) => {
            const isSelected = selectedFile?.name === preset.filename;
            return (
              <button
                key={preset.id}
                type="button"
                disabled={isLoading}
                onClick={() => onPresetSelected(preset)}
                title={preset.subtitle}
                className={`inline-flex items-center gap-2 rounded-md border px-2.5 py-1 text-xs font-medium transition disabled:opacity-50 ${
                  isSelected
                    ? "border-slate-900 bg-slate-900 text-white"
                    : "border-slate-200 bg-white text-slate-700 hover:border-slate-300 hover:bg-slate-50"
                }`}
              >
                <img
                  src={preset.imageUrl}
                  alt={preset.title}
                  className="h-4 w-4 rounded-xs object-cover"
                />
                {preset.title}
              </button>
            );
          })}
        </div>

        <button
          type="button"
          onClick={onAnalyze}
          disabled={!selectedFile || isLoading}
          className="inline-flex items-center justify-center gap-2 rounded-lg bg-slate-900 px-4 py-2 text-sm font-medium text-white transition hover:bg-slate-800 disabled:cursor-not-allowed disabled:bg-slate-300"
        >
          {isLoading ? (
            <>
              <Loader2 className="h-4 w-4 animate-spin" />
              Analyzing...
            </>
          ) : (
            <>
              Analyze Lesion
              <ArrowRight className="h-4 w-4" />
            </>
          )}
        </button>
      </div>
    </section>
  );
}
