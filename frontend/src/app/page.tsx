"use client";

import { useEffect, useState } from "react";
import { AlertCircle, Microscope } from "lucide-react";
import { ClassificationSummary } from "@/components/ClassificationSummary";
import { FeatureReadoutPanel } from "@/components/FeatureReadoutPanel";
import { PipelineStageInspector } from "@/components/PipelineStageInspector";
import { UploadDropzone } from "@/components/UploadDropzone";
import {
  analyzeLesionImage,
  fetchBackendHealth,
  fetchPresetAsFile,
} from "@/lib/api";
import type {
  AnalyzeResponse,
  HealthResponse,
  SamplePreset,
  SegmentationMode,
} from "@/types/ipcv";

export default function HomePage() {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [segmentationMode, setSegmentationMode] = useState<SegmentationMode>("unet");
  const [isLoading, setIsLoading] = useState<boolean>(false);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [result, setResult] = useState<AnalyzeResponse | null>(null);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    fetchBackendHealth()
      .then((data) => {
        if (active) {
          setHealth(data);
          setHealthError(null);
        }
      })
      .catch(() => {
        if (active) {
          setHealthError("API Unavailable");
        }
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    return () => {
      if (previewUrl) {
        URL.revokeObjectURL(previewUrl);
      }
    };
  }, [previewUrl]);

  const handleFileSelected = (file: File) => {
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }
    setSelectedFile(file);
    setPreviewUrl(URL.createObjectURL(file));
    setErrorMessage(null);
  };

  const handleClearFile = () => {
    if (previewUrl) {
      URL.revokeObjectURL(previewUrl);
    }
    setSelectedFile(null);
    setPreviewUrl(null);
    setResult(null);
    setErrorMessage(null);
  };

  const handlePresetSelected = async (preset: SamplePreset) => {
    try {
      setErrorMessage(null);
      const file = await fetchPresetAsFile(preset);
      handleFileSelected(file);
    } catch (err) {
      setErrorMessage(err instanceof Error ? err.message : "Failed to load demo scan.");
    }
  };

  const handleAnalyze = async () => {
    if (!selectedFile) return;
    setIsLoading(true);
    setErrorMessage(null);
    try {
      const response = await analyzeLesionImage(selectedFile, segmentationMode);
      setResult(response);
    } catch (err) {
      setErrorMessage(
        err instanceof Error ? err.message : "Analysis request failed.",
      );
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="min-h-screen bg-slate-50 pb-12">
      {/* Workstation Header */}
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex max-w-6xl flex-wrap items-center justify-between gap-4 px-4 py-3.5 sm:px-6">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-lg bg-slate-900 text-white">
              <Microscope className="h-4 w-4" />
            </div>
            <div>
              <h1 className="text-base font-semibold tracking-tight text-slate-900">
                DermScope — Skin Lesion Analysis
              </h1>
              <p className="text-xs text-slate-500">
                Dermoscopic Preprocessing, Lesion Segmentation, ABCD Morphometry &amp; Attribution
              </p>
            </div>
          </div>

          <div className="flex items-center gap-2">
            {health ? (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-200 bg-emerald-50 px-2.5 py-1 text-xs font-medium text-emerald-800">
                <span className="h-1.5 w-1.5 rounded-full bg-emerald-600" />
                Engine Online ({health.device.toUpperCase()})
              </span>
            ) : (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-slate-200 bg-slate-100 px-2.5 py-1 text-xs font-medium text-slate-600">
                <span className="h-1.5 w-1.5 rounded-full bg-slate-400" />
                {healthError ?? "Connecting..."}
              </span>
            )}
          </div>
        </div>
      </header>

      {/* Main Workspace */}
      <main className="mx-auto mt-6 max-w-6xl space-y-5 px-4 sm:px-6">
        <UploadDropzone
          selectedFile={selectedFile}
          previewUrl={previewUrl}
          segmentationMode={segmentationMode}
          isLoading={isLoading}
          onFileSelected={handleFileSelected}
          onClearFile={handleClearFile}
          onPresetSelected={handlePresetSelected}
          onModeChange={setSegmentationMode}
          onAnalyze={handleAnalyze}
        />

        {errorMessage && (
          <div className="flex items-start gap-2.5 rounded-xl border border-rose-200 bg-rose-50 p-3.5 text-sm text-rose-900">
            <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-700" />
            <div>
              <p className="text-xs font-semibold">Analysis Error</p>
              <p className="text-xs text-rose-800">{errorMessage}</p>
            </div>
          </div>
        )}

        {result ? (
          <>
            <ClassificationSummary result={result} />
            <PipelineStageInspector stages={result.stages} />
            <FeatureReadoutPanel features={result.features} />
          </>
        ) : (
          <div className="rounded-xl border border-slate-200 bg-white p-10 text-center shadow-2xs">
            <p className="text-sm font-medium text-slate-700">
              Select a demo scan or upload a dermoscopic image, then click{" "}
              <span className="font-semibold text-slate-900">Analyze Lesion</span>.
            </p>
            <p className="mt-1 text-xs text-slate-500">
              Research prototype only — not intended for medical diagnosis.
            </p>
          </div>
        )}
      </main>
    </div>
  );
}
