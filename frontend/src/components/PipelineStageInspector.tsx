"use client";

import { useState } from "react";
import { Grid2x2, Maximize2 } from "lucide-react";
import { PIPELINE_STAGES } from "@/lib/api";
import type { PipelineStageKey, StageImages } from "@/types/ipcv";

interface PipelineStageInspectorProps {
  stages: StageImages;
}

export function PipelineStageInspector({ stages }: PipelineStageInspectorProps) {
  const [activeKey, setActiveKey] = useState<PipelineStageKey>("gradcam");
  const [viewMode, setViewMode] = useState<"focused" | "grid">("focused");
  const activeInfo =
    PIPELINE_STAGES.find((stage) => stage.key === activeKey) ?? PIPELINE_STAGES[0];

  return (
    <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-2xs">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">
            Image Processing &amp; Attribution Stages
          </h2>
          <p className="text-xs text-slate-500">
            Inspect intermediate morphological preprocessing, lesion mask, and Grad-CAM maps.
          </p>
        </div>

        <div className="inline-flex rounded-lg border border-slate-200 bg-slate-100 p-0.5">
          <button
            type="button"
            onClick={() => setViewMode("focused")}
            className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition ${
              viewMode === "focused"
                ? "bg-white text-slate-900 shadow-2xs"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            <Maximize2 className="h-3 w-3" />
            Inspector
          </button>
          <button
            type="button"
            onClick={() => setViewMode("grid")}
            className={`inline-flex items-center gap-1.5 rounded-md px-2.5 py-1 text-xs font-medium transition ${
              viewMode === "grid"
                ? "bg-white text-slate-900 shadow-2xs"
                : "text-slate-600 hover:text-slate-900"
            }`}
          >
            <Grid2x2 className="h-3 w-3" />
            Compare All
          </button>
        </div>
      </div>

      {viewMode === "grid" ? (
        <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-3">
          {PIPELINE_STAGES.map((stage, index) => (
            <div
              key={stage.key}
              className="overflow-hidden rounded-lg border border-slate-200 bg-slate-50/50"
            >
              <div className="aspect-square w-full bg-slate-100">
                <img
                  src={stages[stage.key]}
                  alt={stage.title}
                  className="h-full w-full object-cover"
                />
              </div>
              <div className="border-t border-slate-200 bg-white p-3">
                <div className="flex items-center justify-between gap-2">
                  <p className="text-xs font-semibold text-slate-900">
                    {index + 1}. {stage.title}
                  </p>
                  <span className="font-mono text-[10px] text-slate-500">
                    {stage.algorithmTag}
                  </span>
                </div>
                <p className="mt-1 text-[11px] leading-relaxed text-slate-500">
                  {stage.explanation}
                </p>
              </div>
            </div>
          ))}
        </div>
      ) : (
        <>
          <div className="grid grid-cols-3 gap-2.5 sm:grid-cols-6">
            {PIPELINE_STAGES.map((stage, index) => {
              const isActive = stage.key === activeKey;
              return (
                <button
                  key={stage.key}
                  type="button"
                  onClick={() => setActiveKey(stage.key)}
                  className={`overflow-hidden rounded-lg border text-left transition ${
                    isActive
                      ? "border-slate-900 ring-1 ring-slate-900"
                      : "border-slate-200 hover:border-slate-300"
                  }`}
                >
                  <div className="aspect-square w-full bg-slate-100">
                    <img
                      src={stages[stage.key]}
                      alt={stage.title}
                      className="h-full w-full object-cover"
                    />
                  </div>
                  <div className="bg-white px-2 py-1.5">
                    <p className="truncate text-[11px] font-semibold text-slate-900">
                      {index + 1}. {stage.shortLabel}
                    </p>
                    <p className="truncate font-mono text-[10px] text-slate-500">
                      {stage.algorithmTag}
                    </p>
                  </div>
                </button>
              );
            })}
          </div>

          <div className="mt-4 grid items-center gap-5 rounded-lg border border-slate-200 bg-slate-50/70 p-4 md:grid-cols-12">
            <div className="md:col-span-5">
              <div className="mx-auto aspect-square max-w-[270px] overflow-hidden rounded-lg border border-slate-200 bg-white">
                <img
                  src={stages[activeInfo.key]}
                  alt={activeInfo.title}
                  className="h-full w-full object-contain"
                />
              </div>
            </div>
            <div className="md:col-span-7">
              <span className="inline-block rounded border border-slate-200 bg-white px-2 py-0.5 font-mono text-[11px] font-medium text-slate-700">
                {activeInfo.algorithmTag}
              </span>
              <h3 className="mt-2 text-base font-semibold text-slate-900">
                {activeInfo.title}
              </h3>
              <p className="mt-1.5 text-sm leading-relaxed text-slate-600">
                {activeInfo.explanation}
              </p>

              {activeInfo.key === "gradcam" && (
                <div className="mt-3 flex items-center gap-3 rounded-lg border border-slate-200 bg-white p-3">
                  <img
                    src={stages.gradcam_heatmap}
                    alt="Grad-CAM activation heatmap"
                    className="h-14 w-14 shrink-0 rounded border border-slate-200 object-cover"
                  />
                  <div className="text-xs text-slate-500">
                    <p className="font-medium text-slate-700">
                      Spatial Activation Map (JET)
                    </p>
                    <p className="mt-0.5">
                      Warmer regions correspond to higher positive spatial gradients for the
                      top predicted class.
                    </p>
                  </div>
                </div>
              )}
            </div>
          </div>
        </>
      )}
    </section>
  );
}
