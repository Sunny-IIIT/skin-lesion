"use client";

import { useState } from "react";
import { ChevronDown, ChevronUp, Info } from "lucide-react";
import type { AnalyzeResponse } from "@/types/ipcv";

interface ClassificationSummaryProps {
  result: AnalyzeResponse;
}

export function ClassificationSummary({ result }: ClassificationSummaryProps) {
  const [showAllClasses, setShowAllClasses] = useState<boolean>(false);
  const topThree = result.class_probabilities.slice(0, 3);
  const displayedClasses = showAllClasses ? result.class_probabilities : topThree;
  const usingDemoWeights =
    !result.unet_weights_loaded || !result.classifier_weights_loaded;

  return (
    <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-2xs">
      <div className="grid gap-6 lg:grid-cols-12">
        {/* Left: Primary Prediction & Telemetry */}
        <div className="flex flex-col justify-between rounded-lg border border-slate-200 bg-slate-50/70 p-4 lg:col-span-5">
          <div>
            <div className="flex items-center justify-between gap-2">
              <span className="text-[11px] font-semibold tracking-wider text-slate-500 uppercase">
                Primary Prediction
              </span>
              <span className="tabular-nums rounded border border-slate-200 bg-white px-2 py-0.5 font-mono text-[11px] text-slate-600">
                {result.device.toUpperCase()} • {result.inference_ms.toFixed(0)} ms
              </span>
            </div>

            <div className="mt-3 flex items-baseline justify-between gap-3">
              <div>
                <span className="inline-block rounded bg-slate-900 px-2 py-0.5 font-mono text-xs font-semibold text-white uppercase">
                  {result.top_prediction.code}
                </span>
                <h3 className="mt-1.5 text-lg font-semibold leading-snug text-slate-900">
                  {result.top_prediction.label}
                </h3>
              </div>
              <div className="text-right">
                <p className="tabular-nums text-2xl font-semibold text-slate-900">
                  {(result.top_prediction.probability * 100).toFixed(1)}%
                </p>
                <p className="text-[11px] text-slate-500">Confidence</p>
              </div>
            </div>
          </div>

          <div className="mt-5 grid grid-cols-3 gap-2 border-t border-slate-200 pt-3">
            <div>
              <p className="text-[11px] text-slate-500">Segmentation</p>
              <p className="text-xs font-semibold text-slate-900 uppercase">
                {result.segmentation.mode}
              </p>
            </div>
            <div>
              <p className="text-[11px] text-slate-500">Lesion Area</p>
              <p className="tabular-nums text-xs font-semibold text-slate-900">
                {(result.segmentation.lesion_area_ratio * 100).toFixed(1)}%
              </p>
            </div>
            <div>
              <p className="text-[11px] text-slate-500">Hair Masked</p>
              <p className="tabular-nums text-xs font-semibold text-slate-900">
                {(result.segmentation.hair_artifact_ratio * 100).toFixed(2)}%
              </p>
            </div>
          </div>
        </div>

        {/* Right: Probability Distribution */}
        <div className="flex flex-col justify-between lg:col-span-7">
          <div>
            <div className="mb-3 flex items-center justify-between">
              <h3 className="text-sm font-semibold text-slate-900">
                {showAllClasses
                  ? "Class Probability Distribution (7 Classes)"
                  : "Top Differential Probabilities"}
              </h3>
              <button
                type="button"
                onClick={() => setShowAllClasses((prev) => !prev)}
                className="inline-flex items-center gap-1 text-xs font-medium text-slate-600 hover:text-slate-900"
              >
                {showAllClasses ? (
                  <>
                    Show Top 3 <ChevronUp className="h-3.5 w-3.5" />
                  </>
                ) : (
                  <>
                    View All 7 <ChevronDown className="h-3.5 w-3.5" />
                  </>
                )}
              </button>
            </div>

            <div className="space-y-3">
              {displayedClasses.map((item, idx) => {
                const pct = Math.max(0, Math.min(100, item.probability * 100));
                return (
                  <div key={item.code}>
                    <div className="mb-1 flex items-center justify-between text-xs">
                      <span className="font-medium text-slate-800">
                        <span className="mr-1.5 font-mono text-[11px] text-slate-400 uppercase">
                          {item.code}
                        </span>
                        {item.label}
                      </span>
                      <span className="tabular-nums font-mono font-semibold text-slate-900">
                        {pct.toFixed(1)}%
                      </span>
                    </div>
                    <div className="h-2 w-full overflow-hidden rounded-full bg-slate-100">
                      <div
                        className={`h-full rounded-full transition-all duration-300 ${
                          idx === 0 ? "bg-slate-900" : "bg-slate-400"
                        }`}
                        style={{ width: `${pct}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-slate-100 pt-3 text-[11px] text-slate-500">
            <span className="inline-flex items-center gap-1.5">
              <Info className="h-3.5 w-3.5 shrink-0 text-slate-400" />
              {result.disclaimer}
            </span>
            {usingDemoWeights && (
              <span className="rounded border border-slate-200 bg-slate-50 px-2 py-0.5 font-mono text-[10px] text-slate-600">
                Base ImageNet / Uncalibrated Head
              </span>
            )}
          </div>
        </div>
      </div>
    </section>
  );
}
