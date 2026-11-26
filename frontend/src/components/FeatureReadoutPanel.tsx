"use client";

import type { ABCDFeatures } from "@/types/ipcv";

interface FeatureReadoutPanelProps {
  features: ABCDFeatures;
}

function MetricRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-center justify-between border-b border-slate-100 py-1.5 text-xs last:border-b-0">
      <span className="text-slate-600">{label}</span>
      <span className="tabular-nums font-mono font-medium text-slate-900">{value}</span>
    </div>
  );
}

function formatTriplet(vals: [number, number, number]): string {
  return vals.map((v) => v.toFixed(1)).join(" / ");
}

export function FeatureReadoutPanel({ features }: FeatureReadoutPanelProps) {
  return (
    <section className="rounded-xl border border-slate-200 bg-white p-5 shadow-2xs">
      <div className="mb-4 flex flex-wrap items-baseline justify-between gap-2">
        <h2 className="text-sm font-semibold text-slate-900">
          Lesion Morphometry &amp; Texture (ABCD + GLCM)
        </h2>
        <span className="font-mono text-[11px] text-slate-500">
          Extracted within segmented ROI mask
        </span>
      </div>

      <div className="grid gap-4 md:grid-cols-2 xl:grid-cols-4">
        <div className="rounded-lg border border-slate-200 bg-slate-50/50 p-3.5">
          <div className="mb-2 flex items-center justify-between">
            <h3 className="text-xs font-semibold text-slate-800">A — Asymmetry</h3>
            <span className="font-mono text-[10px] text-slate-500">Principal Axes</span>
          </div>
          <MetricRow
            label="Major-Axis Error"
            value={features.asymmetry_major_axis.toFixed(4)}
          />
          <MetricRow
            label="Minor-Axis Error"
            value={features.asymmetry_minor_axis.toFixed(4)}
          />
          <MetricRow label="Mean Asymmetry" value={features.asymmetry_index.toFixed(4)} />
        </div>

        <div className="rounded-lg border border-slate-200 bg-slate-50/50 p-3.5">
          <div className="mb-2 flex items-center justify-between">
            <h3 className="text-xs font-semibold text-slate-800">B — Border</h3>
            <span className="font-mono text-[10px] text-slate-500">Contour</span>
          </div>
          <MetricRow label="Circularity (4πA/P²)" value={features.circularity.toFixed(4)} />
          <MetricRow
            label="Irregularity (1 − C)"
            value={features.border_irregularity.toFixed(4)}
          />
          <MetricRow label="Compactness" value={features.compactness_index.toFixed(3)} />
          <MetricRow label="Solidity" value={features.solidity.toFixed(4)} />
          <MetricRow
            label="Area / Perimeter"
            value={`${features.area_px.toFixed(0)} / ${features.perimeter_px.toFixed(1)} px`}
          />
        </div>

        <div className="rounded-lg border border-slate-200 bg-slate-50/50 p-3.5">
          <div className="mb-2 flex items-center justify-between">
            <h3 className="text-xs font-semibold text-slate-800">C — Color</h3>
            <span className="font-mono text-[10px] text-slate-500">RGB / HSV / LAB</span>
          </div>
          <MetricRow
            label="Variegation Index"
            value={features.color_variegation_index.toFixed(4)}
          />
          <MetricRow label="RGB Mean" value={formatTriplet(features.rgb_mean)} />
          <MetricRow label="RGB Std" value={formatTriplet(features.rgb_std)} />
          <MetricRow label="HSV Std" value={formatTriplet(features.hsv_std)} />
          <MetricRow label="LAB Std" value={formatTriplet(features.lab_std)} />
        </div>

        <div className="rounded-lg border border-slate-200 bg-slate-50/50 p-3.5">
          <div className="mb-2 flex items-center justify-between">
            <h3 className="text-xs font-semibold text-slate-800">D — Diameter &amp; GLCM</h3>
            <span className="font-mono text-[10px] text-slate-500">Texture</span>
          </div>
          <MetricRow
            label="Equiv. Diameter"
            value={`${features.equivalent_diameter_px.toFixed(1)} px`}
          />
          <MetricRow
            label="Normalized Ratio"
            value={features.normalized_diameter_ratio.toFixed(4)}
          />
          <MetricRow label="Contrast" value={features.glcm_contrast.toFixed(4)} />
          <MetricRow label="Homogeneity" value={features.glcm_homogeneity.toFixed(4)} />
          <MetricRow label="Energy" value={features.glcm_energy.toFixed(4)} />
          <MetricRow label="Correlation" value={features.glcm_correlation.toFixed(4)} />
        </div>
      </div>
    </section>
  );
}
