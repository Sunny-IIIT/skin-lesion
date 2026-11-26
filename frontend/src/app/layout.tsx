import type { Metadata } from "next";
import type { ReactNode } from "react";
import "./globals.css";

export const metadata: Metadata = {
  title: "DermScope — Skin Lesion Segmentation & Classification",
  description:
    "Clinical research workstation for dermoscopic hair removal, illumination normalization, Otsu & U-Net lesion segmentation, ABCD morphometry, and Grad-CAM.",
};

export default function RootLayout({ children }: Readonly<{ children: ReactNode }>) {
  return (
    <html lang="en">
      <body className="min-h-screen bg-slate-50 text-slate-900 antialiased">{children}</body>
    </html>
  );
}
