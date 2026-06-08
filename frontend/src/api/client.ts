/** API client for Counterfeit Guard FastAPI backend */

import type { DetectionResult, HealthStatus } from "../types";

const BASE = "/api";

export async function checkHealth(): Promise<HealthStatus> {
  const resp = await fetch(`${BASE}/health`);
  if (!resp.ok) throw new Error(`Health check failed: ${resp.status}`);
  return resp.json();
}

export async function detectVideo(
  file: File,
  numFrames: number = 16,
): Promise<DetectionResult> {
  const formData = new FormData();
  formData.append("file", file);
  formData.append("num_frames", String(numFrames));

  const resp = await fetch(`${BASE}/detect`, {
    method: "POST",
    body: formData,
  });

  if (!resp.ok) {
    const err = await resp.json().catch(() => ({ detail: resp.statusText }));
    throw new Error(err.detail || `Detection failed: ${resp.status}`);
  }

  return resp.json();
}

export async function getHistory(limit: number = 50): Promise<DetectionResult[]> {
  const resp = await fetch(`${BASE}/history?limit=${limit}`);
  if (!resp.ok) throw new Error(`History failed: ${resp.status}`);
  return resp.json();
}

export function getReportUrl(reportPath: string): string {
  const parts = reportPath.replace(/\\/g, "/").split("/");
  const filename = parts[parts.length - 1];
  return `/api/report/${filename}`;
}
