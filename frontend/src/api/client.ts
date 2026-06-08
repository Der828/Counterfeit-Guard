const BASE = "/api";
const TIMEOUT_MS = 120000;  // 2 minutes
const MAX_FILE_SIZE = 500 * 1024 * 1024;  // 500 MB

async function fetchWithTimeout(url: string, options: RequestInit = {}, timeout = TIMEOUT_MS): Promise<Response> {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeout);
  try {
    const resp = await fetch(url, { ...options, signal: controller.signal });
    return resp;
  } finally {
    clearTimeout(timer);
  }
}

export async function checkHealth(): Promise<{ status: string; model_loaded: boolean }> {
  const resp = await fetchWithTimeout(`${BASE}/health`, {}, 10000);
  if (!resp.ok) throw new Error("Backend unavailable");
  return resp.json();
}

export async function detectVideo(file: File, numFrames: number = 16) {
  // Client-side size check
  if (file.size > MAX_FILE_SIZE) {
    throw new Error(`File too large (${(file.size / 1024 / 1024).toFixed(0)} MB). Maximum is 500 MB.`);
  }
  if (file.size === 0) {
    throw new Error("File is empty.");
  }

  const formData = new FormData();
  formData.append("file", file);
  formData.append("num_frames", String(numFrames));

  let resp: Response;
  try {
    resp = await fetchWithTimeout(`${BASE}/detect`, { method: "POST", body: formData });
  } catch (err: unknown) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new Error("Detection timed out after 2 minutes. The video may be too long or corrupted.");
    }
    throw new Error("Cannot connect to backend. Make sure the application is running.");
  }

  if (!resp.ok) {
    let detail = "";
    try { const err = await resp.json(); detail = err.detail || ""; } catch { /* ignore */ }
    if (resp.status === 413) throw new Error(detail || "File too large. Maximum is 500 MB.");
    if (resp.status === 503) throw new Error(detail || "GPU memory exhausted. Try a smaller video.");
    if (resp.status >= 500) throw new Error(detail || "Server error. Please try again.");
    throw new Error(detail || `Detection failed (${resp.status}).`);
  }

  return resp.json();
}

export async function getHistory(limit: number = 50) {
  try {
    const resp = await fetchWithTimeout(`${BASE}/history?limit=${limit}`, {}, 10000);
    if (!resp.ok) throw new Error("Failed to load history");
    return resp.json();
  } catch {
    return [];  // graceful degradation
  }
}

export function getReportUrl(reportPath: string): string {
  const parts = reportPath.replace(/\\/g, "/").split("/");
  const filename = parts[parts.length - 1];
  return `/api/report/${filename}`;
}

export type { DetectionResult, HealthStatus } from "../types";
