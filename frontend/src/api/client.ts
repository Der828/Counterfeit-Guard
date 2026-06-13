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
  if (!resp.ok) throw new Error("后端服务不可用");
  return resp.json();
}

export async function detectVideo(file: File, numFrames: number = 16) {
  // Client-side size check
  if (file.size > MAX_FILE_SIZE) {
    throw new Error(`文件过大（${(file.size / 1024 / 1024).toFixed(0)} MB），最大支持 500 MB。`);
  }
  if (file.size === 0) {
    throw new Error("文件为空。");
  }

  const formData = new FormData();
  formData.append("file", file);
  formData.append("num_frames", String(numFrames));

  let resp: Response;
  try {
    resp = await fetchWithTimeout(`${BASE}/detect`, { method: "POST", body: formData });
  } catch (err: unknown) {
    if (err instanceof DOMException && err.name === "AbortError") {
      throw new Error("检测超时（2分钟）。视频可能过长或已损坏。");
    }
    throw new Error("无法连接后端服务。请确保程序已启动。");
  }

  if (!resp.ok) {
    let detail = "";
    try { const err = await resp.json(); detail = err.detail || ""; } catch { /* ignore */ }
    if (resp.status === 413) throw new Error(detail || "文件过大，最大支持 500 MB。");
    if (resp.status === 503) throw new Error(detail || "GPU 显存不足，请尝试较小的视频。");
    if (resp.status >= 500) throw new Error(detail || "服务器错误，请重试。");
    throw new Error(detail || `检测失败（${resp.status}）。`);
  }

  return resp.json();
}

export async function getHistory(limit: number = 50) {
  try {
    const resp = await fetchWithTimeout(`${BASE}/history?limit=${limit}`, {}, 10000);
    if (!resp.ok) throw new Error("加载历史记录失败");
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
