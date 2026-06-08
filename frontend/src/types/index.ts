/** API response types for Counterfeit Guard */

export interface DetectionResult {
  job_id: string;
  filename: string;
  verdict: "REAL" | "FAKE";
  confidence: number;
  real_prob: number;
  fake_prob: number;
  num_frames: number;
  frame_probs: number[];
  report_path: string;
  processing_time_ms: number;
}

export interface HealthStatus {
  status: string;
  service: string;
  version: string;
  model_loaded: boolean;
}

export type DetectionState =
  | { phase: "idle" }  | { phase: "detecting" }
  | { phase: "done"; result: DetectionResult }
  | { phase: "error"; message: string };
