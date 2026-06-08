import { useState, useRef, type DragEvent } from "react";
import { detectVideo } from "../api/client";
import type { DetectionState } from "../types";

const MAX_FILE_SIZE = 500 * 1024 * 1024;

interface Props {
  onResult: (state: DetectionState) => void;
}

export default function UploadPage({ onResult }: Props) {
  const [dragOver, setDragOver] = useState(false);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const fileInputRef = useRef<HTMLInputElement>(null);

  const handleFile = (file: File) => {
    const allowed = [".mp4", ".avi", ".mov", ".mkv", ".webm", ".flv", ".wmv"];
    const ext = "." + file.name.split(".").pop()?.toLowerCase();
    if (!allowed.includes(ext)) {
      onResult({ phase: "error", message: "Unsupported format: " + ext + ". Supported: MP4, AVI, MOV, MKV, WebM, FLV, WMV." });
      return;
    }
    if (file.size > MAX_FILE_SIZE) {
      onResult({ phase: "error", message: "File too large (" + (file.size / 1024 / 1024).toFixed(0) + " MB). Maximum is 500 MB." });
      return;
    }
    if (file.size === 0) {
      onResult({ phase: "error", message: "File is empty." });
      return;
    }
    setSelectedFile(file);
  };

  const handleDrop = (e: DragEvent) => {
    e.preventDefault();
    setDragOver(false);
    const file = e.dataTransfer.files[0];
    if (file) handleFile(file);
  };

  const handleDetect = async () => {
    if (!selectedFile) return;
    onResult({ phase: "detecting" });
    try {
      const result = await detectVideo(selectedFile, 16);
      onResult({ phase: "done", result });
    } catch (err: unknown) {
      let msg = err instanceof Error ? err.message : "An unexpected error occurred.";
      if (msg.includes("connect to backend") || msg.includes("Failed to fetch") || msg.includes("NetworkError")) {
        msg = "Cannot connect to the detection service. Make sure the application is running.";
      }
      onResult({ phase: "error", message: msg });
    }
  };

  return (
    <div style={{ maxWidth: 560, margin: "0 auto", padding: "40px 20px" }}>
      <h1 style={{ fontSize: 28, fontWeight: 700, marginBottom: 8, color: "#1a1a2e" }}>
        Counterfeit Guard
      </h1>
      <p style={{ color: "#64748b", marginBottom: 32, fontSize: 15 }}>
        Deepfake detection
      </p>

      <div
        onDragOver={(e) => { e.preventDefault(); setDragOver(true); }}
        onDragLeave={() => setDragOver(false)}
        onDrop={handleDrop}
        onClick={() => fileInputRef.current?.click()}
        style={{
          border: "2px dashed " + (dragOver ? "#3b82f6" : "#cbd5e1"),
          borderRadius: 12, padding: "48px 24px", textAlign: "center",
          cursor: "pointer", background: dragOver ? "#eff6ff" : "#f8fafc",
          transition: "all 0.2s", marginBottom: 24,
        }}
      >
        <input ref={fileInputRef} type="file" accept="video/*" style={{ display: "none" }}
          onChange={(e) => { const f = e.target.files?.[0]; if (f) handleFile(f); }}
        />
        {selectedFile ? (
          <div>
            <div style={{ fontSize: 16, fontWeight: 600, color: "#1e293b", marginBottom: 4 }}>
              {selectedFile.name}
            </div>
            <div style={{ fontSize: 13, color: "#94a3b8" }}>
              {(selectedFile.size / (1024 * 1024)).toFixed(1)} MB
            </div>
            <div style={{ fontSize: 12, color: "#3b82f6", marginTop: 4 }}>
              Click again to change file
            </div>
          </div>
        ) : (
          <div>
            <div style={{ fontSize: 40, marginBottom: 12 }}>🎬</div>
            <div style={{ fontSize: 15, color: "#475569", fontWeight: 500 }}>
              Drop a video here or click to browse
            </div>
            <div style={{ fontSize: 12, color: "#94a3b8", marginTop: 8 }}>
              MP4, AVI, MOV, MKV, WebM, FLV, WMV · Max 500 MB
            </div>
          </div>
        )}
      </div>

      <button onClick={handleDetect} disabled={!selectedFile} style={{
        width: "100%", padding: "14px 0", fontSize: 16, fontWeight: 600,
        border: "none", borderRadius: 10,
        cursor: selectedFile ? "pointer" : "not-allowed",
        background: selectedFile ? "#3b82f6" : "#e2e8f0",
        color: selectedFile ? "#fff" : "#94a3b8",
        transition: "background 0.2s",
      }}>
        Analyze Video
      </button>
    </div>
  );
}
