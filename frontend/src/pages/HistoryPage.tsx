import { useState, useEffect, useCallback } from "react";
import { getHistory } from "../api/client";
import type { DetectionResult } from "../types";

interface Props {
  onSelectResult: (result: DetectionResult) => void;
}

export default function HistoryPage({ onSelectResult }: Props) {
  const [history, setHistory] = useState<DetectionResult[]>([]);
  const [loading, setLoading] = useState(true);

  const load = useCallback(() => {
    setLoading(true);
    getHistory(50)
      .then(setHistory)
      .catch(() => setHistory([]))
      .finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  return (
    <div style={{ padding: "32px 28px", maxWidth: 800, margin: "0 auto" }}>
      <div style={{ display: "flex", alignItems: "center", justifyContent: "space-between", marginBottom: 24 }}>
        <div>
          <h2 style={{ fontSize: 22, fontWeight: 700, color: "#1a1a2e", margin: 0 }}>
            检测历史
          </h2>
          <p style={{ fontSize: 13, color: "#94a3b8", marginTop: 4 }}>
            {history.length} 条最近记录
          </p>
        </div>
        <button onClick={load} style={{
          padding: "8px 16px", fontSize: 13, fontWeight: 500,
          border: "1px solid #e2e8f0", borderRadius: 8,
          cursor: "pointer", background: "#fff", color: "#475569",
        }}>
          刷新
        </button>
      </div>

      {loading && history.length === 0 && (
        <div style={{ textAlign: "center", padding: 60, color: "#94a3b8", fontSize: 14 }}>
          加载历史记录...
        </div>
      )}

      {!loading && history.length === 0 && (
        <div style={{ textAlign: "center", padding: 60, background: "#fff", borderRadius: 12, boxShadow: "0 1px 3px rgba(0,0,0,0.06)" }}>
          <div style={{ fontSize: 36, marginBottom: 12 }}>📭</div>
          <div style={{ fontSize: 15, fontWeight: 500, color: "#475569", marginBottom: 4 }}>
            暂无检测记录
          </div>
          <div style={{ fontSize: 13, color: "#94a3b8" }}>
            上传视频开始检测
          </div>
        </div>
      )}

      {history.length > 0 && (
        <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
          {history.map((item) => {
            const isFake = item.verdict === "FAKE";
            return (
              <div key={item.job_id} onClick={() => onSelectResult(item)} style={{
                display: "flex", alignItems: "center", gap: 16,
                padding: "16px 20px", background: "#fff",
                borderRadius: 10, cursor: "pointer",
                boxShadow: "0 1px 3px rgba(0,0,0,0.06)",
                transition: "box-shadow 0.15s",
              }}
                onMouseEnter={(e) => { e.currentTarget.style.boxShadow = "0 4px 12px rgba(0,0,0,0.1)"; }}
                onMouseLeave={(e) => { e.currentTarget.style.boxShadow = "0 1px 3px rgba(0,0,0,0.06)"; }}
              >
                <div style={{ padding: "6px 14px", borderRadius: 20, fontSize: 12, fontWeight: 700, letterSpacing: 0.5, color: "#fff", background: isFake ? "#ef4444" : "#22c55e", flexShrink: 0 }}>
                  {item.verdict === "FAKE" ? "伪造" : "真实"}
                </div>
                <div style={{ flex: 1, minWidth: 0 }}>
                  <div style={{ fontSize: 14, fontWeight: 500, color: "#1e293b", overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                    {item.filename}
                  </div>
                  <div style={{ fontSize: 12, color: "#94a3b8", marginTop: 2 }}>
                    {item.num_frames} 帧 · {(item.processing_time_ms / 1000).toFixed(1)}s
                  </div>
                </div>
                <div style={{ textAlign: "right", flexShrink: 0 }}>
                  <div style={{ fontSize: 20, fontWeight: 700, color: isFake ? "#ef4444" : "#22c55e" }}>
                    {(item.confidence * 100).toFixed(0)}%
                  </div>
                  <div style={{ fontSize: 10, color: "#94a3b8" }}>置信度</div>
                </div>
              </div>
            );
          })}
        </div>
      )}
    </div>
  );
}