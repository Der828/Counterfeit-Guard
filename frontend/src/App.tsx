import { useState, useCallback, useEffect } from "react";
import Sidebar from "./components/Sidebar";
import UploadPage from "./pages/UploadPage";
import ResultPage from "./pages/ResultPage";
import ReportViewer from "./components/ReportViewer";
import HistoryPage from "./pages/HistoryPage";
import type { DetectionState, DetectionResult } from "./types";

export type View = "upload" | "history" | "result" | "report";

const AUTO_CLEAR_ERROR_MS = 8000;

function getSuggestion(msg: string): string {
  if (msg.includes("connect to backend") || msg.includes("application is running"))
    return "Start the backend: python -m uvicorn serving.app:app --port 8899";
  if (msg.includes("too large"))
    return "Try a smaller video file (under 500 MB).";
  if (msg.includes("GPU memory"))
    return "Close other GPU applications and try again.";
  if (msg.includes("corrupted") || msg.includes("codec"))
    return "The video file may be damaged. Try a different file.";
  if (msg.includes("timed out"))
    return "The video may be too long. Try a shorter clip (under 5 minutes).";
  if (msg.includes("empty"))
    return "Select a video file that contains content.";
  if (msg.includes("Unsupported format"))
    return "Convert the video to MP4, AVI, or MOV format.";
  return "";
}

export default function App() {
  const [view, setView] = useState<View>("upload");
  const [detection, setDetection] = useState<DetectionState>({ phase: "idle" });
  const [historyCount, setHistoryCount] = useState(0);

  const navigate = useCallback((v: View) => setView(v), []);

  const handleResult = useCallback((state: DetectionState) => {
    setDetection(state);
    if (state.phase === "done") {
      navigate("result");
      setHistoryCount((c) => c + 1);
    }
  }, [navigate]);

  const handleSelectHistory = useCallback((result: DetectionResult) => {
    setDetection({ phase: "done", result });
    navigate("result");
  }, [navigate]);

  const handleReset = useCallback(() => {
    setDetection({ phase: "idle" });
    navigate("upload");
  }, [navigate]);

  const handleViewReport = () => navigate("report");

  useEffect(() => {
    if (detection.phase === "error") {
      const t = setTimeout(() => setDetection({ phase: "idle" }), AUTO_CLEAR_ERROR_MS);
      return () => clearTimeout(t);
    }
  }, [detection.phase]);

  return (
    <>
      <style>{`
        *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
        body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', sans-serif; background: #f1f5f9; color: #1e293b; -webkit-font-smoothing: antialiased; overflow: hidden; }
        ::-webkit-scrollbar { width: 6px; }
        ::-webkit-scrollbar-track { background: transparent; }
        ::-webkit-scrollbar-thumb { background: #cbd5e1; border-radius: 3px; }
        @keyframes fadeIn { from { opacity: 0; transform: translateY(6px); } to { opacity: 1; transform: translateY(0); } }
        @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.5; } }
        @keyframes slideRight { 0%,100% { margin-left: 0; } 50% { margin-left: 70%; } }
      `}</style>

      <div style={{ display: "flex", height: "100vh" }}>
        <Sidebar currentView={view} onChange={navigate} historyCount={historyCount} />
        <div style={{ flex: 1, overflow: "auto" }}>
          {view === "upload" && (
            <>
              <UploadPage onResult={handleResult} />
              {detection.phase === "detecting" && (
                <div style={{ textAlign: "center", padding: "0 20px 40px", color: "#64748b" }}>
                  <div style={{ fontSize: 14, marginBottom: 12, fontWeight: 500 }}>
                    Analyzing video
                    <span style={{ animation: "pulse 1.2s ease-in-out infinite", display: "inline-block" }}>...</span>
                  </div>
                  <div style={{ width: 240, height: 4, background: "#e2e8f0", borderRadius: 2, margin: "0 auto", overflow: "hidden" }}>
                    <div style={{ width: "30%", height: "100%", background: "#3b82f6", borderRadius: 2, animation: "slideRight 1.5s ease-in-out infinite" }} />
                  </div>
                  <div style={{ fontSize: 11, marginTop: 8, color: "#94a3b8" }}>This may take a few seconds</div>
                </div>
              )}
            </>
          )}

          {view === "history" && <HistoryPage onSelectResult={handleSelectHistory} />}

          {view === "result" && detection.phase === "done" && (
            <ResultPage result={detection.result} onReset={handleReset} onViewReport={handleViewReport} />
          )}

          {view === "report" && detection.phase === "done" && (
            <ReportViewer result={detection.result} onBack={() => navigate("result")} />
          )}

          {detection.phase === "error" && (
            <div style={{ maxWidth: 560, margin: "40px auto", padding: "0 20px", textAlign: "center" }}>
              <div style={{ background: "#fef2f2", borderRadius: 12, padding: "28px 24px", border: "1px solid #fecaca", marginBottom: 20 }}>
                <div style={{ fontSize: 16, fontWeight: 600, color: "#dc2626", marginBottom: 8 }}>Detection Failed</div>
                <div style={{ fontSize: 14, color: "#64748b", lineHeight: 1.5, marginBottom: 0 }}>{detection.message}</div>
                {getSuggestion(detection.message) && (
                  <div style={{ fontSize: 13, color: "#64748b", background: "#fff", borderRadius: 8, padding: "10px 14px", marginTop: 12, lineHeight: 1.4 }}>
                    {"💡 " + getSuggestion(detection.message)}
                  </div>
                )}
              </div>
              <button onClick={handleReset} style={{ padding: "12px 32px", fontSize: 14, fontWeight: 600, border: "none", borderRadius: 10, cursor: "pointer", background: "#3b82f6", color: "#fff" }}>
                Try Again
              </button>
            </div>
          )}
        </div>
      </div>
    </>
  );
}
