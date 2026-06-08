import { useState } from "react";
import UploadPage from "./pages/UploadPage";
import ResultPage from "./pages/ResultPage";
import ReportViewer from "./components/ReportViewer";
import type { DetectionState } from "./types";

type View = "upload" | "result" | "report";

export default function App() {
  const [view, setView] = useState<View>("upload");
  const [detection, setDetection] = useState<DetectionState>({ phase: "idle" });

  const handleResult = (state: DetectionState) => {
    setDetection(state);
    if (state.phase === "done") setView("result");
  };

  const handleReset = () => {
    setDetection({ phase: "idle" });
    setView("upload");
  };

  // Global styles via a simple CSS reset
  return (
    <>
      <style>{`
        *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
        body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', sans-serif; background: #f8fafc; color: #1e293b; -webkit-font-smoothing: antialiased; }
      `}</style>

      {view === "upload" && (
        <>
          <UploadPage onResult={handleResult} />
          {detection.phase === "detecting" && (
            <div style={{ textAlign: "center", padding: "20px", color: "#64748b" }}>
              <div style={{ fontSize: 14, marginBottom: 8 }}>Analyzing video...</div>
              <div style={{
                width: 200, height: 4, background: "#e2e8f0", borderRadius: 2,
                margin: "0 auto", overflow: "hidden",
              }}>
                <div style={{
                  width: "60%", height: "100%", background: "#3b82f6", borderRadius: 2,
                  animation: "pulse 1.5s ease-in-out infinite",
                }} />
              </div>
            </div>
          )}
        </>
      )}

      {view === "result" && detection.phase === "done" && (
        <ResultPage
          result={detection.result}
          onReset={handleReset}
          onViewReport={() => setView("report")}
        />
      )}

      {view === "report" && detection.phase === "done" && (
        <ReportViewer
          result={detection.result}
          onBack={() => setView("result")}
        />
      )}

      {/* Error */}
      {detection.phase === "error" && (
        <div style={{ maxWidth: 560, margin: "40px auto", padding: "0 20px", textAlign: "center" }}>
          <div style={{
            background: "#fef2f2", borderRadius: 12, padding: "24px",
            border: "1px solid #fecaca", marginBottom: 20,
          }}>
            <div style={{ fontSize: 16, fontWeight: 600, color: "#dc2626", marginBottom: 8 }}>
              Detection Failed
            </div>
            <div style={{ fontSize: 14, color: "#64748b" }}>{detection.message}</div>
          </div>
          <button
            onClick={handleReset}
            style={{
              padding: "12px 32px", fontSize: 14, fontWeight: 600,
              border: "none", borderRadius: 10, cursor: "pointer",
              background: "#3b82f6", color: "#fff",
            }}
          >
            Try Again
          </button>
        </div>
      )}
    </>
  );
}
