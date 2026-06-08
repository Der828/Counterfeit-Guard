import { useState, useCallback } from "react";
import Sidebar from "./components/Sidebar";
import UploadPage from "./pages/UploadPage";
import ResultPage from "./pages/ResultPage";
import ReportViewer from "./components/ReportViewer";
import HistoryPage from "./pages/HistoryPage";
import type { DetectionState, DetectionResult } from "./types";

export type View = "upload" | "history" | "result" | "report";

export default function App() {
  const [view, setView] = useState<View>("upload");
  const [detection, setDetection] = useState<DetectionState>({ phase: "idle" });
  const [historyCount, setHistoryCount] = useState(0);

  const navigate = useCallback((v: View) => setView(v), []);

  const handleResult = useCallback((state: DetectionState) => {
    setDetection(state);
    if (state.phase === "done") {
      setView("result");
      setHistoryCount((c) => c + 1);
    }
  }, []);

  const handleSelectHistory = useCallback((result: DetectionResult) => {
    setDetection({ phase: "done", result });
    setView("result");
  }, []);

  const handleReset = useCallback(() => {
    setDetection({ phase: "idle" });
    setView("upload");
  }, []);

  const handleViewReport = () => setView("report");

  return (
    <>
      <style>{`
        *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
        body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, 'Helvetica Neue', sans-serif; background: #f1f5f9; color: #1e293b; -webkit-font-smoothing: antialiased; overflow: hidden; }
        ::-webkit-scrollbar { width: 6px; }
        ::-webkit-scrollbar-track { background: transparent; }
        ::-webkit-scrollbar-thumb { background: #cbd5e1; border-radius: 3px; }
      `}</style>

      <div style={{ display: "flex", height: "100vh" }}>
        <Sidebar currentView={view} onChange={navigate} historyCount={historyCount} />

        {/* Main content area */}
        <div style={{ flex: 1, overflow: "auto" }}>
          {/* Upload view */}
          {view === "upload" && (
            <>
              <UploadPage onResult={handleResult} />
              {detection.phase === "detecting" && (
                <div style={{ textAlign: "center", padding: "0 20px 40px", color: "#64748b" }}>
                  <div style={{ fontSize: 14, marginBottom: 12 }}>Analyzing video...</div>
                  <div style={{
                    width: 240, height: 4, background: "#e2e8f0", borderRadius: 2,
                    margin: "0 auto", overflow: "hidden",
                  }}>
                    <div style={{
                      width: "60%", height: "100%", background: "#3b82f6", borderRadius: 2,
                      animation: "progress 1.5s ease-in-out infinite",
                    }} />
                  </div>
                  <style>{`@keyframes progress { 0%,100%{margin-left:0} 50%{margin-left:40%} }`}</style>
                </div>
              )}
            </>
          )}

          {/* History view */}
          {view === "history" && (
            <HistoryPage onSelectResult={handleSelectHistory} />
          )}

          {/* Result view */}
          {view === "result" && detection.phase === "done" && (
            <ResultPage
              result={detection.result}
              onReset={handleReset}
              onViewReport={handleViewReport}
            />
          )}

          {/* Report view */}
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
              <button onClick={handleReset} style={{
                padding: "12px 32px", fontSize: 14, fontWeight: 600,
                border: "none", borderRadius: 10, cursor: "pointer",
                background: "#3b82f6", color: "#fff",
              }}>
                Try Again
              </button>
            </div>
          )}
        </div>
      </div>
    </>
  );
}
