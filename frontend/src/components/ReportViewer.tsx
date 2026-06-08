import type { DetectionResult } from "../types";
import { getReportUrl } from "../api/client";

interface Props {
  result: DetectionResult;
  onBack: () => void;
}

export default function ReportViewer({ result, onBack }: Props) {
  const reportUrl = getReportUrl(result.report_path);

  return (
    <div style={{ height: "100vh", display: "flex", flexDirection: "column" }}>
      {/* Header */}
      <div
        style={{
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          padding: "12px 20px",
          borderBottom: "1px solid #e2e8f0",
          background: "#fff",
          flexShrink: 0,
        }}
      >
        <div>
          <span style={{ fontSize: 14, fontWeight: 600, color: "#1e293b" }}>
            Detection Report
          </span>
          <span style={{ fontSize: 12, color: "#94a3b8", marginLeft: 12 }}>
            {result.filename}
          </span>
        </div>
        <button
          onClick={onBack}
          style={{
            padding: "8px 16px",
            fontSize: 13,
            fontWeight: 500,
            border: "1px solid #e2e8f0",
            borderRadius: 8,
            cursor: "pointer",
            background: "#fff",
            color: "#475569",
          }}
        >
          ← Back to Results
        </button>
      </div>

      {/* Report iframe */}
      <iframe
        src={reportUrl}
        style={{
          flex: 1,
          border: "none",
          width: "100%",
        }}
        title="Detection Report"
      />
    </div>
  );
}
