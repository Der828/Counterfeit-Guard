import type { DetectionResult } from "../types";

interface Props {
  result: DetectionResult;
  onReset: () => void;
  onViewReport: () => void;
}

export default function ResultPage({ result, onReset, onViewReport }: Props) {
  const isFake = result.verdict === "FAKE";
  const color = isFake ? "#ef4444" : "#22c55e";
  const bg = isFake ? "#fef2f2" : "#f0fdf4";

  return (
    <div style={{ maxWidth: 640, margin: "0 auto", padding: "40px 20px" }}>
      {/* Verdict */}
      <div
        style={{
          background: bg,
          borderRadius: 16,
          padding: "32px 28px",
          marginBottom: 28,
          textAlign: "center",
        }}
      >
        <div style={{ fontSize: 14, color: "#64748b", marginBottom: 8, textTransform: "uppercase", letterSpacing: 1 }}>
          检测结果
        </div>
        <div
          style={{
            display: "inline-block",
            fontSize: 13,
            fontWeight: 700,
            color: "#fff",
            background: color,
            padding: "6px 20px",
            borderRadius: 20,
            marginBottom: 12,
            letterSpacing: 0.5,
          }}
        >
          {result.verdict === "FAKE" ? "伪造" : "真实"}
        </div>
        <div style={{ fontSize: 40, fontWeight: 800, color }}>
          {(result.confidence * 100).toFixed(1)}%
        </div>
        <div style={{ fontSize: 14, color: "#64748b", marginTop: 6 }}>
          置信度
        </div>
      </div>

      {/* Probability bars */}
      <div
        style={{
          background: "#fff",
          borderRadius: 12,
          padding: "24px 28px",
          marginBottom: 20,
          boxShadow: "0 1px 3px rgba(0,0,0,0.06)",
        }}
      >
        <div style={{ fontSize: 14, fontWeight: 600, color: "#334155", marginBottom: 16 }}>
          概率分布
        </div>
        {[
          { label: "真实", prob: result.real_prob, color: "#22c55e" },
          { label: "伪造", prob: result.fake_prob, color: "#ef4444" },
        ].map(({ label, prob, color }) => (
          <div key={label} style={{ marginBottom: 12 }}>
            <div style={{ display: "flex", justifyContent: "space-between", fontSize: 13, marginBottom: 4 }}>
              <span style={{ color: "#475569" }}>{label}</span>
              <span style={{ color: "#64748b", fontWeight: 500 }}>
                {(prob * 100).toFixed(1)}%
              </span>
            </div>
            <div style={{ height: 8, background: "#f1f5f9", borderRadius: 4, overflow: "hidden" }}>
              <div
                style={{
                  height: "100%",
                  width: `${prob * 100}%`,
                  background: color,
                  borderRadius: 4,
                  transition: "width 0.6s ease",
                }}
              />
            </div>
          </div>
        ))}
      </div>

      {/* Details */}
      <div
        style={{
          background: "#fff",
          borderRadius: 12,
          padding: "24px 28px",
          marginBottom: 20,
          boxShadow: "0 1px 3px rgba(0,0,0,0.06)",
        }}
      >
        <div style={{ fontSize: 14, fontWeight: 600, color: "#334155", marginBottom: 16 }}>
          分析详情
        </div>
        <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: "12px 24px" }}>
          {[
            ["文件名", result.filename],
            ["分析frames数", String(result.num_frames)],
            ["处理耗时", `${result.processing_time_ms.toFixed(0)} 毫秒`],
            ["任务编号", result.job_id],
          ].map(([label, value]) => (
            <div key={label}>
              <div style={{ fontSize: 11, color: "#94a3b8", textTransform: "uppercase", marginBottom: 2 }}>
                {label}
              </div>
              <div style={{ fontSize: 13, color: "#334155", fontWeight: 500, wordBreak: "break-all" }}>
                {value}
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Frame 置信度 curve (simple version) */}
      {result.frame_probs.length > 1 && (
        <div
          style={{
            background: "#fff",
            borderRadius: 12,
            padding: "24px 28px",
            marginBottom: 20,
            boxShadow: "0 1px 3px rgba(0,0,0,0.06)",
          }}
        >
          <div style={{ fontSize: 14, fontWeight: 600, color: "#334155", marginBottom: 16 }}>
            逐frames置信度
          </div>
          <div style={{ display: "flex", alignItems: "flex-end", gap: 3, height: 100 }}>
            {result.frame_probs.map((p, i) => (
              <div
                key={i}
                title={`Frame ${i + 1}: ${(p * 100).toFixed(1)}%`}
                style={{
                  flex: 1,
                  height: `${p * 100}%`,
                  background: p > 0.5 ? "#ef4444" : "#22c55e",
                  borderRadius: "2px 2px 0 0",
                  opacity: 0.8,
                  minWidth: 6,
                }}
              />
            ))}
          </div>
          <div style={{ display: "flex", justifyContent: "space-between", marginTop: 8, fontSize: 10, color: "#94a3b8" }}>
            <span>第 1 frames</span>
            <span>— 阈值 50% —</span>
            <span>Frame {result.frame_probs.length}</span>
          </div>
        </div>
      )}

      {/* Actions */}
      <div style={{ display: "flex", gap: 12 }}>
        <button
          onClick={onViewReport}
          style={{
            flex: 1,
            padding: "14px 0",
            fontSize: 15,
            fontWeight: 600,
            border: "none",
            borderRadius: 10,
            cursor: "pointer",
            background: "#3b82f6",
            color: "#fff",
          }}
        >
          查看完整报告
        </button>
        <button
          onClick={onReset}
          style={{
            flex: 1,
            padding: "14px 0",
            fontSize: 15,
            fontWeight: 600,
            border: "1px solid #e2e8f0",
            borderRadius: 10,
            cursor: "pointer",
            background: "#fff",
            color: "#475569",
          }}
        >
          分析下一个
        </button>
      </div>
    </div>
  );
}