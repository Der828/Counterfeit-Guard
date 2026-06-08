import type { View } from "../App";

interface Props {
  currentView: View;
  onChange: (v: View) => void;
  historyCount?: number;
}

const navItems: { view: View; label: string; icon: string }[] = [
  { view: "upload", label: "New Analysis", icon: "+" },
  { view: "history", label: "History", icon: "☰" },
];

export default function Sidebar({ currentView, onChange, historyCount }: Props) {
  return (
    <div style={{
      width: 200, height: "100vh", background: "#1e293b",
      display: "flex", flexDirection: "column",
      flexShrink: 0, userSelect: "none",
    }}>
      {/* Logo */}
      <div style={{ padding: "20px 20px 28px" }}>
        <div style={{ fontSize: 16, fontWeight: 700, color: "#fff", letterSpacing: -0.3 }}>
          Counterfeit
        </div>
        <div style={{ fontSize: 16, fontWeight: 700, color: "#3b82f6", letterSpacing: -0.3 }}>
          Guard
        </div>
      </div>

      {/* Nav items */}
      {navItems.map(({ view, label, icon }) => {
        const active = currentView === view || (currentView === "result" && view === "upload");
        return (
          <button
            key={view}
            onClick={() => onChange(view)}
            style={{
              display: "flex", alignItems: "center", gap: 10,
              width: "100%", padding: "12px 20px",
              border: "none", background: active ? "rgba(59,130,246,0.15)" : "transparent",
              color: active ? "#fff" : "#94a3b8",
              fontSize: 13, fontWeight: active ? 600 : 400,
              cursor: "pointer", textAlign: "left",
              transition: "all 0.15s",
              borderLeft: active ? "3px solid #3b82f6" : "3px solid transparent",
            }}
          >
            <span style={{
              display: "inline-flex", alignItems: "center", justifyContent: "center",
              width: 22, height: 22, borderRadius: 6,
              background: active ? "#3b82f6" : "rgba(148,163,184,0.15)",
              fontSize: 12, fontWeight: 700,
            }}>
              {icon}
            </span>
            {label}
            {view === "history" && historyCount !== undefined && historyCount > 0 && (
              <span style={{
                marginLeft: "auto", fontSize: 11, fontWeight: 600,
                background: "#334155", color: "#94a3b8",
                padding: "2px 8px", borderRadius: 10,
              }}>
                {historyCount}
              </span>
            )}
          </button>
        );
      })}

      {/* Footer */}
      <div style={{ marginTop: "auto", padding: "16px 20px" }}>
        <div style={{ fontSize: 10, color: "#475569" }}>
          v1.0.0 · Counterfeit Guard
        </div>
      </div>
    </div>
  );
}
