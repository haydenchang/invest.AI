"use client";

import { useMemo, useState } from "react";

type ChatMsg = { role: "user" | "assistant"; content: string };
type ChatResp =
  | { mode: "clarify"; answer: string; sources: any[] }
  | { mode: "learn" | "analyze"; answer: string; sources: any[]; store_used: string }
  | { mode: "value"; ticker?: string; valuation?: string; comparison?: string; sources?: any[] }
  | any;

export default function Home() {
  const apiBase = process.env.NEXT_PUBLIC_API_BASE_URL || "http://127.0.0.1:8000";

  const [messages, setMessages] = useState<ChatMsg[]>([
    { role: "assistant", content: "Ask me about Buffett/Munger/Lynch, company filings, or valuation (TSLA/PLTR/MSFT/GOOGL/AMD)." },
  ]);
  const [input, setInput] = useState("");
  const [loading, setLoading] = useState(false);

  const canSend = useMemo(() => input.trim().length > 0 && !loading, [input, loading]);

  async function send() {
    const text = input.trim();
    if (!text) return;

    setMessages((m) => [...m, { role: "user", content: text }]);
    setInput("");
    setLoading(true);

    try {
      const r = await fetch(`${apiBase}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message: text, top_k: 5 }),
      });

      const data: ChatResp = await r.json();

      // normalize assistant text for display
      let assistantText = "";
      if (data.mode === "value") {
        assistantText = data.valuation || data.comparison || "(No valuation text returned)";
      } else {
        assistantText = data.answer || "(No answer returned)";
      }

      // optionally append a compact “sources count”
      if (data.sources && Array.isArray(data.sources) && data.sources.length > 0) {
        assistantText += `\n\nSources: ${data.sources.length}`;
      }

      setMessages((m) => [...m, { role: "assistant", content: assistantText }]);
    } catch (e: any) {
      setMessages((m) => [...m, { role: "assistant", content: `Error: ${e?.message || e}` }]);
    } finally {
      setLoading(false);
    }
  }

  return (
    <main style={{ maxWidth: 900, margin: "0 auto", padding: 24, fontFamily: "system-ui, sans-serif" }}>
      <h1 style={{ fontSize: 22, marginBottom: 12 }}>Investor RAG Chat</h1>

      <div style={{ border: "1px solid #ddd", borderRadius: 10, padding: 12, minHeight: 520 }}>
        {messages.map((m, i) => (
          <div key={i} style={{ margin: "10px 0", display: "flex", justifyContent: m.role === "user" ? "flex-end" : "flex-start" }}>
            <div
              style={{
                maxWidth: "80%",
                whiteSpace: "pre-wrap",
                padding: "10px 12px",
                borderRadius: 10,
                background: m.role === "user" ? "#111" : "#f3f3f3",
                color: m.role === "user" ? "#fff" : "#111",
              }}
            >
              {m.content}
            </div>
          </div>
        ))}
      </div>

      <div style={{ display: "flex", gap: 10, marginTop: 12 }}>
        <input
          value={input}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter") send();
          }}
          placeholder="Ask a question..."
          style={{ flex: 1, padding: 12, borderRadius: 10, border: "1px solid #ddd" }}
        />
        <button
          onClick={send}
          disabled={!canSend}
          style={{
            padding: "12px 16px",
            borderRadius: 10,
            border: "1px solid #ddd",
            background: canSend ? "#fff" : "#f7f7f7",
            cursor: canSend ? "pointer" : "not-allowed",
          }}
        >
          {loading ? "..." : "Send"}
        </button>
      </div>
    </main>
  );
}
