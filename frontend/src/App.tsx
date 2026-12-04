import { FormEvent, useEffect, useRef, useState } from "react";
import { api, ChatResponse, DocumentInfo, Health, Mode, Source } from "./api";

type Message =
  | { role: "user"; text: string }
  | { role: "assistant"; response: ChatResponse }
  | { role: "error"; text: string };

const EXAMPLES = [
  "How many vacation days do employees get?",
  "Can I use SMS codes for MFA?",
  "Does the Glide S2 support 5 GHz Wi-Fi?",
  "What is the return window for online orders?",
];

/** Render "[1]" markers in an answer as clickable citation chips. */
function AnswerText({ text, onCite }: { text: string; onCite: (n: number) => void }) {
  const parts = text.split(/(\[\d+\])/g);
  return (
    <p className="answer">
      {parts.map((part, i) => {
        const m = part.match(/^\[(\d+)\]$/);
        return m ? (
          <button key={i} className="cite" onClick={() => onCite(Number(m[1]))} title={`Show source ${m[1]}`}>
            {m[1]}
          </button>
        ) : (
          <span key={i}>{part}</span>
        );
      })}
    </p>
  );
}

function Sources({ sources, active, onSelect }: { sources: Source[]; active: number | null; onSelect: (n: number) => void }) {
  if (!sources.length) return null;
  return (
    <details className="sources" open={active !== null}>
      <summary>
        {sources.length} sources · {sources.filter((s) => s.cited).length} cited
      </summary>
      <ol>
        {sources.map((s) => (
          <li key={s.n} className={`${s.cited ? "cited" : ""} ${active === s.n ? "active" : ""}`} onClick={() => onSelect(s.n)}>
            <div className="source-head">
              <span className="badge">{s.n}</span>
              <strong>{s.doc_name}</strong>
              {s.page && <span className="muted"> · p. {s.page}</span>}
              <span className="muted score">score {s.score.toFixed(3)}</span>
            </div>
            <p className="source-text">{s.text}</p>
          </li>
        ))}
      </ol>
    </details>
  );
}

function AssistantMessage({ response }: { response: ChatResponse }) {
  const [active, setActive] = useState<number | null>(null);
  return (
    <div className="msg assistant">
      <AnswerText text={response.answer} onCite={setActive} />
      <Sources sources={response.sources} active={active} onSelect={setActive} />
      <div className="meta">
        {response.model} · {response.mode} retrieval
      </div>
    </div>
  );
}

export default function App() {
  const [health, setHealth] = useState<Health | null>(null);
  const [docs, setDocs] = useState<DocumentInfo[]>([]);
  const [messages, setMessages] = useState<Message[]>([]);
  const [question, setQuestion] = useState("");
  const [mode, setMode] = useState<Mode>("hybrid");
  const [topK, setTopK] = useState(5);
  const [busy, setBusy] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const bottom = useRef<HTMLDivElement>(null);
  const fileInput = useRef<HTMLInputElement>(null);

  const refreshDocs = () => api.listDocuments().then(setDocs).catch((e) => setNotice(e.message));

  useEffect(() => {
    api.health().then(setHealth).catch(() => setNotice("Cannot reach the API. Is the backend running on port 8000?"));
    refreshDocs();
  }, []);

  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages, busy]);

  async function ask(q: string) {
    if (!q.trim() || busy) return;
    setMessages((m) => [...m, { role: "user", text: q }]);
    setQuestion("");
    setBusy(true);
    try {
      const response = await api.chat(q, mode, topK);
      setMessages((m) => [...m, { role: "assistant", response }]);
    } catch (e) {
      setMessages((m) => [...m, { role: "error", text: (e as Error).message }]);
    } finally {
      setBusy(false);
    }
  }

  async function upload(files: FileList | null) {
    if (!files?.length) return;
    setUploading(true);
    setNotice(null);
    try {
      for (const file of Array.from(files)) await api.upload(file);
      await refreshDocs();
    } catch (e) {
      setNotice((e as Error).message);
    } finally {
      setUploading(false);
      if (fileInput.current) fileInput.current.value = "";
    }
  }

  async function remove(doc: DocumentInfo) {
    if (!confirm(`Remove "${doc.name}" from the index?`)) return;
    await api.deleteDocument(doc.id).catch((e) => setNotice(e.message));
    refreshDocs();
  }

  const onSubmit = (e: FormEvent) => {
    e.preventDefault();
    ask(question);
  };

  return (
    <div className="layout">
      <aside className="sidebar">
        <h1>RAG Assistant</h1>
        {health && (
          <p className="muted small">
            {health.llm} · {health.embeddings} embeddings · {health.store} store
          </p>
        )}

        <div className="section-title">
          <span>Documents ({docs.length})</span>
        </div>
        <ul className="docs">
          {docs.map((d) => (
            <li key={d.id}>
              <div>
                <div className="doc-name">{d.name}</div>
                <div className="muted small">{d.n_chunks} chunks</div>
              </div>
              <button className="icon" onClick={() => remove(d)} aria-label={`Remove ${d.name}`}>
                ×
              </button>
            </li>
          ))}
        </ul>
        <button className="secondary" onClick={() => fileInput.current?.click()} disabled={uploading}>
          {uploading ? "Indexing…" : "Upload PDF / Markdown / TXT"}
        </button>
        <input ref={fileInput} type="file" accept=".pdf,.md,.markdown,.txt" multiple hidden onChange={(e) => upload(e.target.files)} />

        <div className="section-title">Retrieval</div>
        <label className="field">
          Mode
          <select value={mode} onChange={(e) => setMode(e.target.value as Mode)}>
            <option value="hybrid">Hybrid (vector + keyword, RRF)</option>
            <option value="vector">Vector only</option>
            <option value="keyword">Keyword only</option>
          </select>
        </label>
        <label className="field">
          Top-k sources: {topK}
          <input type="range" min={1} max={10} value={topK} onChange={(e) => setTopK(Number(e.target.value))} />
        </label>
        {notice && <p className="notice">{notice}</p>}
      </aside>

      <main className="chat">
        <div className="messages">
          {messages.length === 0 && (
            <div className="empty">
              <h2>Ask your documents anything</h2>
              <p className="muted">Answers cite their sources. Click a number to see the exact passage.</p>
              <div className="examples">
                {EXAMPLES.map((ex) => (
                  <button key={ex} className="example" onClick={() => ask(ex)}>
                    {ex}
                  </button>
                ))}
              </div>
            </div>
          )}
          {messages.map((m, i) =>
            m.role === "assistant" ? (
              <AssistantMessage key={i} response={m.response} />
            ) : (
              <div key={i} className={`msg ${m.role}`}>
                {m.text}
              </div>
            ),
          )}
          {busy && <div className="msg assistant typing">Searching documents…</div>}
          <div ref={bottom} />
        </div>
        <form className="composer" onSubmit={onSubmit}>
          <input
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Ask a question about your documents…"
            maxLength={2000}
            autoFocus
          />
          <button type="submit" disabled={busy || !question.trim()}>
            Ask
          </button>
        </form>
      </main>
    </div>
  );
}
