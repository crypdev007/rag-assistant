export type Mode = "hybrid" | "vector" | "keyword";

export interface DocumentInfo {
  id: string;
  name: string;
  n_chunks: number;
  created_at: string;
}

export interface Source {
  n: number;
  doc_id: string;
  doc_name: string;
  page: number | null;
  text: string;
  score: number;
  cited: boolean;
}

export interface ChatResponse {
  answer: string;
  sources: Source[];
  model: string;
  mode: Mode;
}

export interface Health {
  status: string;
  store: string;
  llm: string;
  embeddings: string;
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`/api${path}`, init);
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    const detail = typeof body.detail === "string" ? body.detail : res.statusText;
    throw new Error(detail || `Request failed (${res.status})`);
  }
  return (res.status === 204 ? undefined : await res.json()) as T;
}

export const api = {
  health: () => request<Health>("/health"),
  listDocuments: () => request<DocumentInfo[]>("/documents"),
  deleteDocument: (id: string) => request<void>(`/documents/${id}`, { method: "DELETE" }),
  upload: (file: File) => {
    const form = new FormData();
    form.append("file", file);
    return request<DocumentInfo>("/documents", { method: "POST", body: form });
  },
  chat: (question: string, mode: Mode, top_k: number) =>
    request<ChatResponse>("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, mode, top_k }),
    }),
};
