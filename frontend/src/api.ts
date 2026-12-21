export interface HealthResponse {
  status: string;
  app: string;
  version: string;
  embedding_model: string;
  vector_store: string;
}
export interface DocumentSummary {
  document_id: string;
  source: string;
  chunk_count: number;
  extra?: Record<string, unknown>;
}
export interface DocumentListResponse {
  documents: DocumentSummary[];
  total_documents: number;
}
export interface UploadResponse {
  status: string;
  document_id: string;
  filename: string;
  chunks_created: number;
  pages_read: number | null;
  message: string;
}
export interface RAGSource {
  source_id: string;
  source: string;
  page: number | null;
  chunk_index: number | null;
  document_id: string | null;
  rerank_score?: number | null;
  rerank_rank: number;
}
export interface AskResponse {
  query: string;
  answer: string;
  sources: RAGSource[];
  candidate_count: number;
  retrieved_count: number;
  retrieval_method: string;
  reranker_model: string;
  generation_used: boolean;
  conversation_id?: string;
}
export interface SearchResult {
  content: string;
  source: string;
  page: number | null;
  chunk_index: number | null;
  document_id: string | null;
  dense_rank?: number | null;
  bm25_rank?: number | null;
  dense_distance?: number | null;
  bm25_score?: number | null;
  rrf_score?: number | null;
  rerank_score?: number | null;
  rerank_rank?: number | null;
  distance?: number | null;
}
export interface SearchResponse {
  query: string;
  results: SearchResult[];
  result_count: number;
}

export class ApiError extends Error {
  public readonly status: number;
  public readonly detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

async function readResponse<T>(response: Response): Promise<T> {
  const text = await response.text();
  let body: unknown = null;
  if (text) {
    try { body = JSON.parse(text); } catch { body = text; }
  }
  if (!response.ok) {
    const detail =
      body && typeof body === "object" && "detail" in body
        ? String((body as { detail: unknown }).detail)
        : typeof body === "string" && body
          ? body
          : response.statusText || "API request failed";
    throw new ApiError(response.status, detail);
  }
  return body as T;
}

export function normalizeApiBaseUrl(baseUrl: string): string {
  const value = baseUrl.trim();
  if (!value) {
    throw new Error("Enter an API base URL.");
  }

  let parsed: URL;
  try {
    parsed = new URL(value);
  } catch {
    throw new Error("Enter a valid absolute API URL, including https://.");
  }

  if (parsed.protocol !== "https:" && parsed.protocol !== "http:") {
    throw new Error("The API URL must use HTTPS.");
  }
  if (parsed.username || parsed.password || parsed.search || parsed.hash) {
    throw new Error("The API URL cannot contain credentials, a query string, or a fragment.");
  }

  const hostname = parsed.hostname.toLowerCase();
  const isLoopback = hostname === "localhost"
    || hostname === "127.0.0.1"
    || hostname === "[::1]";

  if (parsed.protocol === "http:" && !isLoopback) {
    throw new Error("Use HTTPS for remote API servers. HTTP is allowed only for localhost.");
  }

  return parsed.toString().replace(/\/+$/, "");
}

export class AegisApi {
  private readonly base: string;
  private readonly token: string;

  constructor(baseUrl: string, token: string) {
    this.base = normalizeApiBaseUrl(baseUrl);
    this.token = token;
  }

  private async request<T>(path: string, init: RequestInit = {}): Promise<T> {
    const headers = new Headers(init.headers);
    headers.set("Accept", "application/json");
    if (import.meta.env.VITE_NGROK_SKIP_BROWSER_WARNING === "true") {
      // ngrok Free shows an HTML interstitial on browser GET requests unless
      // the client sends this header. The backend CORS allowlist accepts it.
      headers.set("ngrok-skip-browser-warning", "true");
    }
    if (this.token.trim()) headers.set("Authorization", "Bearer " + this.token.trim());
    if (init.body && !(init.body instanceof FormData)) headers.set("Content-Type", "application/json");

    let response: Response;
    try {
      response = await fetch(this.base + path, { ...init, headers });
    } catch (error) {
      const message = error instanceof Error ? error.message : "Network error";
      throw new Error("Cannot reach the API. Check its URL, server status and CORS settings. " + message);
    }
    return readResponse<T>(response);
  }

  health() {
    return this.request<HealthResponse>("/api/v1/health");
  }
  documents() {
    return this.request<DocumentListResponse>("/api/v1/documents");
  }
  deleteDocument(documentId: string) {
    return this.request<{ status: string; document_id: string }>(
      "/api/v1/documents/" + encodeURIComponent(documentId),
      { method: "DELETE" },
    );
  }
  upload(file: File) {
    const data = new FormData();
    data.append("file", file);
    return this.request<UploadResponse>("/api/v1/documents/upload", { method: "POST", body: data });
  }
  ask(mode: "standard" | "graph" | "chat", query: string, conversationId: string | null) {
    const path = mode === "standard"
      ? "/api/v1/ask"
      : mode === "graph"
        ? "/api/v1/graph-ask"
        : "/api/v1/graph-chat";
    const payload: Record<string, unknown> = {
      query,
      top_k: 5,
      candidate_k: 20,
      rank_constant: 60,
      batch_size: 4,
      max_context_chars: 12000,
    };
    if (mode === "chat" && conversationId) payload.conversation_id = conversationId;
    return this.request<AskResponse>(path, { method: "POST", body: JSON.stringify(payload) });
  }
  search(mode: "dense" | "hybrid" | "reranked", query: string) {
    const path = mode === "dense"
      ? "/api/v1/search"
      : mode === "hybrid"
        ? "/api/v1/hybrid-search"
        : "/api/v1/reranked-search";
    const payload: Record<string, unknown> = { query, top_k: 5 };
    if (mode !== "dense") {
      payload.candidate_k = 20;
      payload.rank_constant = 60;
    }
    if (mode === "reranked") payload.batch_size = 4;
    return this.request<SearchResponse>(path, { method: "POST", body: JSON.stringify(payload) });
  }
}
