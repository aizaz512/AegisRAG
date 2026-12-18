import { useEffect, useMemo, useState } from "react";
import type { FormEvent } from "react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import {
  AegisApi,
  ApiError,
  type AskResponse,
  type DocumentSummary,
  type HealthResponse,
  type SearchResponse,
  type UploadResponse,
} from "./api";

type View = "ask" | "library" | "search";
type AnswerMode = "standard" | "graph" | "chat";
type RetrievalMode = "dense" | "hybrid" | "reranked";
type Message = {
  id: string;
  role: "user" | "assistant";
  content: string;
  response?: AskResponse;
  error?: boolean;
};

const defaultUrl = import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000";

function errorText(error: unknown): string {
  if (error instanceof ApiError) {
    if (error.status === 401) return "Access denied. Check the Bearer token in API settings.";
    return error.detail;
  }
  return error instanceof Error ? error.message : "Unexpected error.";
}

function App() {
  const [view, setView] = useState<View>("ask");
  const [answerMode, setAnswerMode] = useState<AnswerMode>("chat");
  const [retrievalMode, setRetrievalMode] = useState<RetrievalMode>("hybrid");
  const [apiUrl, setApiUrl] = useState(defaultUrl);
  const [token, setToken] = useState("");
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [online, setOnline] = useState(false);
  const [healthLoading, setHealthLoading] = useState(true);
  const [docs, setDocs] = useState<DocumentSummary[]>([]);
  const [totalDocs, setTotalDocs] = useState<number | null>(null);
  const [loadingDocs, setLoadingDocs] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadResult, setUploadResult] = useState<UploadResponse | null>(null);
  const [uploadError, setUploadError] = useState("");
  const [question, setQuestion] = useState("");
  const [messages, setMessages] = useState<Message[]>([]);
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [asking, setAsking] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const [searchData, setSearchData] = useState<SearchResponse | null>(null);
  const [searching, setSearching] = useState(false);
  const [searchError, setSearchError] = useState("");
  const [notice, setNotice] = useState("");

  const api = useMemo(() => new AegisApi(apiUrl, token), [apiUrl, token]);
  const authenticated = token.trim().length > 0;

  useEffect(() => {
    let active = true;
    setHealthLoading(true);
    new AegisApi(apiUrl, "").health()
      .then((data) => {
        if (!active) return;
        setHealth(data);
        setOnline(data.status === "ok");
      })
      .catch(() => {
        if (active) {
          setHealth(null);
          setOnline(false);
        }
      })
      .finally(() => { if (active) setHealthLoading(false); });
    return () => { active = false; };
  }, [apiUrl]);

  useEffect(() => {
    if (!authenticated || view !== "library") return;
    setLoadingDocs(true);
    api.documents()
      .then((data) => {
        setDocs(data.documents || []);
        setTotalDocs(data.total_documents ?? data.documents.length);
      })
      .catch((error) => setNotice(errorText(error)))
      .finally(() => setLoadingDocs(false));
  }, [api, authenticated, view]);

  const refreshDocs = async () => {
    if (!authenticated) {
      setNotice("Enter your API Bearer token in API settings to view your documents.");
      return;
    }
    setLoadingDocs(true);
    try {
      const data = await api.documents();
      setDocs(data.documents || []);
      setTotalDocs(data.total_documents ?? data.documents.length);
      setNotice("");
    } catch (error) {
      setNotice(errorText(error));
    } finally {
      setLoadingDocs(false);
    }
  };

  const handleUpload = async (file?: File) => {
    if (!file) return;
    setUploadResult(null);
    setUploadError("");
    if (!authenticated) {
      setUploadError("Enter your API Bearer token in API settings before uploading.");
      setSettingsOpen(true);
      return;
    }
    setUploading(true);
    try {
      const result = await api.upload(file);
      setUploadResult(result);
      await refreshDocs();
    } catch (error) {
      setUploadError(errorText(error));
    } finally {
      setUploading(false);
    }
  };

  const submitQuestion = async (event: FormEvent) => {
    event.preventDefault();
    const value = question.trim();
    if (value.length < 3 || asking) return;
    if (!authenticated) {
      setSettingsOpen(true);
      setNotice("Enter your API Bearer token before asking questions.");
      return;
    }
    setQuestion("");
    setNotice("");
    setMessages((current) => [...current, {
      id: "u-" + Date.now(),
      role: "user",
      content: value,
    }]);
    setAsking(true);
    try {
      const response = await api.ask(answerMode, value, conversationId);
      if (answerMode === "chat" && response.conversation_id) {
        setConversationId(response.conversation_id);
      }
      setMessages((current) => [...current, {
        id: "a-" + Date.now(),
        role: "assistant",
        content: response.answer,
        response,
      }]);
    } catch (error) {
      setMessages((current) => [...current, {
        id: "e-" + Date.now(),
        role: "assistant",
        content: errorText(error),
        error: true,
      }]);
    } finally {
      setAsking(false);
    }
  };

  const runSearch = async (event: FormEvent) => {
    event.preventDefault();
    const value = searchQuery.trim();
    if (value.length < 3 || searching) return;
    if (!authenticated) {
      setSettingsOpen(true);
      setSearchError("Enter your API Bearer token before searching.");
      return;
    }
    setSearching(true);
    setSearchError("");
    setSearchData(null);
    try {
      setSearchData(await api.search(retrievalMode, value));
    } catch (error) {
      setSearchError(errorText(error));
    } finally {
      setSearching(false);
    }
  };

  const newConversation = () => {
    setConversationId(null);
    setMessages([]);
    setQuestion("");
    setNotice("");
  };

  const heading = view === "ask"
    ? "Ask documents"
    : view === "library"
      ? "Knowledge library"
      : "Retrieval explorer";

  return (
    <div className="shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">✧</div>
          <div><strong>Aegis<span>RAG</span></strong><small>DOCUMENT INTELLIGENCE</small></div>
        </div>
        <div className="nav-caption">WORKSPACE</div>
        <nav>
          <button className={view === "ask" ? "nav active" : "nav"} onClick={() => setView("ask")}><span>◈</span> Ask documents <small>01</small></button>
          <button className={view === "library" ? "nav active" : "nav"} onClick={() => setView("library")}><span>▤</span> Knowledge library <small>02</small></button>
          <button className={view === "search" ? "nav active" : "nav"} onClick={() => setView("search")}><span>⌕</span> Retrieval explorer <small>03</small></button>
        </nav>
        <div className="side-rule" />
        <div className="nav-caption row-caption"><span>YOUR SOURCES</span><button onClick={() => void refreshDocs()}>↻</button></div>
        <div className="source-summary">
          <span className="source-symbol">▤</span>
          <div><strong>{totalDocs === null ? "Document library" : totalDocs + " indexed documents"}</strong><small>{authenticated ? "Connected workspace" : "Token required to view"}</small></div>
        </div>
        <div className="side-bottom">
          <div className={online ? "status-led online" : "status-led"} />
          <div className="status-copy"><strong>{healthLoading ? "Checking API" : online ? "API connected" : "API unavailable"}</strong><small>{health ? health.app + " · v" + health.version : "Local backend"}</small></div>
          <button className="settings-icon" onClick={() => setSettingsOpen((open) => !open)} aria-label="API settings">⚙</button>
        </div>
      </aside>

      <main className="main">
        <header className="topbar">
          <div className="breadcrumb">Workspace <span>/</span> <strong>{heading}</strong></div>
          <div className="top-actions">
            <span className={online ? "api-badge online" : "api-badge"}><i />{healthLoading ? "Connecting" : online ? "Backend online" : "Backend offline"}</span>
            <button className="button button-ghost" onClick={() => setSettingsOpen((open) => !open)}>⚙ API settings</button>
          </div>
        </header>

        {settingsOpen && (
          <section className="settings-panel">
            <div className="panel-heading"><div><span className="eyebrow">CONNECTION</span><h3>Connect your AegisRAG API</h3></div><button className="close-button" onClick={() => setSettingsOpen(false)}>×</button></div>
            <div className="settings-grid">
              <label>API base URL<input value={apiUrl} onChange={(event) => setApiUrl(event.target.value)} placeholder="http://127.0.0.1:8000" /></label>
              <label>Shared API Bearer token<input type="password" value={token} onChange={(event) => setToken(event.target.value)} placeholder="Paste AEGIS_API_TOKEN" autoComplete="off" /></label>
            </div>
            <div className="settings-note"><span>The token remains in page memory only. Never enter your Google Gemini API key here.</span><button className="button button-primary" onClick={() => { setSettingsOpen(false); void refreshDocs(); }}>Test access ↗</button></div>
          </section>
        )}

        {notice && <div className="notice">{notice}<button onClick={() => setNotice("")}>Dismiss</button></div>}

        {view === "ask" && (
          <section className="content">
            <div className="hero">
              <div><span className="eyebrow">◦ EVIDENCE-GROUNDED AI</span><h1>Your knowledge,<br /><em>within reach.</em></h1><p>Ask questions across your uploaded documents. Every response is grounded in retrieved evidence and linked to its source.</p></div>
              <div className="hero-art" aria-hidden="true"><div className="halo halo-a" /><div className="halo halo-b" /><div className="hero-glyph">✧</div><i /><b /></div>
            </div>

            <div className="workflow-panel">
              <div className="panel-label">RESPONSE WORKFLOW</div>
              <div className="mode-grid">
                {([
                  ["standard", "Standard RAG", "Sequential retrieval, generation and citation checks."],
                  ["graph", "Graph RAG", "LangGraph with claim and question-coverage verification."],
                  ["chat", "Graph Chat", "Persistent follow-up conversation using SQLite checkpoints."],
                ] as const).map(([mode, title, description]) => (
                  <button key={mode} className={answerMode === mode ? "mode-card selected" : "mode-card"} onClick={() => { setAnswerMode(mode); setConversationId(null); }}>
                    <strong>{title}</strong><small>{description}</small>
                  </button>
                ))}
              </div>
              {answerMode === "chat" && conversationId && <div className="thread-id">THREAD <code>{conversationId}</code><button onClick={newConversation}>New conversation</button></div>}
            </div>

            {messages.length === 0 ? (
              <div className="composer-card">
                <div className="composer-head"><span>✧ &nbsp; ASK YOUR KNOWLEDGE BASE</span><small>Cited answers from your documents</small></div>
                <form onSubmit={submitQuestion}>
                  <textarea value={question} onChange={(event) => setQuestion(event.target.value)} placeholder="Ask a question about your uploaded documents…" rows={3} maxLength={2000} />
                  <div className="composer-foot"><span>Be specific for more precise retrieval.</span><button className="button button-primary" type="submit" disabled={asking || question.trim().length < 3}>{asking ? "Thinking…" : "Ask Aegis →"}</button></div>
                </form>
              </div>
            ) : (
              <div className="conversation">
                <div className="conversation-head"><div><span className="eyebrow">YOUR SESSION</span><h2>Document conversation</h2></div><button className="button button-ghost" onClick={newConversation}>＋ New conversation</button></div>
                <div className="messages">
                  {messages.map((message) => (
                    <article className={"message " + message.role} key={message.id}>
                      <div className="avatar">{message.role === "user" ? "U" : "✧"}</div>
                      <div className="message-main">
                        <div className="message-title">{message.role === "user" ? "You" : "AegisRAG"}{message.response && <small>{message.response.retrieval_method}</small>}</div>
                        <div className={message.error ? "markdown error-copy" : "markdown"}>
                          {message.role === "assistant" ? <ReactMarkdown remarkPlugins={[remarkGfm]}>{message.content}</ReactMarkdown> : <p>{message.content}</p>}
                        </div>
                        {message.response && <div className="answer-details">
                          <div className="answer-stats"><span>{message.response.retrieved_count} passages</span><span>{message.response.candidate_count} candidates</span><span>{message.response.generation_used ? "Gemini used" : "No generation"}</span></div>
                          <div className="source-chips">{message.response.sources.map((source) => <div className="source-chip" key={source.source_id}><b>{source.source_id}</b><span>{source.source}</span><small>{source.page ? "Page " + source.page : "Page —"} · Chunk {source.chunk_index ?? "—"}</small></div>)}</div>
                        </div>}
                      </div>
                    </article>
                  ))}
                  {asking && <div className="thinking"><span className="spinner" /> Retrieving evidence and preparing your answer…</div>}
                </div>
                <form className="followup" onSubmit={submitQuestion}>
                  <textarea value={question} onChange={(event) => setQuestion(event.target.value)} placeholder="Ask a follow-up question…" rows={2} maxLength={2000} />
                  <div><small>Follow-up questions use the current response workflow.</small><button className="button button-primary" disabled={asking || question.trim().length < 3}>Send →</button></div>
                </form>
              </div>
            )}

            {messages.length === 0 && <div className="suggestions">
              <button onClick={() => setQuestion("Summarize the main ideas in my uploaded documents.")}><small>01 / SUMMARIZE</small><strong>Summarize a document</strong><span>Key points with source references.</span></button>
              <button onClick={() => setQuestion("List the important steps and explain each one.")}><small>02 / EXTRACT</small><strong>Extract a process</strong><span>Preserve individual steps and details.</span></button>
              <button onClick={() => setQuestion("What information is missing from the uploaded documents?")}><small>03 / INVESTIGATE</small><strong>Find missing evidence</strong><span>Know when the source is insufficient.</span></button>
            </div>}
            <div className="disclaimer">◈ &nbsp; AegisRAG validates source references. Review cited passages for high-stakes decisions.</div>
          </section>
        )}

        {view === "library" && (
          <section className="content inner-page">
            <div className="section-heading"><div><span className="eyebrow">KNOWLEDGE MANAGEMENT</span><h1>Knowledge library</h1><p>Upload and manage the documents AegisRAG can search.</p></div><button className="button button-ghost" onClick={() => void refreshDocs()}>↻ Refresh library</button></div>
            <div className="upload-panel">
              <div className="upload-symbol">↑</div><div className="upload-copy"><h3>Add documents to your knowledge base</h3><p>PDF, DOCX, TXT and Markdown · Maximum upload size 20 MB.</p><small>Files are processed and indexed by your connected backend.</small></div>
              <label className="button button-primary upload-button">{uploading ? "Indexing…" : "＋ Choose file"}<input type="file" accept=".pdf,.docx,.txt,.md" disabled={uploading} onChange={(event) => { const file = event.target.files?.[0]; void handleUpload(file); event.currentTarget.value = ""; }} /></label>
            </div>
            {uploadResult && <div className="success-note"><b>✓ {uploadResult.filename} indexed successfully</b><span>{uploadResult.chunks_created} chunks created · {uploadResult.pages_read ?? "—"} pages extracted · ID {uploadResult.document_id}</span></div>}
            {uploadError && <div className="error-note">{uploadError}</div>}
            <div className="data-panel">
              <div className="data-head"><div><h2>Indexed documents</h2><p>{totalDocs ?? docs.length} documents in this workspace</p></div><small>{docs.length} RECORDS</small></div>
              {!authenticated ? <div className="empty"><h3>Authentication required</h3><p>Connect using your AegisRAG API token to list documents.</p><button className="button button-primary" onClick={() => setSettingsOpen(true)}>Open API settings</button></div>
                : loadingDocs ? <div className="empty">Loading documents…</div>
                  : docs.length === 0 ? <div className="empty"><h3>Your library is empty</h3><p>Upload a document to create your searchable knowledge base.</p></div>
                    : <div className="table-scroll"><table><thead><tr><th>DOCUMENT</th><th>CHUNKS</th><th>DOCUMENT ID</th><th>STATUS</th></tr></thead><tbody>{docs.map((doc) => <tr key={doc.document_id}><td><b>▤ &nbsp;{doc.source}</b></td><td>{doc.chunk_count}</td><td><code>{doc.document_id}</code></td><td><span className="indexed">● Indexed</span></td></tr>)}</tbody></table></div>}
            </div>
          </section>
        )}

        {view === "search" && (
          <section className="content inner-page">
            <div className="section-heading"><div><span className="eyebrow">RETRIEVAL DIAGNOSTICS</span><h1>Retrieval explorer</h1><p>Inspect which passages are returned before answer generation.</p></div></div>
            <div className="search-panel">
              <div className="retrieval-tabs">
                {([
                  ["dense", "Dense search"],
                  ["hybrid", "Hybrid + RRF"],
                  ["reranked", "Cross-Encoder"],
                ] as const).map(([mode, label]) => <button key={mode} className={retrievalMode === mode ? "chosen" : ""} onClick={() => { setRetrievalMode(mode); setSearchData(null); }}>{label}</button>)}
              </div>
              <form className="search-form" onSubmit={runSearch}><span>⌕</span><input value={searchQuery} onChange={(event) => setSearchQuery(event.target.value)} placeholder="Search your indexed knowledge…" maxLength={2000} /><button className="button button-primary" disabled={searching || searchQuery.trim().length < 3}>{searching ? "Searching…" : "Run search →"}</button></form>
              <p className="search-help">{retrievalMode === "dense" ? "Vector similarity using the configured Sentence Transformer." : retrievalMode === "hybrid" ? "Dense search and BM25 keyword rankings combined using Reciprocal Rank Fusion." : "Hybrid candidates reranked with the configured Cross-Encoder."}</p>
            </div>
            {searchError && <div className="error-note">{searchError}</div>}
            {searchData && <div className="data-panel"><div className="data-head"><div><h2>Retrieved passages</h2><p>{searchData.result_count} results for “{searchData.query}”</p></div><small>{retrievalMode.toUpperCase()}</small></div>
              {searchData.results.map((result, index) => <article className="retrieval-card" key={result.document_id + "-" + result.chunk_index + "-" + index}><div className="rank">{String(index + 1).padStart(2, "0")}</div><div><div className="result-title"><b>{result.source}</b><span>Page {result.page ?? "—"} · Chunk {result.chunk_index ?? "—"}</span></div><p>{result.content}</p><div className="scores">{result.dense_rank != null && <span>Dense <b>{result.dense_rank}</b></span>}{result.bm25_rank != null && <span>BM25 <b>{result.bm25_rank}</b></span>}{result.rrf_score != null && <span>RRF <b>{result.rrf_score.toFixed(5)}</b></span>}{result.rerank_score != null && <span>Rerank <b>{result.rerank_score.toFixed(4)}</b></span>}{result.distance != null && <span>Distance <b>{result.distance.toFixed(4)}</b></span>}</div></div></article>)}
            </div>}
            {!searchData && !searching && !searchError && <div className="empty search-empty"><h3>Inspect retrieval, not just answers</h3><p>Run the same query with dense, hybrid, and reranked search to compare which passages are selected and how their ranking changes.</p></div>}
          </section>
        )}

        <footer className="footer"><span>AEGISRAG <b>v0.6.0</b></span><span>Evidence first. Answers second.</span><a href="https://github.com/aizaz512/AegisRAG" target="_blank" rel="noreferrer">GitHub ↗</a></footer>
      </main>
    </div>
  );
}

export default App;
