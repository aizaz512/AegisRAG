import { useEffect, useMemo, useRef, useState } from "react";
import type { DragEvent, FormEvent } from "react";
import {
  ArrowUp,
  Check,
  ChevronDown,
  CircleAlert,
  CircleCheck,
  CloudUpload,
  FileText,
  FolderOpen,
  LoaderCircle,
  MessageSquare,
  Plus,
  RefreshCw,
  Search,
  Settings2,
  ShieldCheck,
  Trash2,
  LogOut,
  X,
} from "lucide-react";
import ReactMarkdown from "react-markdown";
import remarkGfm from "remark-gfm";
import { AuthGate } from "./AuthGate";
import { supabaseClient } from "./supabase";
import {
  AegisApi,
  ApiError,
  normalizeApiBaseUrl,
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

function getDefaultApiUrl(): string {
  try {
    return normalizeApiBaseUrl(import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000");
  } catch {
    return "http://127.0.0.1:8000";
  }
}

const DEFAULT_API_URL = getDefaultApiUrl();
const ACCEPTED_TYPES = [".pdf", ".docx", ".txt", ".md"];

const PAGE_DETAILS: Record<View, { title: string; subtitle: string }> = {
  ask: { title: "Ask", subtitle: "Answers from your documents, with the sources beside them." },
  library: { title: "Library", subtitle: "The files AegisRAG can search and cite." },
  search: { title: "Retrieval", subtitle: "See which passages each search strategy ranks first." },
};

const ANSWER_MODES: { id: AnswerMode; label: string; hint: string }[] = [
  { id: "chat", label: "Chat", hint: "Remembers earlier questions in this thread." },
  { id: "graph", label: "Verified", hint: "Checks claims and coverage with LangGraph. One question at a time." },
  { id: "standard", label: "Fast", hint: "Single-pass retrieval and citation checks. One question at a time." },
];

const RETRIEVAL_MODES: { id: RetrievalMode; label: string; hint: string }[] = [
  { id: "dense", label: "Dense", hint: "Ranks passages by embedding similarity." },
  { id: "hybrid", label: "Hybrid", hint: "Combines embedding and BM25 keyword rankings with Reciprocal Rank Fusion." },
  { id: "reranked", label: "Reranked", hint: "A cross-encoder reorders the hybrid candidates. Slower, usually more precise." },
];

const SUGGESTIONS = [
  "Summarize the main ideas in my uploaded documents.",
  "List the important steps and explain each one.",
  "What information is missing from the uploaded documents?",
];

// Turns [S1] or [S1, S2] in an answer into links, leaving code spans untouched.
function linkCitations(text: string): string {
  return text
    .split(/(```[\s\S]*?```|`[^`]*`)/g)
    .map((part, index) => index % 2 ? part : part.replace(
      /\[(S\d+(?:\s*,\s*S\d+)*)\](?!\()/g,
      (_match, ids: string) => ids.split(",").map((id) => `[${id.trim()}](#cite-${id.trim()})`).join(" "),
    ))
    .join("");
}

function getErrorText(error: unknown): string {
  if (error instanceof ApiError) {
    if (error.status === 401) return "Access was denied. Your session may have expired. Please sign in again.";
    return error.detail;
  }
  return error instanceof Error ? error.message : "An unexpected error occurred.";
}


function ProfileAvatar({ name, imageUrl, large = false }: { name: string; imageUrl: string; large?: boolean }) {
  const [imageFailed, setImageFailed] = useState(false);
  const initials = name.trim().split(/\s+/).filter(Boolean).slice(0, 2)
    .map((part) => part.charAt(0)).join("").toUpperCase() || "U";
  return (
    <span className={"profile-avatar" + (large ? " profile-avatar-large" : "")} aria-hidden="true">
      {imageUrl && !imageFailed
        ? <img src={imageUrl} alt="" referrerPolicy="no-referrer" onError={() => setImageFailed(true)} />
        : <span>{initials}</span>}
    </span>
  );
}

type WorkspaceProps = {
  accessToken: string;
  userEmail: string;
  userName: string;
  userAvatarUrl: string;
  onSignOut: () => void;
};

function Workspace({ accessToken, userEmail, userName, userAvatarUrl, onSignOut }: WorkspaceProps) {
  const [view, setView] = useState<View>("ask");
  const [answerMode, setAnswerMode] = useState<AnswerMode>("chat");
  const [retrievalMode, setRetrievalMode] = useState<RetrievalMode>("hybrid");
  const [apiUrl, setApiUrl] = useState(DEFAULT_API_URL);
  const [appliedApiUrl, setAppliedApiUrl] = useState(DEFAULT_API_URL);
  const [settingsOpen, setSettingsOpen] = useState(false);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [online, setOnline] = useState(false);
  const [healthLoading, setHealthLoading] = useState(true);
  const [docs, setDocs] = useState<DocumentSummary[]>([]);
  const [totalDocs, setTotalDocs] = useState<number | null>(null);
  const [loadingDocs, setLoadingDocs] = useState(false);
  const [deletingDocument, setDeletingDocument] = useState<string | null>(null);
  const [uploading, setUploading] = useState(false);
  const [dragActive, setDragActive] = useState(false);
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
  const [accountMenuOpen, setAccountMenuOpen] = useState(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const accountMenuRef = useRef<HTMLDivElement>(null);
  const [activeCitation, setActiveCitation] = useState<{ messageId: string; sourceId: string } | null>(null);
  const threadEndRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (messages.length) threadEndRef.current?.scrollIntoView({ block: "end" });
  }, [messages, asking]);

  useEffect(() => {
    if (!settingsOpen) return;
    const close = (event: KeyboardEvent) => { if (event.key === "Escape") setSettingsOpen(false); };
    window.addEventListener("keydown", close);
    return () => window.removeEventListener("keydown", close);
  }, [settingsOpen]);

  useEffect(() => {
    if (!accountMenuOpen) return;
    const handlePointerDown = (event: MouseEvent) => {
      const target = event.target;
      if (target instanceof Node && !accountMenuRef.current?.contains(target)) setAccountMenuOpen(false);
    };
    const handleKeyDown = (event: KeyboardEvent) => {
      if (event.key === "Escape") setAccountMenuOpen(false);
    };
    document.addEventListener("mousedown", handlePointerDown);
    document.addEventListener("keydown", handleKeyDown);
    return () => {
      document.removeEventListener("mousedown", handlePointerDown);
      document.removeEventListener("keydown", handleKeyDown);
    };
  }, [accountMenuOpen]);

  const api = useMemo(() => new AegisApi(appliedApiUrl, accessToken), [appliedApiUrl, accessToken]);
  const authenticated = accessToken.trim().length > 0;
  const page = PAGE_DETAILS[view];

  useEffect(() => {
    let active = true;
    setHealthLoading(true);
    new AegisApi(appliedApiUrl, "").health()
      .then((data) => {
        if (!active) return;
        setHealth(data);
        setOnline(data.status === "ok");
      })
      .catch(() => {
        if (!active) return;
        setHealth(null);
        setOnline(false);
      })
      .finally(() => {
        if (active) setHealthLoading(false);
      });
    return () => { active = false; };
  }, [appliedApiUrl]);

  useEffect(() => {
    if (!authenticated || view !== "library") return;
    let active = true;
    setLoadingDocs(true);
    api.documents()
      .then((data) => {
        if (!active) return;
        setDocs(data.documents || []);
        setTotalDocs(data.total_documents ?? data.documents.length);
      })
      .catch((error) => {
        if (active) setNotice(getErrorText(error));
      })
      .finally(() => {
        if (active) setLoadingDocs(false);
      });
    return () => { active = false; };
  }, [api, authenticated, view]);

  const applySettings = () => {
    try {
      const normalizedUrl = normalizeApiBaseUrl(apiUrl);
      setApiUrl(normalizedUrl);
      setAppliedApiUrl(normalizedUrl);
      setSettingsOpen(false);
      setNotice("API connection updated. Your signed-in Supabase session will be sent securely to this API.");
    } catch (error) {
      setNotice(getErrorText(error));
    }
  };

  const removeDocument = async (documentId: string) => {
    const target = docs.find((doc) => doc.document_id === documentId);
    if (!target) return;
    const confirmed = window.confirm("Delete " + target.source + " from your AegisRAG library?");
    if (!confirmed) return;
    setDeletingDocument(documentId);
    try {
      await api.deleteDocument(documentId);
      setDocs((current) => current.filter((doc) => doc.document_id !== documentId));
      setTotalDocs((current) => current === null ? null : Math.max(0, current - 1));
      setNotice(target.source + " was deleted from your library.");
    } catch (error) {
      setNotice(getErrorText(error));
    } finally {
      setDeletingDocument(null);
    }
  };

  const refreshDocs = async () => {
    if (!authenticated) {
      setSettingsOpen(true);
      setNotice("Your sign-in is required to access indexed documents. Please sign in again.");
      return;
    }
    setLoadingDocs(true);
    try {
      const data = await api.documents();
      setDocs(data.documents || []);
      setTotalDocs(data.total_documents ?? data.documents.length);
      setNotice("");
    } catch (error) {
      setNotice(getErrorText(error));
    } finally {
      setLoadingDocs(false);
    }
  };

  const handleUpload = async (file?: File) => {
    if (!file) return;
    setUploadResult(null);
    setUploadError("");

    const extension = "." + (file.name.split(".").pop() || "").toLowerCase();
    if (!ACCEPTED_TYPES.includes(extension)) {
      setUploadError("This file type is not supported. Choose PDF, DOCX, TXT or Markdown.");
      return;
    }
    if (file.size > 20 * 1024 * 1024) {
      setUploadError("The selected file exceeds the 20 MB upload limit.");
      return;
    }
    if (!authenticated) {
      setSettingsOpen(true);
      setUploadError("Your session has expired. Please sign in again before uploading.");
      return;
    }

    setUploading(true);
    try {
      const result = await api.upload(file);
      setUploadResult(result);
      await refreshDocs();
    } catch (error) {
      setUploadError(getErrorText(error));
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
      setNotice("Your session has expired. Please sign in again before submitting a question.");
      return;
    }

    setQuestion("");
    setNotice("");
    setMessages((current) => [...current, {
      id: "user-" + Date.now(),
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
        id: "assistant-" + Date.now(),
        role: "assistant",
        content: response.answer,
        response,
      }]);
    } catch (error) {
      setMessages((current) => [...current, {
        id: "error-" + Date.now(),
        role: "assistant",
        content: getErrorText(error),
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
      setSearchError("Your session has expired. Please sign in again before searching.");
      return;
    }

    setSearching(true);
    setSearchError("");
    setSearchData(null);
    try {
      setSearchData(await api.search(retrievalMode, value));
    } catch (error) {
      setSearchError(getErrorText(error));
    } finally {
      setSearching(false);
    }
  };

  const newConversation = () => {
    setConversationId(null);
    setMessages([]);
    setQuestion("");
    setActiveCitation(null);
    setNotice("");
  };

  const selectMode = (mode: AnswerMode) => {
    if (mode === answerMode) return;
    setAnswerMode(mode);
    setConversationId(null);
  };

  const onDropFile = (event: DragEvent<HTMLLabelElement>) => {
    event.preventDefault();
    setDragActive(false);
    const file = event.dataTransfer.files?.[0];
    if (file) void handleUpload(file);
  };

  const navItems = [
    { id: "ask" as const, label: "Ask", icon: MessageSquare },
    { id: "library" as const, label: "Library", icon: FolderOpen },
    { id: "search" as const, label: "Retrieval", icon: Search },
  ];

  const status = healthLoading ? "Connecting" : online ? "API connected" : "API offline";
  const currentMode = ANSWER_MODES.find((mode) => mode.id === answerMode)!;

  // The source rail follows the clicked citation, otherwise the latest answer.
  const answers = messages.filter((message) => message.response);
  const focused = answers.find((message) => message.id === activeCitation?.messageId) ?? answers[answers.length - 1];
  const sources = focused?.response?.sources ?? [];

  const onComposerKey = (event: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (event.key !== "Enter" || event.shiftKey || event.nativeEvent.isComposing) return;
    event.preventDefault();
    event.currentTarget.form?.requestSubmit();
  };

  const composer = (
    <form className="composer" onSubmit={submitQuestion}>
      <textarea
        value={question}
        onChange={(event) => setQuestion(event.target.value)}
        onKeyDown={onComposerKey}
        placeholder={messages.length ? "Ask a follow-up question" : "Ask a question about your documents"}
        aria-label="Your question"
        rows={messages.length ? 2 : 3}
        maxLength={2000}
      />
      <div className="composer-bar">
        <div className="segmented" role="group" aria-label="Answer mode">
          {ANSWER_MODES.map((mode) => (
            <button type="button" key={mode.id} title={mode.hint} aria-pressed={answerMode === mode.id} onClick={() => selectMode(mode.id)}>
              {mode.label}
            </button>
          ))}
        </div>
        <button className="send" type="submit" aria-label="Send question" disabled={asking || question.trim().length < 3}>
          {asking ? <LoaderCircle size={18} className="is-spinning" /> : <ArrowUp size={18} />}
        </button>
      </div>
    </form>
  );

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <button className="brand" onClick={() => setView("ask")}>
          <span className="brand-mark"><ShieldCheck size={18} /></span>
          AegisRAG
        </button>

        <nav className="nav" aria-label="Workspace">
          {navItems.map(({ id, label, icon: Icon }) => (
            <button key={id} onClick={() => setView(id)} aria-current={view === id ? "page" : undefined}>
              <Icon size={17} />
              <span>{label}</span>
              {id === "library" && totalDocs !== null && <span className="nav-count">{totalDocs}</span>}
            </button>
          ))}
        </nav>

        <button className="connection" onClick={() => setSettingsOpen(true)} aria-label={status + ". Open API settings"}>
          <span className={"dot" + (online ? " is-online" : "")} />
          <span className="connection-copy">
            <strong>{status}</strong>
            <small>{authenticated ? (health ? "Signed in · API v" + health.version : "Signed-in account") : "Sign-in required"}</small>
          </span>
          <Settings2 size={17} />
        </button>
      </aside>

      <main className="main">
        <header className="page-head">
          <div>
            <h1>{page.title}</h1>
            <p>{page.subtitle}</p>
          </div>
          <div className="page-head-actions">
            {view === "ask" && messages.length > 0 && (
              <button className="button" onClick={newConversation}><Plus size={16} /> New conversation</button>
            )}
            {view === "library" && (
              <button className="button" onClick={() => void refreshDocs()} disabled={loadingDocs}>
                <RefreshCw size={16} className={loadingDocs ? "is-spinning" : ""} /> Refresh
              </button>
            )}
            <button className="icon-button header-settings" type="button" onClick={() => setSettingsOpen(true)} title="API settings" aria-label="Open API settings">
              <Settings2 size={17} />
            </button>
            <div className="account-control" ref={accountMenuRef}>
              <button className="account-trigger" type="button" onClick={() => setAccountMenuOpen((open) => !open)} aria-haspopup="menu" aria-expanded={accountMenuOpen} aria-controls="account-menu" aria-label="Open account menu">
                <ProfileAvatar name={userName} imageUrl={userAvatarUrl} />
                <span className="account-trigger-copy"><strong>{userName}</strong><small>{userEmail}</small></span>
                <ChevronDown size={15} className="account-chevron" />
              </button>
              {accountMenuOpen && (
                <div className="account-menu" id="account-menu" role="menu" aria-label="Account menu">
                  <div className="account-menu-header">
                    <ProfileAvatar name={userName} imageUrl={userAvatarUrl} large />
                    <div className="account-menu-identity"><strong>{userName}</strong><small title={userEmail}>{userEmail}</small><span>Personal workspace</span></div>
                  </div>
                  <div className="account-menu-divider" />
                  <button className="account-menu-item" type="button" role="menuitem" onClick={() => { setAccountMenuOpen(false); setSettingsOpen(true); }}>
                    <Settings2 size={16} /><span>API settings</span><small>Connection</small>
                  </button>
                  <button className="account-menu-item account-menu-signout" type="button" role="menuitem" onClick={() => { setAccountMenuOpen(false); onSignOut(); }}>
                    <LogOut size={16} /><span>Sign out</span>
                  </button>
                </div>
              )}
            </div>
          </div>
        </header>

        {notice && (
          <div className="notice" role="status">
            <CircleAlert size={17} />
            <span>{notice}</span>
            <button className="icon-button" onClick={() => setNotice("")} aria-label="Dismiss notice"><X size={16} /></button>
          </div>
        )}

        {view === "ask" && (messages.length === 0 ? (
          <section className="ask-start">
            <h2>What do you want to find in your documents?</h2>
            {composer}
            <p className="hint">{currentMode.hint}</p>
            <ul className="suggestions">
              {SUGGESTIONS.map((text) => (
                <li key={text}><button onClick={() => setQuestion(text)}>{text}</button></li>
              ))}
            </ul>
          </section>
        ) : (
          <div className="ask-layout">
            <section className="thread" aria-label="Conversation">
              <div className="messages">
                {messages.map((message) => message.role === "user" ? (
                  <article className="question" key={message.id}>{message.content}</article>
                ) : (
                  <article className={"answer" + (message.error ? " is-error" : "")} key={message.id}>
                    {message.error && <strong className="answer-failed"><CircleAlert size={16} /> Request failed</strong>}
                    <div className="markdown">
                      <ReactMarkdown
                        remarkPlugins={[remarkGfm]}
                        components={{
                          a: ({ href, children }) => href?.startsWith("#cite-") ? (
                            <button
                              className="cite"
                              aria-label={"Show source " + href.slice(6)}
                              aria-pressed={activeCitation?.messageId === message.id && activeCitation.sourceId === href.slice(6)}
                              onClick={() => setActiveCitation({ messageId: message.id, sourceId: href.slice(6) })}
                            >
                              {children}
                            </button>
                          ) : <a href={href} target="_blank" rel="noreferrer">{children}</a>,
                        }}
                      >
                        {linkCitations(message.content)}
                      </ReactMarkdown>
                    </div>
                    {message.response && (
                      <button className="answer-meta" onClick={() => setActiveCitation({ messageId: message.id, sourceId: "" })}>
                        {message.response.sources.length} {message.response.sources.length === 1 ? "source" : "sources"}, {message.response.retrieved_count} of {message.response.candidate_count} passages used
                        {!message.response.generation_used && ", no text generated"}
                      </button>
                    )}
                  </article>
                ))}
                {asking && <div className="pending" role="status"><LoaderCircle size={17} className="is-spinning" /> Reading your documents</div>}
                <div ref={threadEndRef} />
              </div>
              <div className="composer-dock">
                {composer}
                <p className="hint">Check the cited pages before relying on an answer for an important decision.</p>
              </div>
            </section>

            <aside className="rail" aria-label="Sources">
              <h2>Sources</h2>
              {sources.length === 0 ? (
                <p className="rail-empty">Sources cited by an answer appear here.</p>
              ) : (
                <ol>
                  {sources.map((source) => {
                    const selected = activeCitation?.messageId === focused?.id && activeCitation?.sourceId === source.source_id;
                    return (
                      <li key={source.source_id} className={selected ? "is-selected" : ""} ref={selected ? (node) => node?.scrollIntoView({ block: "nearest" }) : undefined}>
                        <span className="source-id">{source.source_id}</span>
                        <div>
                          <strong>{source.source}</strong>
                          <small>Page {source.page ?? "not available"}, passage {source.chunk_index ?? "not available"}</small>
                        </div>
                      </li>
                    );
                  })}
                </ol>
              )}
              {focused?.response && <p className="rail-method">{focused.response.retrieval_method}</p>}
              {answerMode === "chat" && conversationId && <p className="rail-method">Thread <code>{conversationId}</code></p>}
            </aside>
          </div>
        ))}

        {view === "library" && (
          <section className="content">
            <label
              className={"dropzone" + (dragActive ? " is-dragging" : "") + (uploading ? " is-uploading" : "")}
              onDragOver={(event) => { event.preventDefault(); setDragActive(true); }}
              onDragLeave={() => setDragActive(false)}
              onDrop={onDropFile}
            >
              <input
                ref={fileInputRef}
                type="file"
                accept=".pdf,.docx,.txt,.md"
                disabled={uploading}
                onChange={(event) => {
                  const file = event.currentTarget.files?.[0];
                  void handleUpload(file);
                  event.currentTarget.value = "";
                }}
              />
              {uploading ? <LoaderCircle size={26} className="is-spinning" /> : <CloudUpload size={26} />}
              <strong>{uploading ? "Processing your document" : "Drop a file here, or click to browse"}</strong>
              <small>PDF, DOCX, TXT or Markdown, up to 20 MB</small>
            </label>
            {uploadResult && (
              <div className="feedback is-success" role="status">
                <CircleCheck size={17} />
                <span><strong>{uploadResult.filename} added.</strong> {uploadResult.chunks_created} passages created, {uploadResult.pages_read ?? "unknown"} pages read.</span>
              </div>
            )}
            {uploadError && <div className="feedback is-error" role="alert"><CircleAlert size={17} /><span>{uploadError}</span></div>}

            {!authenticated ? (
              <div className="empty">
                <h2>Connect to see your documents</h2>
                <p>Sign in to access your personal document library.</p>
              </div>
            ) : loadingDocs ? (
              <div className="empty"><LoaderCircle size={20} className="is-spinning" /><p>Loading documents</p></div>
            ) : docs.length === 0 ? (
              <div className="empty"><h2>No documents yet</h2><p>Upload a file above, then ask questions about it.</p></div>
            ) : (
              <div className="table-wrap">
                <table>
                  <thead><tr><th>Document</th><th>Passages</th><th>ID</th><th>Actions</th></tr></thead>
                  <tbody>
                    {docs.map((doc) => (
                      <tr key={doc.document_id}>
                        <td><span className="doc-name"><FileText size={17} />{doc.source}</span></td>
                        <td>{doc.chunk_count}</td>
                        <td><code title={doc.document_id}>{doc.document_id}</code></td>
                        <td>
                          <button className="icon-button document-delete-control" type="button" onClick={() => void removeDocument(doc.document_id)} disabled={deletingDocument === doc.document_id} title={"Delete " + doc.source} aria-label={"Delete " + doc.source}>
                            {deletingDocument === doc.document_id ? <LoaderCircle size={15} className="is-spinning" /> : <Trash2 size={15} />}
                          </button>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </section>
        )}

        {view === "search" && (
          <section className="content">
            <form className="search-bar" onSubmit={runSearch}>
              <Search size={18} />
              <input value={searchQuery} onChange={(event) => setSearchQuery(event.target.value)} placeholder="Search your passages" aria-label="Search query" maxLength={2000} />
              <button className="button button-primary" type="submit" disabled={searching || searchQuery.trim().length < 3}>
                {searching && <LoaderCircle size={16} className="is-spinning" />}
                {searching ? "Searching" : "Search"}
              </button>
            </form>
            <div className="search-options">
              <div className="segmented" role="group" aria-label="Retrieval method">
                {RETRIEVAL_MODES.map((mode) => (
                  <button key={mode.id} aria-pressed={retrievalMode === mode.id} onClick={() => { setRetrievalMode(mode.id); setSearchData(null); }}>{mode.label}</button>
                ))}
              </div>
              <p className="hint">{RETRIEVAL_MODES.find((mode) => mode.id === retrievalMode)!.hint}</p>
            </div>

            {searchError && <div className="feedback is-error" role="alert"><CircleAlert size={17} /><span>{searchError}</span></div>}

            {searchData && (searchData.results.length === 0 ? (
              <div className="empty"><h2>No matching passages</h2><p>Try a broader query or another method.</p></div>
            ) : (
              <ol className="results">
                {searchData.results.map((result, index) => {
                  const metrics: [string, string | number | null | undefined][] = [
                    ["Dense rank", result.dense_rank],
                    ["BM25 rank", result.bm25_rank],
                    ["RRF score", result.rrf_score?.toFixed(5)],
                    ["Rerank score", result.rerank_score?.toFixed(4)],
                    ["Distance", result.distance?.toFixed(4)],
                    ["Dense distance", result.dense_distance?.toFixed(4)],
                    ["BM25 score", result.bm25_score?.toFixed(4)],
                  ];
                  return (
                    <li key={result.document_id + "-" + result.chunk_index + "-" + index}>
                      <span className="rank">{index + 1}</span>
                      <div>
                        <h2>{result.source}</h2>
                        <small>Page {result.page ?? "not available"}, passage {result.chunk_index ?? "not available"}</small>
                        <p>{result.content}</p>
                        <dl>
                          {metrics.filter(([, value]) => value != null).map(([label, value]) => (
                            <div key={label}><dt>{label}</dt><dd>{value}</dd></div>
                          ))}
                        </dl>
                      </div>
                    </li>
                  );
                })}
              </ol>
            ))}

            {!searchData && !searching && !searchError && (
              <div className="empty"><h2>Run a search</h2><p>Results show each passage with its page and ranking scores.</p></div>
            )}
          </section>
        )}
      </main>

      {settingsOpen && (
        <div className="overlay" onMouseDown={(event) => { if (event.target === event.currentTarget) setSettingsOpen(false); }}>
          <form className="dialog" role="dialog" aria-modal="true" aria-labelledby="settings-title" onSubmit={(event) => { event.preventDefault(); applySettings(); }}>
            <div className="dialog-head">
              <h2 id="settings-title">API settings</h2>
              <button type="button" className="icon-button" onClick={() => setSettingsOpen(false)} aria-label="Close settings"><X size={18} /></button>
            </div>
            <label>
              API base URL
              <input value={apiUrl} onChange={(event) => setApiUrl(event.target.value)} placeholder="http://127.0.0.1:8000" />
            </label>
            <p>Your identity is managed by Supabase. The signed-in user session is sent to the API; no shared API token or provider key is stored in this browser.</p>
            <button className="button button-primary" type="submit"><Check size={16} /> Save settings</button>
          </form>
        </div>
      )}
    </div>
  );
}


export default function App() {
  return (
    <AuthGate>
      {(session) => {
        const metadata = session.user.user_metadata ?? {};
        const googleIdentity = session.user.identities?.find((identity) => identity.provider === "google")?.identity_data ?? {};
        const readMetadata = (value: unknown) =>
          typeof value === "string" && value.trim() ? value.trim() : "";
        const userName =
          readMetadata(metadata.full_name)
          || readMetadata(metadata.name)
          || readMetadata(metadata.display_name)
          || readMetadata(googleIdentity.full_name)
          || readMetadata(googleIdentity.name)
          || session.user.email?.split("@")[0]
          || "Your account";
        const userAvatarUrl =
          readMetadata(metadata.avatar_url)
          || readMetadata(metadata.picture)
          || readMetadata(metadata.photo_url)
          || readMetadata(googleIdentity.avatar_url)
          || readMetadata(googleIdentity.picture);

        return (
          <Workspace
            accessToken={session.access_token}
            userEmail={session.user.email ?? "Signed-in user"}
            userName={userName}
            userAvatarUrl={userAvatarUrl}
            onSignOut={() => { void supabaseClient?.auth.signOut(); }}
          />
        );
      }}
    </AuthGate>
  );
}

