import { useEffect, useMemo, useRef, useState } from "react";
import type { DragEvent, FormEvent } from "react";
import {
  ArrowRight,
  ArrowUp,
  Check,
  CircleAlert,
  CircleCheck,
  ChevronDown,
  CloudUpload,
  Database,
  FileText,
  FolderOpen,
  LoaderCircle,
  MessageSquare,
  Plus,
  RefreshCw,
  Search,
  Settings2,
  ShieldCheck,
  X,
  Trash2,
  LogOut,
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
  ask: { title: "Ask your documents", subtitle: "Ask questions and get clear answers from the files in your library." },
  library: { title: "Your documents", subtitle: "Upload and manage the files AegisRAG can use to answer your questions." },
  search: { title: "Search documents", subtitle: "Find the most relevant passages across your uploaded files." },
};

function getErrorText(error: unknown): string {
  if (error instanceof ApiError) {
    if (error.status === 401) return "Access was denied. Your session has expired. Please sign in again.";
    return error.detail;
  }
  return error instanceof Error ? error.message : "An unexpected error occurred.";
}

function ProfileAvatar({ name, imageUrl, large = false }: { name: string; imageUrl: string; large?: boolean }) {
  const [imageFailed, setImageFailed] = useState(false);
  const initials = name
    .trim()
    .split(/\s+/)
    .filter(Boolean)
    .slice(0, 2)
    .map((part) => part.charAt(0))
    .join("")
    .toUpperCase() || "U";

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
  const [accountMenuOpen, setAccountMenuOpen] = useState(false);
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
  const fileInputRef = useRef<HTMLInputElement>(null);
  const accountMenuRef = useRef<HTMLDivElement>(null);

  const api = useMemo(() => new AegisApi(appliedApiUrl, accessToken), [appliedApiUrl, accessToken]);
  const authenticated = accessToken.trim().length > 0;
  const page = PAGE_DETAILS[view];

  useEffect(() => {
    let active = true;
    setHealthLoading(true);
    new AegisApi(appliedApiUrl, "").health()
      .then((data) => {
        if (!active) return;
        setOnline(data.status === "ok");
      })
      .catch(() => {
        if (!active) return;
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

  useEffect(() => {
    if (!accountMenuOpen) return;

    const handlePointerDown = (event: MouseEvent) => {
      const target = event.target;
      if (target instanceof Node && !accountMenuRef.current?.contains(target)) {
        setAccountMenuOpen(false);
      }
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

  const applySettings = () => {
    try {
      const normalizedUrl = normalizeApiBaseUrl(apiUrl);
      setApiUrl(normalizedUrl);
      setAppliedApiUrl(normalizedUrl);
      setSettingsOpen(false);
      setNotice("API connection updated. Your signed-in user session will be sent to this API.");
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
      setNotice("Your session is required to access indexed documents. Please sign in again.");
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
      setNotice("Your session has expired. Please sign in again before asking a question.");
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
    { id: "ask" as const, label: "Ask documents", icon: MessageSquare },
    { id: "library" as const, label: "My documents", icon: FolderOpen },
    { id: "search" as const, label: "Find in documents", icon: Search },
  ];

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <a className="brand-lockup" href="#" onClick={(event) => { event.preventDefault(); setView("ask"); }}>
          <span className="brand-mark"><ShieldCheck size={20} strokeWidth={1.8} /></span>
          <span className="brand-copy">
            <strong>AEGIS<span>RAG</span></strong>
          </span>
        </a>

        <nav className="primary-nav" aria-label="Main navigation">
          {navItems.map((item) => {
            const Icon = item.icon;
            return (
              <button
                key={item.id}
                className={"nav-item" + (view === item.id ? " is-active" : "")}
                onClick={() => setView(item.id)}
                aria-current={view === item.id ? "page" : undefined}
              >
                <Icon size={18} strokeWidth={1.8} />
                <span>{item.label}</span>
                {view === item.id && <span className="nav-indicator" />}
              </button>
            );
          })}
        </nav>

        <div className="sidebar-library-summary">
          <span className="sidebar-library-icon"><Database size={17} /></span>
          <span>
            <strong>Your library</strong>
            <small>{totalDocs === null ? "Your files in one place" : totalDocs + (totalDocs === 1 ? " document indexed" : " documents indexed")}</small>
          </span>
        </div>

        <div className="sidebar-bottom">
          <span className={"connection-indicator" + (online ? " is-online" : "")} />
          <span className="sidebar-status">
            <strong>{healthLoading ? "Checking connection" : online ? "Backend connected" : "Backend offline"}</strong>
            <small>{online ? "Ready to answer questions" : "Check your API settings"}</small>
          </span>
        </div>
      </aside>

      <main className="main-panel">
        <header className="topbar">
          <div className="breadcrumb">
            <strong>Workspace</strong>
          </div>
          <div className="topbar-actions">
            <div className={"api-status" + (online ? " is-online" : "")}>
              <span className="connection-indicator" />
              <span>{healthLoading ? "Connecting" : online ? "API connected" : "API disconnected"}</span>
            </div>
            <button
              className="topbar-icon-button"
              type="button"
              onClick={() => setSettingsOpen((open) => !open)}
              title="API settings"
              aria-label="Open API settings"
            >
              <Settings2 size={17} />
            </button>
            <div className="account-control" ref={accountMenuRef}>
              <button
                className="account-trigger"
                type="button"
                onClick={() => setAccountMenuOpen((open) => !open)}
                aria-haspopup="menu"
                aria-expanded={accountMenuOpen}
                aria-controls="account-menu"
                aria-label="Open account menu"
              >
                <ProfileAvatar name={userName} imageUrl={userAvatarUrl} />
                <span className="account-trigger-copy">
                  <strong>{userName}</strong>
                  <small>{userEmail}</small>
                </span>
                <ChevronDown size={15} className="account-chevron" />
              </button>
              {accountMenuOpen && (
                <div className="account-menu" id="account-menu" role="menu" aria-label="Account menu">
                  <div className="account-menu-header">
                    <ProfileAvatar name={userName} imageUrl={userAvatarUrl} large />
                    <div className="account-menu-identity">
                      <strong>{userName}</strong>
                      <small title={userEmail}>{userEmail}</small>
                      <span>Personal workspace</span>
                    </div>
                  </div>
                  <div className="account-menu-divider" />
                  <button
                    className="account-menu-item"
                    type="button"
                    role="menuitem"
                    onClick={() => { setAccountMenuOpen(false); setSettingsOpen(true); }}
                  >
                    <Settings2 size={16} />
                    <span>API settings</span>
                    <small>Connection preferences</small>
                  </button>
                  <button
                    className="account-menu-item account-menu-signout"
                    type="button"
                    role="menuitem"
                    onClick={() => { setAccountMenuOpen(false); onSignOut(); }}
                  >
                    <LogOut size={16} />
                    <span>Sign out</span>
                  </button>
                </div>
              )}
            </div>
          </div>
        </header>

        {settingsOpen && (
          <section className="settings-panel" aria-label="API settings">
            <div className="settings-heading">
              <div>
                <h2>Connection settings</h2>
                <p>Choose the address of your AegisRAG backend.</p>
              </div>
              <button className="icon-control close-control" onClick={() => setSettingsOpen(false)} aria-label="Close settings">
                <X size={17} />
              </button>
            </div>
            <div className="settings-fields settings-fields-single">
              <label className="field">
                <span>API base URL</span>
                <input value={apiUrl} onChange={(event) => setApiUrl(event.target.value)} placeholder="https://your-aegisrag-api.example.com" />
              </label>
            </div>
            <div className="settings-footer">
              <p>Your sign-in is handled securely. Keep API keys and database passwords on the server.</p>
              <button className="button button-primary" onClick={applySettings}>
                <Check size={16} /> Save changes
              </button>
            </div>
          </section>
        )}

        {notice && (
          <div className="notice-banner" role="status">
            <CircleAlert size={16} />
            <span>{notice}</span>
            <button onClick={() => setNotice("")} aria-label="Dismiss notice"><X size={15} /></button>
          </div>
        )}

        <div className="page-content">
          <div className="page-heading">
            <div>
              <h1>{page.title}</h1>
              <p>{page.subtitle}</p>
            </div>
            {view === "ask" && messages.length > 0 && (
              <button className="button button-secondary" onClick={newConversation}>
                <Plus size={15} /> New conversation
              </button>
            )}
            {view === "library" && (
              <button className="button button-secondary" onClick={() => void refreshDocs()} disabled={loadingDocs}>
                <RefreshCw size={15} className={loadingDocs ? "is-spinning" : ""} /> Refresh index
              </button>
            )}
          </div>

          {view === "ask" && (
            <section className="ask-workspace">
              <div className="response-mode-row">
                <span>Answer style</span>
                <div className="workflow-options" role="group" aria-label="Answer style">
                  <button
                    className={"workflow-option" + (answerMode === "standard" ? " selected" : "")}
                    onClick={() => selectMode("standard")}
                    aria-pressed={answerMode === "standard"}
                    title="Search your files and answer with source citations"
                  >Standard</button>
                  <button
                    className={"workflow-option" + (answerMode === "graph" ? " selected" : "")}
                    onClick={() => selectMode("graph")}
                    aria-pressed={answerMode === "graph"}
                    title="Check answer claims and source coverage"
                  >Verified</button>
                  <button
                    className={"workflow-option" + (answerMode === "chat" ? " selected" : "")}
                    onClick={() => selectMode("chat")}
                    aria-pressed={answerMode === "chat"}
                    title="Continue a conversation with follow-up questions"
                  >Follow-up chat</button>
                </div>
              </div>

              {messages.length === 0 ? (
                <section className="query-panel">
                  <div className="query-panel-heading">
                    <h2>What would you like to know?</h2>
                  </div>
                  <form onSubmit={submitQuestion}>
                    <textarea
                      className="query-input"
                      value={question}
                      onChange={(event) => setQuestion(event.target.value)}
                      placeholder="Ask a question about your uploaded documents…"
                      rows={4}
                      maxLength={2000}
                    />
                    <div className="query-panel-footer">
                      <span>Answers are based on your files and include sources.</span>
                      <button className="button button-primary button-submit" type="submit" disabled={asking || question.trim().length < 3}>
                        {asking ? <LoaderCircle size={17} className="is-spinning" /> : <ArrowUp size={17} />}
                        {asking ? "Finding an answer…" : "Ask"}
                      </button>
                    </div>
                  </form>
                </section>
              ) : (
                <section className="conversation-panel">
                  <div className="conversation-toolbar">
                    <h2>Conversation</h2>
                  </div>
                  <div className="message-list">
                    {messages.map((message) => (
                      <article className={"message-row " + message.role} key={message.id}>
                        <div className={"message-avatar " + message.role}>
                          {message.role === "user" ? "U" : <ShieldCheck size={17} />}
                        </div>
                        <div className="message-content">
                          <div className="message-author">
                            <strong>{message.role === "user" ? "You" : "AegisRAG"}</strong>
                            {message.error && <span className="text-error">Could not complete</span>}
                          </div>
                          <div className={"markdown-content" + (message.error ? " error-copy" : "")}>
                            {message.role === "assistant"
                              ? <ReactMarkdown remarkPlugins={[remarkGfm]}>{message.content}</ReactMarkdown>
                              : <p>{message.content}</p>}
                          </div>
                          {message.response && (
                            <div className="answer-evidence">
                              {message.response.sources.length > 0 && (
                                <div className="evidence-list">
                                  <div className="evidence-list-heading">Sources ({message.response.sources.length})</div>
                                  {message.response.sources.map((source) => (
                                    <div className="evidence-item" key={source.source_id}>
                                      <span className="evidence-id">{source.source_id}</span>
                                      <span className="evidence-name">{source.source}</span>
                                      <span className="evidence-location">Page {source.page ?? "—"} · Chunk {source.chunk_index ?? "—"}</span>
                                    </div>
                                  ))}
                                </div>
                              )}
                            </div>
                          )}
                        </div>
                      </article>
                    ))}
                    {asking && (
                      <div className="request-progress">
                        <LoaderCircle size={16} className="is-spinning" />
                        Retrieving passages and preparing the response…
                      </div>
                    )}
                  </div>
                  <form className="followup-composer" onSubmit={submitQuestion}>
                    <textarea value={question} onChange={(event) => setQuestion(event.target.value)} placeholder="Ask a follow-up question…" rows={2} maxLength={2000} />
                    <div className="followup-footer">
                      <span>Ask a follow-up question</span>
                      <button className="button button-primary" type="submit" disabled={asking || question.trim().length < 3}>
                        Send <ArrowRight size={15} />
                      </button>
                    </div>
                  </form>
                </section>
              )}

              {messages.length === 0 && (
                <div className="query-examples">
                  <button onClick={() => setQuestion("Summarize the main ideas in my uploaded documents.")}>Summarise my documents</button>
                  <button onClick={() => setQuestion("Explain the most important concepts in my uploaded documents.")}>Explain key concepts</button>
                  <button onClick={() => setQuestion("List the important steps and explain each one.")}>Find important steps</button>
                </div>
              )}

            </section>
          )}

          {view === "library" && (
            <section className="library-workspace">

              <section className="upload-card">
                <div className="upload-card-heading">
                  <div>
                    <h2>Upload a document</h2>
                    <p>Add a file to your library so you can ask questions about it.</p>
                  </div>
                </div>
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
                  <span className="dropzone-icon">{uploading ? <LoaderCircle size={22} className="is-spinning" /> : <CloudUpload size={22} />}</span>
                  <span className="dropzone-copy">
                    <strong>{uploading ? "Adding your document…" : "Drag a file here, or browse"}</strong>
                    <small>PDF, DOCX, TXT or Markdown · Maximum 20 MB</small>
                  </span>
                  <span className="button button-secondary browse-button">{uploading ? "Uploading" : "Browse files"}</span>
                </label>
                {uploadResult && (
                  <div className="upload-feedback success-feedback">
                    <CircleCheck size={17} />
                    <div>
                      <strong>{uploadResult.filename} added to the index</strong>
                      <span>{uploadResult.chunks_created} passages created · {uploadResult.pages_read ?? "—"} pages extracted</span>
                    </div>
                  </div>
                )}
                {uploadError && <div className="upload-feedback error-feedback"><CircleAlert size={17} /><span>{uploadError}</span></div>}
              </section>

              <section className="document-table-card">
                <div className="table-card-heading">
                  <h2>Your library {totalDocs !== null ? <span className="table-count">({totalDocs})</span> : null}</h2>
                </div>
                {!authenticated ? (
                  <div className="empty-state">
                    <Database size={22} />
                    <h3>Connect to the document index</h3>
                    <p>Sign in to view your personal document library.</p>
                    <button className="button button-primary" onClick={() => setSettingsOpen(true)}>Check connection</button>
                  </div>
                ) : loadingDocs ? (
                  <div className="loading-state"><LoaderCircle size={17} className="is-spinning" /> Loading indexed documents…</div>
                ) : docs.length === 0 ? (
                  <div className="empty-state">
                    <FolderOpen size={23} />
                    <h3>No documents indexed</h3>
                    <p>Upload a file above to make its contents available for retrieval.</p>
                  </div>
                ) : (
                  <div className="table-scroll">
                    <table className="document-table">
                      <thead><tr><th>Document</th><th>Passages</th><th>Status</th><th>Actions</th></tr></thead>
                      <tbody>
                        {docs.map((doc) => (
                          <tr key={doc.document_id}>
                            <td><span className="document-cell-icon"><FileText size={16} /></span><strong>{doc.source}</strong></td>
                            <td>{doc.chunk_count}</td>
                            <td><span className="indexed-status"><span /> Ready</span></td>
                            <td>
                              <button
                                className="icon-control document-delete-control"
                                type="button"
                                onClick={() => void removeDocument(doc.document_id)}
                                disabled={deletingDocument === doc.document_id}
                                title={"Delete " + doc.source}
                                aria-label={"Delete " + doc.source}
                              >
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
            </section>
          )}

          {view === "search" && (
            <section className="retrieval-workspace">
              <section className="search-tool-card">
                <div className="search-card-heading">
                  <div><h2>What are you looking for?</h2><p>Search the content of your uploaded documents.</p></div>
                </div>
                <div className="retrieval-methods" role="tablist" aria-label="Retrieval method">
                  <button role="tab" aria-selected={retrievalMode === "dense"} className={retrievalMode === "dense" ? "selected" : ""} onClick={() => { setRetrievalMode("dense"); setSearchData(null); }}>Semantic</button>
                  <button role="tab" aria-selected={retrievalMode === "hybrid"} className={retrievalMode === "hybrid" ? "selected" : ""} onClick={() => { setRetrievalMode("hybrid"); setSearchData(null); }}>Hybrid</button>
                  <button role="tab" aria-selected={retrievalMode === "reranked"} className={retrievalMode === "reranked" ? "selected" : ""} onClick={() => { setRetrievalMode("reranked"); setSearchData(null); }}>Reranked</button>
                </div>
                <form className="retrieval-query-form" onSubmit={runSearch}>
                  <Search size={18} />
                  <input value={searchQuery} onChange={(event) => setSearchQuery(event.target.value)} placeholder="Enter a search query…" maxLength={2000} />
                  <button className="button button-primary" type="submit" disabled={searching || searchQuery.trim().length < 3}>
                    {searching ? <LoaderCircle size={15} className="is-spinning" /> : <Search size={15} />}
                    {searching ? "Searching" : "Run retrieval"}
                  </button>
                </form>
                <p className="method-description">
                  {retrievalMode === "dense"
                    ? "Finds passages with a similar meaning to your search."
                    : retrievalMode === "hybrid"
                      ? "Combines meaning and keyword matches for balanced results."
                      : "Reorders the strongest matches to bring the most useful passages first."}
                </p>
              </section>

              {searchError && <div className="upload-feedback error-feedback"><CircleAlert size={17} /><span>{searchError}</span></div>}

              {searchData && (
                <section className="retrieval-results-card">
                  <div className="table-card-heading">
                    <div><h2>Search results</h2><p>{searchData.result_count} matches for “{searchData.query}”</p></div>
                  </div>
                  {searchData.results.length === 0 ? (
                    <div className="empty-state"><Search size={22} /><h3>No matching passages</h3><p>Try a broader query or another retrieval strategy.</p></div>
                  ) : (
                    <div className="retrieval-result-list">
                      {searchData.results.map((result, index) => (
                        <article className="retrieval-result" key={result.document_id + "-" + result.chunk_index + "-" + index}>
                          <div className="result-number">{String(index + 1).padStart(2, "0")}</div>
                          <div className="result-body">
                            <div className="result-heading">
                              <strong>{result.source}</strong>
                              <span>Page {result.page ?? "—"} · Passage {result.chunk_index ?? "—"}</span>
                            </div>
                            <p>{result.content}</p>
                            <div className="result-metrics">
                              <span>Match {index + 1}</span>
                            </div>
                          </div>
                        </article>
                      ))}
                    </div>
                  )}
                </section>
              )}

              {!searchData && !searching && !searchError && (
                <div className="retrieval-empty">
                  <div className="retrieval-empty-icon"><Search size={23} /></div>
                  <h3>Search your library</h3>
                  <p>Enter a phrase or question above to find matching passages in your documents.</p>
                </div>
              )}
            </section>
          )}
        </div>

      </main>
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
