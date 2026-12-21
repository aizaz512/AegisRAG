# AegisRAG — Agentic Enterprise Knowledge & Research Copilot

A portfolio-grade AI Engineering project demonstrating document ingestion, hybrid retrieval, reranking, grounded LLM generation, LangGraph orchestration, citation verification, and evaluation.

AegisRAG is a document question-answering backend built with FastAPI, Hugging Face sentence embeddings, ChromaDB, BM25, reciprocal rank fusion (RRF), a cross-encoder reranker, Google's Gemini API, and LangGraph.

It is designed to answer questions from technical documents and study materials using retrieved evidence, attach source citations, check answer coverage, and abstain when the available evidence is insufficient.

> **Project status:** This feature branch now contains Supabase email/password authentication in the React client, verified Supabase user identity in FastAPI, owner-scoped Chroma and BM25 retrieval, owner-scoped graph conversation threads, PostgreSQL LangGraph checkpointer support, document ownership metadata/RLS, and production container configuration. The Supabase project schema has been applied. A deployed service is **not yet live**: production DB credentials, Auth redirect allowlists, persistent-volume hosting, and live two-user acceptance tests remain required.

---

## Key features

### Document ingestion and security

- PDF, DOCX, TXT, and Markdown document ingestion.
- Text extraction, chunking, and metadata preservation.
- Persistent local ChromaDB storage.
- Upload validation, supported-file checks, and safe filename handling.
- Local shared-token authentication for developer use and Supabase Auth identity for deployed users.
- Per-user ownership metadata, RLS-backed document/conversation registry, and tenant-filtered vector/lexical retrieval.

### Retrieval engineering

- Dense semantic retrieval using a Hugging Face Sentence Transformers embedding model.
- Sparse keyword retrieval using BM25.
- Hybrid retrieval combining dense and sparse candidates.
- Reciprocal Rank Fusion (RRF).
- Cross-encoder reranking.
- Source metadata including document name, page number when available, and chunk information.

### Grounded answer generation

- Gemini-powered RAG answer generation through the Google Gen AI SDK.
- Source-grounded answers with citation identifiers.
- Context preparation and relevance filtering.
- Citation validation and answer-coverage checks.
- Bounded correction/retry behavior.
- Abstention when retrieved evidence is insufficient.

### MCP interoperability

- A separate MCP server for compatible AI hosts and agent runtimes.
- Read-only tools to list indexed documents, perform hybrid retrieval, and fetch a specific chunk by document ID and chunk index.
- Input limits and narrow source lookups; no arbitrary filesystem, shell, upload, delete, or database-write tools.
- Local stdio transport by default.

### Graph RAG and conversational workflows

- Stateful LangGraph workflow orchestration.
- Conditional workflow routing.
- Retrieval and reranking before generation.
- Citation, relevance, and coverage verification.
- SQLite-backed local conversation checkpoints and PostgreSQL-backed production checkpoint support.

### Evaluation and quality assurance

- Separate Standard RAG and Graph RAG benchmark runners.
- Independent dense, hybrid, and reranked retrieval evaluation.
- Answerability, unsupported-question abstention, citation, and retrieval-ranking metrics.
- Human answer-quality review workflow.
- Automated regression tests with pytest.

---

## Architecture

```mermaid
flowchart TD
    A[PDF / DOCX / TXT / Markdown] --> B[FastAPI Upload API]
    B --> C[Validation and Document Loading]
    C --> D[Text Extraction and Chunking]
    D --> E[Hugging Face Embeddings]
    E --> F[(Persistent ChromaDB)]

    Q[User Question] --> API[FastAPI Query API]
    API --> R1[Dense Retrieval]
    API --> R2[BM25 Retrieval]
    F --> R1
    R1 --> FUSION[Hybrid Fusion / RRF]
    R2 --> FUSION
    FUSION --> RR[Cross-Encoder Reranking]
    RR --> LG[LangGraph Workflow]
    LG --> CTX[Context Preparation]
    CTX --> GEM[Gemini LLM]
    GEM --> CV[Citation and Coverage Verification]
    CV -->|Supported| OUT[Grounded Answer]
    CV -->|Correction needed| RETRY[Bounded Retry]
    RETRY --> GEM
    CV -->|Insufficient evidence| ABSTAIN[Abstention]
    LG <--> DB[(PostgreSQL / SQLite Checkpoints)]
```

## Technology stack

| Technology | Role |
|---|---|
| Python 3.12 | Application development |
| FastAPI / Uvicorn | Backend API and local server |
| Hugging Face Sentence Transformers | Dense text embeddings |
| ChromaDB | Persistent vector storage |
| BM25 (`rank-bm25`) | Sparse keyword retrieval |
| Reciprocal Rank Fusion | Dense/sparse result fusion |
| Cross-Encoder | Candidate reranking |
| Google Gen AI SDK / Gemini | Hosted LLM generation and verification calls |
| LangChain components | Document, embedding, and retrieval integrations |
| LangGraph | Stateful workflow orchestration |
| PostgreSQL + LangGraph PostgresSaver | Production conversation checkpoint persistence |
| SQLite | Local-development conversation checkpoint persistence |
| Supabase Auth + RLS | Student identity and metadata ownership |
| Pytest | Automated tests |

---

## Evaluation results

The following are recorded results from the current evaluation datasets. They describe performance on the evaluated document and questions; they are not a claim of general performance on arbitrary enterprise datasets.

### Standard RAG benchmark

| Metric | Result |
|---|---:|
| Total questions | 46 |
| Answerable questions | 38 |
| Unsupported questions | 8 |
| Correct answer/abstention decisions | 46 / 46 |
| Answerability accuracy | 100% |
| Citation ID validity | 100% |
| Paragraph citation coverage | 100% |
| Cited-page precision | 83.77% |
| Cited-page recall | 97.37% |
| Average latency | 4.72 seconds |

### Graph RAG benchmark

| Metric | Result |
|---|---:|
| Total questions | 46 |
| Successful evaluations | 46 |
| Failed evaluations | 0 |
| Answerability accuracy | 100% |
| Citation structure validity | 100% |
| Paragraph citation coverage | 100% |
| Cited-page precision | 91.67% |
| Cited-page recall | 100% |
| Average latency | 11.20 seconds |

### Retrieval comparison

Results from the 38-question retrieval benchmark:

| Metric | Dense | Hybrid | Reranked |
|---|---:|---:|---:|
| Recall@5 | 97.4% | 100% | 100% |
| Precision@5 | 19.5% | 20.0% | 20.0% |
| MRR | 0.895 | 0.912 | 0.930 |
| nDCG@5 | 0.915 | 0.935 | 0.948 |
| Average latency | 59 ms | 55 ms | 1.32 s |

Reranking improved ranking quality in this benchmark, with additional latency. This illustrates the trade-off between retrieval quality and response speed.

### Human answer-quality review

The completed Graph RAG review records the following reviewer scores across 38 answerable questions:

| Criterion | Recorded average |
|---|---:|
| Factual correctness | 2.0 / 2 |
| Answer completeness | 2.0 / 2 |
| Citation entailment | 2.0 / 2 |
| Questions reviewed | 38 / 38 |
| Total recorded score | 228 / 228 |

**Evaluation limitations:** The benchmark results are based on one 14-page AI Engineering study guide. They do not establish generalization across different document types, domains, or enterprise knowledge bases. Human-review scores are recorded project-reviewer assessments, not an independent external audit. Citation ID validity and paragraph coverage are structural metrics; by themselves, they do not prove that every citation semantically entails every claim.

---

## Requirements

- Windows 10/11 (the documented setup below uses PowerShell).
- Python 3.12.
- Internet access for initial Hugging Face model download and Gemini API access.
- CPU is sufficient for the compact embedding model; no local GPU or large local LLM is required.

## Setup on Windows PowerShell

Clone or extract the repository into `D:\AegisRAG`, then open PowerShell in the project directory:

```powershell
D:
cd D:\AegisRAG
```

Create and activate a virtual environment:

```powershell
py -3.12 -m venv .venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\.venv\Scripts\Activate.ps1
```

Install the complete application and development/test dependencies:

```powershell
python -m pip install --upgrade pip
python -m pip install -r .\requirements-dev.txt
```

`requirements-dev.txt` includes `requirements-full.txt` and the pinned pytest dependency. `requirements-full.txt` includes `requirements-phase1.txt`, `google-genai`, LangGraph, SQLite for local checkpointing, and the PostgreSQL LangGraph checkpointer for production.

Create your local environment file:

```powershell
Copy-Item .env.example .env
```

Edit `.env` and replace the placeholder Google API key with your own key. For local development, set a private `AEGIS_API_TOKEN` value and keep `AEGIS_AUTH_MODE=local`. For production, use `AEGIS_AUTH_MODE=supabase` with the AegisRAG project URL and publishable key, plus a TLS-enabled `DATABASE_URL` on the API server. Never commit `.env`, database passwords, Gemini keys, or bearer tokens to GitHub.

### Environment variables

The main application settings include:

| Variable | Purpose | Example/default |
|---|---|---|
| `GOOGLE_API_KEY` | Google Gemini API credential | Set your own key |
| `GEMINI_MODEL` | Gemini model name | `gemini-3.5-flash-lite` in `.env.example` |
| `GEMINI_TEMPERATURE` | Generation temperature | `0.2` |
| `GEMINI_MAX_OUTPUT_TOKENS` | Maximum generated tokens | `2048` |
| `AEGIS_AUTH_MODE` | `local` for developer token or `supabase` for user sessions | `local` |
| `AEGIS_API_TOKEN` | Local-only shared bearer token | Set a private value for local mode |
| `SUPABASE_URL` | AegisRAG Auth/Data API URL | Set for Supabase mode |
| `SUPABASE_PUBLISHABLE_KEY` | Public frontend/API key | Set for Supabase mode |
| `DATABASE_URL` | TLS PostgreSQL pooler URL | Required in production; secret |
| `AEGIS_EMBEDDING_MODEL` | Hugging Face embedding model | `sentence-transformers/all-MiniLM-L6-v2` |
| `AEGIS_CHUNK_OVERLAP` | Chunk overlap | `120` |
| `AEGIS_TOP_K` | Retrieval result count | `5` |
| `AEGIS_MAX_UPLOAD_MB` | Upload size limit | `20` |

Optional LangSmith-related variables are also listed in `.env.example`. Tracing is disabled there by default.

---

## Run the API

From the activated virtual environment:

```powershell
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Open these local URLs:

| Resource | URL |
|---|---|
| API health | http://127.0.0.1:8000/api/v1/health |
| Swagger documentation | http://127.0.0.1:8000/docs |
| API root | http://127.0.0.1:8000/ |

The root and health endpoints are public. Protected routes use the local Bearer token in local mode, or the signed Supabase user access token in production. Use the **Authorize** control in Swagger UI with the relevant token when trying protected endpoints.

## Typical document workflow

1. Open `http://127.0.0.1:8000/docs`.
2. In local mode, authorize with the configured local Bearer token. For production, authorize with the access token from a signed-in Supabase user.
3. Use `POST /api/v1/documents/upload` to upload a PDF, DOCX, TXT, or Markdown file.
4. Copy the returned document identifier.
5. Try `POST /api/v1/search`, `POST /api/v1/hybrid-search`, or `POST /api/v1/reranked-search` with a question about the uploaded document.
6. Use `POST /api/v1/ask` or `POST /api/v1/graph-ask` for generated answers; use `POST /api/v1/graph-chat` for stateful conversations.
7. Review the source document, page and chunk metadata, and citation references in the response.

ChromaDB data is stored locally under `storage/chroma/`. The first embedding operation may download the configured Hugging Face model; subsequent runs can use the local model cache.

---

## Run the web frontend

The React + TypeScript client is in the `frontend/` directory on this feature branch. It uses Supabase email/password sign-in and attaches the current user access token to API requests. Model inference stays on the FastAPI server.

From the repository root in Windows PowerShell:

```powershell
cd D:\AegisRAG\frontend
Copy-Item .env.example .env
npm install
npm run dev
```

Open `http://127.0.0.1:5173`. The frontend defaults to the backend at `http://127.0.0.1:8000`. Start the FastAPI server separately as described above.

The Supabase project URL and publishable key are supplied through `frontend/.env`. Sign in or create an account on the login screen. API settings are only for changing the backend URL; no shared Bearer token is entered in the browser. Never put the Gemini key, database password, or Supabase secret/service-role key in a `VITE_*` variable. For remote deployment, configure the exact frontend origin in both Supabase Auth redirects and backend CORS.

Build the static frontend:

```powershell
npm run build
npm run preview
```

## Run the MCP server (optional)

The MCP server is in the mcp_server/ directory on this feature branch. Install its optional dependencies from the repository root:

~~~powershell
python -m pip install -r .\requirements-mcp.txt
~~~

Run it locally over stdio:

~~~powershell
python -m mcp_server.server
~~~

Configure your MCP-compatible desktop app or IDE to launch that command using the project's virtual-environment Python interpreter. To inspect the tools interactively, run mcp dev mcp_server/server.py (Node.js and npx must be installed).

The server exposes three read-only tools: list_documents, search_knowledge_base, and get_source_excerpt. It is a separate process and uses the local AegisRAG Chroma collection. It does not expose upload/delete, arbitrary filesystem, shell, or database-write access. Its default stdio transport is for local host integration; do not expose the optional HTTP transport publicly because remote MCP authentication is not configured.

Run its isolated tests with:

~~~powershell
python -m pytest .\mcp_server\tests -q
~~~

## API endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| `GET` | `/` | API root |
| `GET` | `/api/v1/health` | Health check |
| `GET` | `/api/v1/health/ready` | Readiness check for deployment probes |
| `POST` | `/api/v1/documents/upload` | Upload and index a document |
| `GET` | `/api/v1/documents` | List the authenticated user's indexed documents |
| `DELETE` | `/api/v1/documents/{document_id}` | Delete an owned document and its chunks |
| `POST` | `/api/v1/search` | Dense semantic search |
| `POST` | `/api/v1/hybrid-search` | Dense and sparse hybrid retrieval |
| `POST` | `/api/v1/reranked-search` | Hybrid retrieval with reranking |
| `POST` | `/api/v1/ask` | Standard RAG question answering |
| `POST` | `/api/v1/graph-ask` | Graph RAG question answering |
| `POST` | `/api/v1/graph-chat` | Stateful Graph RAG conversation |

For exact request schemas, authentication requirements, and response formats, use Swagger at `/docs`.

---

## Run tests

Run the complete test suite from the repository root:

```powershell
python -m pytest -q
```

The latest verified GitHub Actions result on the production-readiness branch was:

```text
226 passed
```

Check installed dependency consistency:

```powershell
python -m pip check
```

Use `python -m pytest` so the tests run with the Python interpreter from the activated virtual environment.

---

## Run evaluations

The evaluation scripts are located in `evaluation/`. Run them from the project root with the virtual environment activated and the required environment configuration in place.

Standard RAG benchmark:

```powershell
python .\evaluation\evaluate_rag.py
```

Retrieval benchmark:

```powershell
python .\evaluation\evaluate_retrieval.py
```

Graph RAG benchmark:

```powershell
python .\evaluation\evaluate_graph_rag.py
```

Interactive human review of Graph RAG answers:

```powershell
python .\evaluation\human_review.py --progress-file .\evaluation\graph_rag_human_review_progress_20261215.json
```

The benchmark scripts can make model/API calls and may take time or incur provider charges. Check each script's arguments and dataset settings before running a full benchmark. Preserve evaluation outputs you intend to publish; local smoke reports and reviewer progress files are not automatically part of the public source release.

---

## Security and known limitations

AegisRAG now has a production-oriented identity and isolation design on this branch, plus container and CI configuration. The deployed service still needs its private database connection, Auth redirect configuration, persistent hosting volume, and live acceptance testing before it should serve real students.

- Local development retains a shared Bearer token. Production mode requires Supabase Auth and a user-specific signed access token.
- Chroma dense retrieval, BM25 retrieval, document listing/deletion, and Graph Chat thread IDs are scoped to the verified user ID. Supabase document and conversation registries use RLS policies.
- The first production deployment profile uses one API instance and one worker because Chroma is stored on a persistent local volume and BM25 caches are process-local. It is not a horizontal multi-replica design.
- Production still requires a configured TLS database URL, provider-side HTTPS, exact CORS and Auth redirect allowlists, custom SMTP for student email, a persistent volume, rate limiting at the gateway/WAF, backup/restore drills, and live two-user isolation testing.
- The connected Supabase organization is currently on its Free plan. Free projects may pause after a week of low activity and do not include automatic database backups; schedule tested off-site database exports and separate Chroma-volume backups, or upgrade before relying on this service for real student data.
- The API applies a request-body Content-Length cap, per-user rate limits, request IDs, and safe timing logs. Also set a hard request-size/rate limit at the hosting proxy because chunked requests may not send Content-Length.
- The local stdio MCP server is a development integration and is disabled in production mode until it has authenticated, user-scoped access.
- LLM answers can still be incorrect. Citation and coverage checks reduce some risks but do not prove every claim is true.
- Current benchmark results are limited to the evaluated study-guide document and question set.
- Reranking improved ranking metrics in the measured retrieval benchmark but added latency.
- The React frontend and local stdio MCP integration are present on this feature branch. The MCP process is intentionally development-only; an authenticated remote MCP service has not been implemented. Public deployment is not yet live.

---

## Roadmap

| Component | Status |
|---|---|
| FastAPI backend | Implemented |
| Document ingestion and validation | Implemented |
| Hugging Face embeddings | Implemented |
| Persistent ChromaDB | Implemented |
| Dense retrieval | Implemented |
| BM25 and hybrid retrieval | Implemented |
| RRF fusion | Implemented |
| Cross-encoder reranking | Implemented |
| Gemini RAG generation | Implemented |
| LangGraph workflows | Implemented |
| Citation verification and abstention | Implemented |
| SQLite conversation checkpointing | Implemented for local development |
| PostgreSQL LangGraph checkpoint adapter | Implemented; requires DATABASE_URL at runtime |
| Local Bearer-token authentication | Implemented |
| Supabase JWT authentication | Implemented on the production-readiness branch; live sign-in configuration must be tested |
| Per-user vector and lexical retrieval | Implemented on the production-readiness branch |
| Document/conversation ownership registry with RLS | Implemented and applied to the dedicated AegisRAG Supabase project |
| PostgreSQL LangGraph checkpoint adapter | Implemented; requires DATABASE_URL at runtime |
| Docker single-instance profile | Implemented; image build verified in GitHub Actions; persistent /data volume required |
| Benchmark evaluation | Implemented |
| Human-review workflow | Implemented |
| Read-only MCP server (list/search/source excerpt) | Implemented on the feature branch; not in v0.6.0 |
| React + TypeScript frontend | Implemented on `feature/aegisrag-web-frontend`; not in the v0.6.0 release |
| Production deployment | Configuration prepared; hosting, persistent disk, credentials, and live acceptance tests remain |
| Request IDs, timing logs, readiness endpoint | Implemented |
| Production backup/restore drill | Not yet verified |

---

## Portfolio objective

AegisRAG demonstrates practical AI Engineering beyond a basic chatbot:

- Retrieval system design and optimization.
- LLM integration and grounded generation.
- Stateful workflow orchestration.
- Citation validation and abstention.
- Evaluation-driven engineering.
- API security and document validation.
- Performance measurement and engineering trade-offs.

**The goal is not simply to generate answers. It is to build a system that retrieves evidence, measures quality, exposes uncertainty, and makes its limitations visible.**


## $0/month student pilot deployment

The production-readiness branch includes a no-cost pilot deployment profile using Oracle Cloud Always Free for the persistent Python/Chroma API, Cloudflare Pages Free for the React frontend, the existing Supabase Free project for identity/metadata/checkpoints, and Gemini Free for answer generation.

Read [docs/FREE_TIER_DEPLOYMENT.md](docs/FREE_TIER_DEPLOYMENT.md) before deploying. This is a limited single-VM pilot, not an unlimited or high-availability university-wide production guarantee. Gemini Free-tier content may be used to improve Google's products, and Supabase Free projects have quotas and no automatic backup guarantees. Do not upload confidential student data without institutional approval.
