# AegisRAG delivery roadmap

This roadmap separates features that are implemented in the v0.6.0 backend, added on the frontend feature branch, and still planned. Do not describe a planned item as delivered until it has code, tests, and a verified deployment where applicable.

## Delivered backend — v0.6.0

- FastAPI health, upload, document list, dense search, hybrid search, reranked search, Standard RAG, Graph RAG, and persistent Graph Chat endpoints.
- PDF, DOCX, TXT, and Markdown ingestion with validation and chunk metadata.
- Hugging Face Sentence Transformers embeddings and persistent ChromaDB.
- BM25 keyword retrieval, Reciprocal Rank Fusion, and Cross-Encoder reranking.
- Gemini generation, LangGraph workflow orchestration, citation checks, coverage verification, bounded correction, and abstention.
- SQLite-backed LangGraph conversation checkpoints.
- Shared Bearer-token authentication and automated test/evaluation tooling.
- Retrieval, Standard RAG, and Graph RAG evaluation plus a human-review workflow.

## Added on the frontend feature branch

- React + TypeScript + Vite browser interface.
- API health status and configurable API base URL.
- Runtime entry for the shared Bearer token; no secret embedded in the client bundle or persisted in browser storage.
- Document upload and listing.
- Standard RAG, Graph RAG, and persistent Graph Chat interface.
- Citation/source metadata display and Markdown answer rendering.
- Dense, hybrid/RRF, and Cross-Encoder retrieval explorer.
- Responsive desktop/mobile layout and frontend build workflow.

## Added on the feature branch — MCP interoperability

- A separate MCP server using the current MCP Python SDK v2.
- Read-only tools to list indexed sources, run dense + BM25 + RRF search, and fetch one chunk by exact document ID and chunk index.
- Input constraints and source metadata; no arbitrary file-system paths or commands.
- Local stdio transport by default; optional HTTP transport is documented as local-only until remote authentication is implemented.
- In-memory SDK tests use fake vector-store and retrieval functions; the MCP test workflow installs only pytest and the MCP SDK, not the embedding/model stack.

## Next milestone — Production identity and security

- Replace the single shared Bearer token with real user identity (for example, OAuth/OIDC or a managed auth provider).
- Introduce workspace/tenant ownership and enforce tenant filters in every document listing and retrieval query.
- Store document metadata, users, workspaces, and audit records in PostgreSQL for multi-user deployment; keep the vector store choice explicit and tenant-filtered.
- Add secret management, upload/request limits at the reverse proxy, HTTPS, rate limiting, backup/restore, and retention policies.
- Add authorization and cross-tenant isolation tests before enabling external access.

## Next milestone — Deployment and operational readiness

- Add Docker images and a compose-based local stack after the runtime and persistence model are finalized.
- Deploy backend and static frontend to selected hosting providers.
- Configure environment variables, CORS allowlist, persistent storage, health probes, and HTTPS.
- Add CI for backend tests and frontend build; publish build artifacts.
- Add sanitized tracing/metrics, latency and provider-error monitoring, and alerting. LangSmith remains optional and disabled unless explicitly configured.
- Test resource usage and concurrency on the target hosting tier.

## Next milestone — Quality and product improvements

- Expand the evaluation corpus across multiple document types and domains.
- Add scanned-PDF OCR only with explicit limits and evaluation.
- Add user-visible ingestion progress and per-document processing state.
- Add document removal/re-indexing with clear ownership and audit semantics.
- Add downloadable source excerpts and answer feedback only after the relevant API contracts exist.
- Add MCP-assisted workflows only after read-only tools are validated.
- Run load, security, regression, and human answer-quality reviews on every meaningful release.

## Completion gate

A milestone is complete only when implementation, deterministic tests, documented configuration, and a reproducible verification procedure are available. Production deployment is not complete merely because a frontend bundle builds.
