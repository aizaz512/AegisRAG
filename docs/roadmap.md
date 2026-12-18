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

## Next milestone — MCP interoperability

- Add a separate read-only MCP server exposing narrow tools: list indexed sources, search the knowledge base, and fetch an excerpt by validated source/document identifiers.
- Keep the MCP server process separate from FastAPI initially; share internal service functions rather than making loopback HTTP calls into the API.
- Add tool schemas, source ownership boundaries, input validation, and tests for unknown IDs and malformed arguments.
- Verify with MCP Inspector and document transport, launch commands, and authentication boundaries.
- Do not expose filesystem access, shell execution, or arbitrary database writes as MCP tools.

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
