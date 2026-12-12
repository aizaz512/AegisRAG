# AegisRAG build roadmap

## Phase 1 — Local document intelligence (included in this starter)
- FastAPI health, upload, document list, semantic-search endpoints
- PDF, DOCX, TXT, Markdown extraction
- LangChain text splitting and document metadata
- Hugging Face Sentence Transformers embeddings on CPU
- Chroma persistent vector store
- Basic tests

## Phase 2 — Grounded RAG with an LLM
- Connect Gemini through `langchain-google-genai`
- Prompt templates through LangChain
- Return citations tied to source filename, page, and chunk
- Add explicit abstention when retrieval is weak
- Add conversation IDs and bounded context history

## Phase 3 — LangGraph orchestration
- State schema and typed graph nodes
- Query classification and optional rewrite
- Retrieve -> grade evidence -> retry once -> generate -> validate citations
- Conditional paths for insufficient evidence and tool-required questions
- Human approval boundary for future write actions

## Phase 4 — MCP server and agent interoperability
- Implement read-only MCP tools: search knowledge base, list sources, fetch source excerpt
- Test tools through MCP Inspector
- Connect LangGraph/LangChain to the MCP server using the current `langchain.mcp.MCPAdapter` integration
- Keep tool schemas narrow; do not expose arbitrary file-system or shell access

## Phase 5 — Quality, safety, and observability
- A small version-controlled question/answer/evidence evaluation set
- Retrieval Recall@k and MRR
- Citation coverage and unsupported-answer/abstention checks
- Latency and token usage measurements
- Optional LangSmith traces; sanitize/avoid sensitive content
- Prompt-injection tests and tenant-aware retrieval tests

## Phase 6 — Portfolio UI and delivery
- React + TypeScript UI for uploads, chat, citations, source inspection, and run status
- PostgreSQL for production metadata and audit records; Chroma remains the initial vector store
- Authentication and workspace isolation
- Docker, CI, tests, deployment guide, architecture diagram, demo video, and GitHub README

Each phase must pass its own checks before the next is added. Do not claim production deployment, measured accuracy, or security certification until those have been verified.
