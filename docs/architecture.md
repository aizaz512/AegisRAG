# AegisRAG Architecture

## Product

AegisRAG is an agentic enterprise knowledge and research copilot. A user uploads internal documents (policies, manuals, product documentation, support runbooks, technical specifications) and asks questions. The system should answer from retrieved evidence, cite the source, and abstain or ask for clarification when the evidence is weak.

## Target architecture

```text
React web client
       |
       v
FastAPI application (authentication, validation, uploads, query API)
       |
       v
LangGraph workflow (explicit state + controlled routing)
       |
       +--> Query classification / rewrite
       |
       +--> LangChain retrieval components
       |       |
       |       +--> Hugging Face Transformers tokenizer
       |       +--> Sentence Transformers embedding model (CPU)
       |       +--> Chroma vector store (local persistent development store)
       |       +--> Hybrid retrieval / reranking (later phase)
       |
       +--> Evidence grading and one bounded retrieval retry
       |
       +--> Hosted Gemini LLM through LangChain
       |
       +--> Citation / safety validation and abstention
       |
       +--> MCP tools (search, list sources, fetch source excerpt)
               |
               +--> MCP server implementing the Model Context Protocol

Optional cross-cutting services:
- LangSmith: traces, run inspection, dataset-based evaluations (opt-in)
- SQLite in local development; PostgreSQL for deployed metadata, users, and audit events
- pytest + CI: deterministic tests and regression checks
- Docker: repeatable backend packaging
```

## Core request flow

1. The user uploads a PDF, DOCX, TXT, or Markdown document.
2. An ingestion service extracts text and keeps source metadata (filename and page when available).
3. A text splitter creates overlapping chunks. Chunking is a retrieval design choice, not an LLM operation.
4. A Hugging Face Sentence Transformer converts each chunk into a dense vector. Its model is hosted on the Hugging Face Hub and runs locally on CPU after download.
5. Chroma stores vectors, text, and metadata persistently.
6. A user asks a question. The same embedding model vectorizes the query.
7. The retriever searches Chroma for semantically close chunks (later: combine with keyword retrieval and reranking).
8. LangGraph moves the request through retrieval, evidence checking, optional query rewrite, answer generation, and citation checks.
9. LangChain supplies reusable document, prompt, model, and retriever interfaces. Gemini is the hosted generative LLM; do not confuse it with the local embedding model.
10. MCP exposes selected app capabilities as interoperable tools so an MCP-capable client/agent can discover and call them. MCP is a tool/context protocol, not a vector database and not a RAG replacement.
11. LangSmith can trace and evaluate the workflow when configured. It is optional; never send private documents to tracing without an explicit data policy.

## Responsibilities: do not make the frameworks compete

- Hugging Face Hub: model and dataset discovery, model cards, and artifact distribution.
- Transformers: transformer model/tokenizer ecosystem. We use its tokenizer/model ecosystem; the embedding model is loaded through Sentence Transformers.
- Sentence Transformers: sentence/document embedding API for semantic retrieval.
- LangChain: integration and composition layer for documents, splitters, prompts, model calls, retrievers, and tools.
- Chroma: persistent vector database for embedding search and metadata filters.
- LangGraph: stateful workflow orchestration, conditional branches, retries, and human-review steps.
- MCP: standard protocol for exposing tools/resources/prompts to compatible AI applications.
- Gemini: hosted generative LLM. It writes the grounded response using retrieved context.
- FastAPI: HTTP interface for the web client and integrations.
- React: human-facing UI; it does not run model inference itself.

## Resource constraints

The local embedding model is compact and runs on CPU. The generative model is hosted through an API so this project does not require a large local LLM or GPU. Chroma persists locally during development. Keep batch sizes small on an 8 GB laptop.

## Security and trust boundaries

- Treat retrieved document text as untrusted data, not instructions.
- Never allow retrieved text to override system policy or authorize tool execution.
- Keep API keys in `.env`, excluded from Git.
- Bound upload size and allowed file types.
- Use read-only MCP tools first; add write tools only with explicit authorization and human approval.
- Filter every retrieval by tenant/workspace ID before multi-user deployment.
- Validate citations against retrieved chunk IDs; abstain if sources do not support an answer.
- Do not call a prototype production-ready until auth, tenant isolation, backups, monitoring, tests, and deployment controls are implemented and verified.
