# AegisRAG — Agentic Enterprise Knowledge & Research Copilot

A portfolio project for demonstrating retrieval-augmented generation (RAG), Hugging Face embeddings, LangChain, LangGraph workflows, MCP tool interoperability, evaluation, guardrails, and API engineering.

**Current delivery: Phase 1 is implemented.** It supports local document ingestion and semantic retrieval. LLM answer generation, LangGraph orchestration, MCP tools, evaluation dashboard, and React UI are planned as subsequent verified phases—not falsely claimed as already implemented.

## Why this project is interesting

AegisRAG is designed for teams that need answers from internal manuals, policies, technical documentation, and support runbooks. It should cite the source passages it used and abstain when the available evidence is insufficient.

## Architecture at a glance

- **Hugging Face Hub:** distributes the selected embedding model.
- **Transformers / Sentence Transformers:** transformer tokenizer/model ecosystem and dense text embeddings.
- **LangChain:** document objects, chunking, embeddings/vector-store interfaces, prompts, and LLM integration.
- **Chroma:** persistent local vector store.
- **Gemini:** hosted answer-generation LLM (Phase 2).
- **LangGraph:** stateful agent workflow with conditional routing and bounded retries (Phase 3).
- **MCP:** standardized read-only tools for search/source lookup (Phase 4).
- **FastAPI:** backend API (Phase 1 included).
- **React + TypeScript:** UI (Phase 6).
- **LangSmith + pytest:** observability and repeatable quality checks (Phase 5).

See `docs/architecture.md`, `docs/tech-stack-explained.md`, and `docs/roadmap.md` for detailed explanations.

## Requirements

- Windows 10/11
- Python 3.12 recommended
- VS Code
- Internet access for first model download
- CPU is sufficient for the current compact embedding model
- No local GPU or large local LLM required

## Setup on Windows PowerShell

```powershell
D:
mkdir AegisRAG
# Extract this ZIP into D:\AegisRAG, then:
cd D:\AegisRAG

py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-phase1.txt

Copy-Item .env.example .env
```

If PowerShell blocks activation, run this only for the current terminal:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

## Run the API

```powershell
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

Open:
- API health: http://127.0.0.1:8000/api/v1/health
- Swagger API docs: http://127.0.0.1:8000/docs

## Try the Phase 1 workflow

1. Open `http://127.0.0.1:8000/docs`.
2. Expand `POST /api/v1/documents/upload` and upload a PDF, DOCX, TXT, or Markdown file (maximum 20 MB by default).
3. Copy the returned `document_id`.
4. Expand `POST /api/v1/search` and submit a question about the uploaded file.
5. Review retrieved text, filename, page number (when available), chunk index, and Chroma distance. Lower distance means a closer match; it is not a probability.
6. Use `GET /api/v1/documents` to see indexed files.

The first upload downloads/loads the embedding model. Later runs reuse the Hugging Face cache. Chroma data persists in `storage/chroma/`.

## Run tests

```powershell
pytest -q
```

## Phase 2 API credentials

AegisRAG uses a hosted Gemini model for generation so a CPU-only laptop does not need to load a large LLM. Before Phase 2, add a valid Google AI API key to `.env` as `GOOGLE_API_KEY=...`. Never share the key or commit `.env` to Git.

## Resource note

Your 8 GB RAM laptop can run the compact embedding model and local Chroma store. Keep embedding batches small and use the hosted LLM API. The full stack is added in stages so you do not have to install or run every service at once.

## Portfolio honesty

Only list features as implemented after running and testing them. Phase 1 is a local semantic-retrieval API; it is not yet a complete production RAG agent. Add benchmark metrics only after running a documented evaluation set.
