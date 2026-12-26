# AegisRAG Web Frontend

A React + TypeScript web client for the existing AegisRAG FastAPI backend.

## Features

- API health indicator and runtime API URL configuration.
- Bearer-token entry at runtime; the token stays in React memory and is not written to local storage or bundled into the application.
- Upload PDF, DOCX, TXT and Markdown files.
- List indexed documents and chunk counts.
- Ask questions with Standard RAG, Graph RAG, or persistent Graph Chat.
- Display generated Markdown answers and source metadata.
- Inspect dense, hybrid/RRF, and Cross-Encoder retrieval results.
- Responsive interface with light and dark themes that follow the system setting.
- Clickable citations that highlight the matching source.

## Requirements

- Node.js 20.19+ (Node 24 is supported by the Vite 7 toolchain).
- A running AegisRAG FastAPI backend.
- A configured AEGIS_API_TOKEN matching the backend configuration.

## Run locally on Windows PowerShell

From the repository root:

~~~powershell
cd D:\AegisRAG\frontend
Copy-Item .env.example .env
npm install
npm run dev
~~~

Open http://127.0.0.1:5173.

The frontend defaults to http://127.0.0.1:8000. Change VITE_API_BASE_URL in .env or enter another API URL under API settings.

## Authentication and secrets

The frontend asks for the shared AegisRAG Bearer token at runtime. It is held in page memory only and is lost when the page is refreshed. This avoids embedding the backend token in the public JavaScript bundle or persisting it in browser storage.

Never add AEGIS_API_TOKEN or GOOGLE_API_KEY to a VITE_* variable. Vite variables are exposed to browser code. The Gemini API key must remain on the FastAPI server.

The current backend uses a shared token, not per-user authentication or tenant isolation. Do not expose this frontend publicly as a multi-user service until a proper identity/authorization layer is implemented.

## API and CORS

The frontend calls only the existing /api/v1 endpoints. The local Vite origin (http://127.0.0.1:5173) is already allowed by the current backend CORS configuration.

For a remote frontend deployment, configure the backend CORS allowlist to include the exact deployed frontend origin. Do not use wildcard origins together with credentials. The current release backend has a fixed local CORS allowlist; deployment-specific CORS configuration is a separate backend change.

## Production build

~~~powershell
npm run build
npm run preview
~~~

The generated static site is written to dist/. Deploy that directory to a static host only after setting the public API base URL and configuring backend CORS and authentication appropriately.
