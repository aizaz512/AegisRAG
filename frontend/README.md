# AegisRAG Web Frontend

React + TypeScript application for the AegisRAG FastAPI backend.

## Features

- Supabase email/password sign-in and account registration.
- Email confirmation and password recovery.
- Persistent Supabase session with automatic token refresh.
- User-scoped document upload, listing and deletion.
- Ask Documents with Standard RAG, Graph RAG and persistent Graph Chat.
- Dense, hybrid/RRF and Cross-Encoder retrieval explorer.
- Source metadata, citation display and Markdown answers.
- Responsive dark user interface.

## Requirements

- Node.js 24 (Node 20.19+ is also supported by the Vite 7 toolchain).
- A running AegisRAG FastAPI API.
- The dedicated AegisRAG Supabase project (not the LearnSpaceAI project).

## Run locally on Windows PowerShell

From the repository root:

~~~powershell
cd D:\AegisRAG\frontend
Copy-Item .env.example .env
npm install
npm run dev
~~~

Open http://127.0.0.1:5173.

The supplied `.env.example` contains the AegisRAG Supabase project URL and public publishable key, plus the default local API URL. These two Supabase values are designed for browser use; never put a Supabase secret/service-role key or database password in this file.

Start the FastAPI backend separately. For local development, keep `AEGIS_ENV=development` and `AEGIS_AUTH_MODE=local`, and set a private `AEGIS_API_TOKEN` in the backend `.env`.

## Authentication

The login screen supports sign-in, sign-up, email confirmation, forgot-password and password recovery. Supabase Auth stores and refreshes the browser session. The frontend attaches the current session access token to API requests.

In the Supabase dashboard:
1. Enable the Email provider.
2. Set the Site URL for your app.
3. Add the exact local and deployed frontend URLs to the Auth redirect allowlist.
4. Choose the email-confirmation policy appropriate for your student pilot.

The frontend does not collect or store the local shared API token and never receives the Gemini key or database password.

## API and CORS

The API base URL can be changed in **API settings**. For a remote deployment, configure the API's `AEGIS_CORS_ORIGINS` with the exact frontend HTTPS origin and add the same origin to Supabase Auth redirect settings. Do not use wildcard origins.

## Production build

~~~powershell
npm run build
npm run preview
~~~

The generated static site is written to `dist/`. Deploy that directory to a static host after setting the public Vite variables:

~~~text
VITE_API_BASE_URL=https://YOUR_API_DOMAIN
VITE_SUPABASE_URL=https://zapwnwhpxvcqjfofiwlw.supabase.co
VITE_SUPABASE_PUBLISHABLE_KEY=sb_publishable_...
~~~

The current UI is a single-page application. The API uses the Supabase access token for per-user authorization; do not expose the Supabase secret/service-role key or the Postgres connection string to the browser.
