# AegisRAG — cardless, zero-monthly-cost student pilot

**No credit/debit card is needed for this pilot route.** The Python API runs on the existing Windows laptop, ngrok Free provides a stable HTTPS tunnel, Cloudflare Pages hosts the static frontend, and the existing AegisRAG Supabase Free project stores student accounts and conversation/document metadata.

> **This is a supervised 5–10 student pilot, not an always-on university-wide production service.** The laptop must remain powered on, awake, connected to the internet, and running the API and ngrok agent. If it sleeps, shuts down, restarts, or loses internet, students cannot use the API. The ngrok Free plan has a 1 GB/month outbound-data limit and 20,000 HTTP requests/month.

## 1. Free stack

| Layer | Service | Where it runs | Persistent? |
|---|---|---|---|
| Frontend | Cloudflare Pages Free | Cloudflare | Yes; static website |
| Public HTTPS address | ngrok Free HTTP tunnel | Tunnel to the laptop | The assigned dev domain remains the same; the tunnel works only while the ngrok agent is running |
| FastAPI + RAG models | Existing Windows laptop | `D:\AegisRAG` | The process is local; keep the PC on |
| Vector data | ChromaDB | `D:\AegisRAG\storage\chroma` | Yes; local disk, back it up |
| Student login, document registry, LangGraph checkpoints | Existing AegisRAG Supabase Free project | Supabase | Yes, subject to Free quotas and project-pause policy |
| Answer generation | Existing Google AI Studio Gemini Free API key | Google API | Provider quota is shared across all students |

No cloud VM, paid hosting, purchased domain, paid email service or payment card is required.

Official limits and behavior:
- ngrok Free: https://ngrok.com/docs/pricing-limits/free-plan-limits
- ngrok browser interstitial and CORS header: https://ngrok.com/docs/faq/browser-warning
- Cloudflare Pages platform limits: https://developers.cloudflare.com/pages/platform/limits/
- Supabase Free plan: https://supabase.com/pricing
- Supabase Free project pause rules: https://supabase.com/docs/guides/platform/free-project-pausing
- Gemini API pricing and data use: https://ai.google.dev/gemini-api/docs/pricing

## 2. Why use the laptop instead of a free cloud API host?

The current AegisRAG API writes Chroma vectors to a local folder and loads CPU embedding/reranking models. Free cloud API hosts often lose local files on restarts or sleep, and small free containers may not have enough RAM for this stack.

- Render Free is cardless, but its web services have 512 MB RAM, sleep after 15 minutes without traffic, and lose local files on sleep/restart/redeploy. Its Free Postgres database expires after 30 days. That is not a safe location for AegisRAG's Chroma index. See https://render.com/docs/free.
- Hugging Face Spaces is not a suitable no-card Docker API option for a new free personal account: its current docs say compute-backed Gradio/Docker Spaces require a PRO/Team/Enterprise plan; Static Spaces are free. See https://huggingface.co/docs/hub/spaces-overview.
- ngrok does not host the Python process. It securely forwards HTTPS requests to the API already running on your laptop, keeping Chroma on your D: drive.

## 3. Create a free ngrok account (no card)

1. Open https://ngrok.com/ and create a Free account using email or a supported sign-in method.
2. Verify the email if prompted.
3. Open the ngrok dashboard and copy your **Authtoken**. Treat it like a password. Do not put it in GitHub, the frontend, or this chat.
4. Open https://ngrok.com/download and download the Windows version.
5. Extract `ngrok.exe` to a folder such as `D:\Tools\ngrok\`, or install it with the official Windows instructions.

In PowerShell, add the token to the ngrok agent configuration:

```powershell
D:\Tools\ngrok\ngrok.exe config add-authtoken YOUR_NGROK_AUTHTOKEN
```

This token is stored in your local ngrok configuration. Keep it private. Do not use TCP tunneling; the pilot needs only an HTTPS HTTP endpoint.

## 4. Configure the AegisRAG laptop API

Use the existing project directory and virtual environment. Do not delete your existing `.env` or Chroma data.

Open PowerShell:

```powershell
cd D:\AegisRAG
.\.venv\Scripts\Activate.ps1
```

Open the existing `.env` file in VS Code or Notepad. Keep your existing Gemini API key private and set/confirm these values:

```dotenv
AEGIS_ENV=production
AEGIS_AUTH_MODE=supabase
SUPABASE_URL=https://zapwnwhpxvcqjfofiwlw.supabase.co
SUPABASE_PUBLISHABLE_KEY=YOUR_EXISTING_AEGISRAG_PUBLISHABLE_KEY
DATABASE_URL=YOUR_AEGISRAG_SESSION_POOLER_URL_WITH_SSLMODE_REQUIRE
AEGIS_CORS_ORIGINS=https://YOUR_CLOUDFLARE_PAGES_PROJECT.pages.dev,http://localhost:5173,http://127.0.0.1:5173
AEGIS_CHROMA_PATH=storage/chroma
AEGIS_MAX_UPLOAD_MB=20
AEGIS_REQUEST_BODY_MAX_MB=22
AEGIS_MAX_DOCUMENTS_PER_USER=10
AEGIS_MAX_CHUNKS_PER_USER=2000
AEGIS_MAX_GLOBAL_CHUNKS=20000
AEGIS_RATE_LIMIT_PER_MINUTE=5
GOOGLE_API_KEY=YOUR_EXISTING_GEMINI_FREE_KEY
GEMINI_MODEL=gemini-3.5-flash-lite
AEGIS_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
AEGIS_CHROMA_COLLECTION=aegis_knowledge
AEGIS_CHUNK_SIZE=800
AEGIS_CHUNK_OVERLAP=120
```

Important:
- Replace the sample values; do not paste passwords or keys into chat.
- Get the AegisRAG database URL from Supabase > Project Settings > Database > Connect > Session pooler, with `sslmode=require`.
- Do not use the LearnSpaceAI Supabase project.
- `AEGIS_CHROMA_PATH=storage/chroma` keeps the index on your D: drive.
- Your previous local Chroma chunks created before owner metadata was added may not show up for signed-in students. Re-upload the permitted source files after deployment.
- Keep `.env` out of Git. It is ignored by the repository.

## 5. Start FastAPI on localhost only

In the same activated PowerShell window:

```powershell
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --workers 1
```

Leave this terminal running. The API listens only on the laptop's loopback interface. Do **not** open port 8000 in Windows Firewall or your router.

In another PowerShell window, verify locally:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/api/v1/health
Invoke-RestMethod http://127.0.0.1:8000/api/v1/health/ready
```

The readiness endpoint should report the PostgreSQL checkpoint backend and Chroma as ready. Resolve any error before starting the public tunnel.

## 6. Start the stable ngrok HTTPS tunnel

Open a second PowerShell window:

```powershell
D:\Tools\ngrok\ngrok.exe http 8000
```

The free account is assigned one stable development domain (for example, `https://your-assigned-name.ngrok-free.app`). The domain does not change when you restart the ngrok agent. Copy the exact HTTPS forwarding URL shown in the terminal.

Keep the ngrok terminal open as long as students need access. The URL stops serving traffic when the agent stops or the laptop disconnects.

### ngrok Free browser warning

The ngrok Free plan displays a warning page for browser visits. AegisRAG now sends the documented `ngrok-skip-browser-warning` header from its API client when `VITE_NGROK_SKIP_BROWSER_WARNING=true`, and FastAPI's CORS configuration allows that header. This avoids the warning HTML being mistaken for an API JSON response.

Do not remove the header from the frontend without changing the tunnel plan. Directly opening the API URL in a browser can still display the ngrok interstitial; students should open the Cloudflare Pages website instead.

## 7. Deploy the frontend to Cloudflare Pages Free

1. Open https://dash.cloudflare.com/ and create/sign in to a Free account.
2. Go to Workers & Pages > Create > Pages > Connect to Git.
3. Select `aizaz512/AegisRAG` and branch `feature/aegisrag-production-readiness`.
4. Set:
   - Root directory: `frontend`
   - Build command: `npm run build`
   - Build output directory: `dist`
   - Node version: `24`
5. Add these **build environment variables**:
   - `VITE_API_BASE_URL=https://YOUR_ASSIGNED_NGROK_DOMAIN`
   - `VITE_NGROK_SKIP_BROWSER_WARNING=true`
   - `VITE_SUPABASE_URL=https://zapwnwhpxvcqjfofiwlw.supabase.co`
   - `VITE_SUPABASE_PUBLISHABLE_KEY=YOUR_AEGISRAG_PUBLISHABLE_KEY`
   - `VITE_AUTH_GOOGLE_ONLY=true`
6. Deploy the site and copy the final `https://YOUR_PROJECT.pages.dev` URL.
7. Update `AEGIS_CORS_ORIGINS` in the laptop's `.env` to include that exact Pages URL. Restart FastAPI and ngrok after changing configuration.
8. In Supabase Authentication > URL Configuration, set the Site URL to the Pages URL and add the exact Pages URL to the redirect allowlist.
9. In the Google OAuth configuration, make sure the Supabase callback URL and the Pages redirect URL are correct.

Cloudflare Pages builds the frontend only; the laptop serves the Python API. Never set `GOOGLE_API_KEY`, `DATABASE_URL`, a database password, or a Supabase secret/service-role key as a `VITE_*` variable.

## 8. Pilot acceptance tests

Before sharing the URL with students:

- [ ] `https://YOUR_NGROK_DOMAIN/api/v1/health` returns AegisRAG health JSON when called with the ngrok bypass header.
- [ ] The Cloudflare Pages frontend loads and Google sign-in works.
- [ ] A student can upload a small, non-confidential test document.
- [ ] The student can search, ask a question, and receive citations.
- [ ] A second test account cannot list/search the first account's documents or continue its conversations.
- [ ] Restart FastAPI and verify Chroma records still exist on D:.
- [ ] Restart ngrok and verify the assigned ngrok URL stays the same.
- [ ] Back up the Chroma folder and Supabase database before real pilot use.
- [ ] Invite only 5–10 test students initially; watch the laptop's CPU/RAM, ngrok usage and Gemini quotas.

## 9. Keep the server available

- Keep the laptop plugged in.
- In Windows Settings > System > Power, set sleep to **Never while plugged in** during the supervised pilot.
- Keep both PowerShell windows running (FastAPI and ngrok).
- Do not close the laptop lid if that makes Windows sleep.
- Restart FastAPI after editing `.env`; restart ngrok if its process stops.
- Back up `D:\AegisRAG\storage\chroma` to a separate drive regularly. Back up PostgreSQL separately using `pg_dump`.
- Do not run multiple Uvicorn workers: Chroma and the BM25 cache are local to this single API process.

## 10. Free-tier boundaries

ngrok Free currently includes:
- 1 GB outbound data transfer per month.
- 20,000 HTTP/S requests per month.
- Up to 3 online endpoints and 3 concurrent agents.
- One assigned development domain.
- A browser interstitial on Free endpoints; AegisRAG's API client bypasses it using the documented request header.

These limits may be reached quickly if students upload large documents or generate many answers. When the monthly limit is reached, ngrok blocks traffic until the monthly reset. Monitor the ngrok dashboard.

Supabase Free currently has a 500 MB database, 1 GB file storage and 5 GB egress. Free projects can pause after a week of low activity, and the plan does not include the paid-plan automatic backup guarantees. Gemini's free model quota is shared by all students using the same API key. Google may use content sent to Gemini Free to improve its products; do not process confidential or personally sensitive university information without explicit institutional approval.

**This approach needs no credit card, but it is not 24/7 production hosting.** It is the most practical no-card option that preserves the current AegisRAG code and persistent local Chroma index while allowing a small supervised pilot. A university-wide always-available system needs a funded host or university-provided server.
