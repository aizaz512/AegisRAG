# AegisRAG deployment guide

## Services and responsibility

- **React + Vite:** login/signup, session refresh, document workspace and retrieval UI.
- **Supabase Auth:** email/password identity and signed access tokens.
- **FastAPI:** verifies user identity and attaches the authenticated user's immutable ID to every protected operation.
- **Supabase PostgreSQL:** document/conversation ownership registry and LangGraph checkpoint persistence.
- **Chroma:** embedding storage on a persistent disk; all API retrieval queries include owner filters.
- **BM25:** in-process lexical indexes kept separately per owner.
- **Gemini:** hosted answer generation; the API key is server-only.

Project ref: `zapwnwhpxvcqjfofiwlw` (Mumbai, `ap-south-1`).

## 1. Supabase dashboard settings

1. Open the dedicated AegisRAG project. Do not use the LearnSpaceAI project.
2. In Authentication > Providers, enable Email.
3. Choose the email-confirmation policy you want for student signups. With confirmation enabled, users must click the email link before they can sign in.
4. Set the Site URL to your frontend's final HTTPS origin.
5. Add Auth redirect URLs for the final frontend origin and local development (for example, `http://localhost:5173/**` and `http://127.0.0.1:5173/**`). Keep the list exact and minimal.
6. In Project Settings > Database, set a strong database password. Do not put it in GitHub or paste it into chat.
7. From the Connect panel, copy the **session pooler** connection string for your region and include `sslmode=require`. Put it into your hosting provider's secret manager as `DATABASE_URL`.

The application accepts both asymmetric Supabase JWTs (verified through the JWKS endpoint) and legacy HS256 access tokens (verified online through Supabase Auth's `/auth/v1/user` endpoint). Do not enable custom JWT secrets outside the project's signing configuration.

## 2. Database schema

Migration file:
`supabase/migrations/20261220153618_aegisrag_owner_registry.sql`

This migration has already been applied to the dedicated AegisRAG project and verified. It creates:

- `public.aegis_documents`
- `public.aegis_conversations`

Both tables have RLS enabled. Policies restrict rows to `auth.uid() = owner_id`. LangGraph checkpoint tables are created by `PostgresSaver.setup()` at API startup and are not exposed to anon/authenticated Data API roles.

## 3. Production API environment

Set the values from `.env.production.example` in the host's environment/secret settings:

- `AEGIS_ENV=production`
- `AEGIS_AUTH_MODE=supabase`
- `SUPABASE_URL`
- `SUPABASE_PUBLISHABLE_KEY`
- `DATABASE_URL` (TLS session-pooler string; secret)
- `AEGIS_CORS_ORIGINS` (exact frontend HTTPS origin; no wildcard)
- `GOOGLE_API_KEY` (secret)
- `AEGIS_CHROMA_PATH=/data/chroma`

Never put the database password, Gemini key, or Supabase secret/service-role key into a `VITE_*` variable. The browser needs only the Supabase URL and publishable key.

## 4. Build and run the API container

Build:
```bash
docker build -t aegisrag-api .
```

Run locally after creating a private `.env.production` file:
```bash
docker volume create aegisrag-data
docker run --rm -p 8000:8000 --env-file .env.production --mount type=volume,source=aegisrag-data,target=/data aegisrag-api
```

The app uses `/api/v1/health/ready` as its readiness endpoint. The first startup can take time because the embedding model and Cross-Encoder may need to download.

### Hosting requirements

For Render, Fly.io, Railway or a VM:

- Use the repository root Dockerfile.
- Provide a persistent volume mounted at `/data`.
- Set the environment variables above through the provider's secret manager.
- Enable HTTPS.
- Set a single API instance and one Uvicorn worker for this first release. Chroma and the BM25 cache are local to that instance.
- Set the health/readiness path to `/api/v1/health/ready`.
- Configure provider-side request/body limits and rate limits in addition to the API's per-user limiter.
- Do not horizontally scale this version. Move vectors to shared Qdrant Cloud or pgvector and lexical search/cache to shared infrastructure before adding replicas.

## 5. Deploy the frontend

Set these public Vite variables in the frontend deployment:

```text
VITE_API_BASE_URL=https://YOUR_API_DOMAIN
VITE_SUPABASE_URL=https://zapwnwhpxvcqjfofiwlw.supabase.co
VITE_SUPABASE_PUBLISHABLE_KEY=sb_publishable_p3klGCZTW52Z4iNpRAf5Gg_doSNAVWU
```

Build from `frontend/` with Node 24:
```bash
npm install
npm run build
```

Set the final frontend origin in both Supabase Auth redirect settings and the API's `AEGIS_CORS_ORIGINS`.

## 6. Important data migration note

Older local Chroma records that were created before `owner_id` metadata was introduced are not visible to authenticated users because the retrieval filters fail closed. Re-upload those source files after signing in to build correctly owned chunks. Do not remove the old storage folder until you have confirmed that the new documents are indexed and checked.

## 7. Free-plan availability and recovery

The AegisRAG Supabase project currently belongs to the `saizaz.com` Free organization. Project creation was quoted at $0/month; that is not a guarantee of a production service-level commitment.

- Free projects can be paused after a week of low database activity. They need a restore before they can serve requests again.
- Free projects do not include automatic downloadable database backups. Make scheduled off-site logical exports with the Supabase CLI and test restoring them, or move to a plan with automatic backups before real student data is entrusted to the service.
- The app's Chroma vector data is stored on the API host's persistent volume. Back up that volume separately from PostgreSQL; a database backup does not contain Chroma files.
- Before a production launch, define who checks backups, how often they run, and how a restore is tested.

## 8. Release acceptance checklist

- [ ] User signup, email confirmation, sign-in, sign-out, token refresh and password recovery work against the AegisRAG Supabase project.
- [ ] Two test users can be created and independently sign in.
- [ ] User A cannot list, search, retrieve, delete or continue User B's documents/conversations.
- [ ] Uploading identical content as two users creates separate owner-scoped records.
- [ ] PostgresSaver starts using the TLS pooler URL and graph conversations survive API restarts.
- [ ] Chroma records survive container restart because `/data` is persistent.
- [ ] Full backend test suite and frontend build pass in CI.
- [ ] Verify provider logs, rate limits, file-size limits, model/provider failure handling and readiness.
- [ ] Test database backup and restore from a real backup.
- [ ] Run a 5–10 student pilot and collect usability feedback before general access.

## Known boundary

The feature branch contains the code, schema and deployment recipe, but there is not yet a live API/frontend deployment or evidence from a two-user acceptance test. This is a single-instance production candidate, not a horizontally scalable multi-replica system. The local stdio MCP server is intentionally disabled when `AEGIS_ENV=production`; authenticated remote MCP is not configured.
