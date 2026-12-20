# AegisRAG production deployment

## Dedicated Supabase project
AegisRAG uses a separate Supabase project. Do not reuse the LearnSpaceAI project.

- Project ref: `zapwnwhpxvcqjfofiwlw`
- Region: Mumbai (`ap-south-1`)
- Project status at provisioning: ACTIVE_HEALTHY
- Apply the migration in `supabase/migrations/20261220000100_aegisrag_owner_registry.sql`.

The migration creates document and conversation ownership registries. Both tables have RLS enabled and policies bind rows to `auth.uid()`. The backend must still enforce tenant filters in Chroma, BM25 and LangGraph; SQL RLS alone does not isolate vector records.

## Required production configuration
Set secrets in the hosting provider, never commit real values:

- `AEGIS_ENV=production`
- `AEGIS_AUTH_MODE=supabase`
- `SUPABASE_URL`
- `SUPABASE_PUBLISHABLE_KEY`
- `DATABASE_URL` with TLS enabled
- `AEGIS_CORS_ORIGINS` with the exact deployed frontend origin
- `GOOGLE_API_KEY`

Use a TLS-enabled Supabase Postgres pooler URL. Do not use the service-role key in the browser.

## Deployment constraints
The existing vector store is local Chroma. It needs a persistent disk mounted at its configured path. Keep one API instance and one worker until vector storage and BM25 caching are moved to shared infrastructure. SQLite checkpointing is development-only; production conversations need a PostgreSQL-backed checkpointer.

## Go-live checklist
- [ ] Configure Supabase Auth providers, site URL and redirect allowlist.
- [ ] Enable an asymmetric JWT signing key and verify the JWKS endpoint.
- [ ] Set the production Postgres URL with TLS.
- [ ] Set the exact frontend origin in CORS and Auth redirects.
- [ ] Run two-user tests for document upload, list, search, delete and graph conversations.
- [ ] Confirm Chroma and model cache survive container restarts.
- [ ] Verify backup and restore procedures.
- [ ] Run backend tests, frontend build, security checks and RAG evaluation.
- [ ] Test rate limits, upload limits, provider outages and expired sessions.
- [ ] Pilot with a small group before opening registration.

This project is not production-ready merely because the Supabase database exists. Release requires the API and frontend integration, isolation tests, deployment and restore drills to pass.
